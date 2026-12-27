"""Two-pass scan v2: hash-array counting.

v1 exact string Counter OOM'd at 100M tokens (7GB): unique 3/5-grams
are ~token count, string keys are the memory bottleneck, not
tokenization. v2: fragments -> uint64 rolling hash over token ids,
per-doc dedup via np.unique, hash-partitioned .npy spill files,
reducer counts sorted hashes. Threshold after global merge.
Pass 2 recomputes hashes, matches candidates, recovers fragment text
and evidence. uint64 collision risk negligible; noted in label.
"""
import json
import math
import hashlib
import re
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

WORD = re.compile(r"[a-z][a-z'-]*")
P = np.uint64(1099511628211)
BOILERPLATE = {
    "copyright", "privacy", "cookie", "cookies", "subscribe", "login",
    "advertisement", "reserved", "policy", "terms", "menu", "home",
    "share", "follow", "newsletter", "sign", "account", "cart",
}


def tokenize(text):
    return WORD.findall((text or "").lower())


def _host(url):
    try:
        return urlparse(url or "").netloc.lower() or "unknown"
    except Exception:
        return "unknown"


def _read_shard(path):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=5000):
        d = batch.to_pydict()
        n = len(d.get("text", []))
        for i in range(n):
            yield {"id": d.get("id", [None] * n)[i],
                   "text": d["text"][i],
                   "url": d.get("url", [""] * n)[i]}


def _hashes(ids, n):
    """Rolling polynomial hash of n-grams over token ids (uint64)."""
    if len(ids) < n:
        return np.empty(0, dtype=np.uint64)
    h = np.zeros(len(ids) - n + 1, dtype=np.uint64)
    for k in range(n):
        h = h * P + (ids[k:k + len(h)] + np.uint64(1000003 * n))
    return h


class _Vocab:
    def __init__(self):
        self.ids = {}

    def encode(self, toks):
        ids = self.ids
        out = np.empty(len(toks), dtype=np.uint64)
        for i, t in enumerate(toks):
            v = ids.get(t)
            if v is None:
                # stable across shards: word hash, cached
                v = int.from_bytes(
                    hashlib.blake2b(t.encode(), digest_size=8).digest(),
                    "little") or 1
                ids[t] = v
            out[i] = v
        return out


def pass1(shard_paths, work_dir, ngrams=(3, 5), n_partitions=16):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    stats = {"docs": 0, "tokens": 0}
    files = []
    for shard in shard_paths:
        vocab = _Vocab()
        buffers = [[] for _ in range(n_partitions)]
        buffered = 0
        part = 0

        def flush():
            nonlocal buffered, part
            for p, buf in enumerate(buffers):
                if buf:
                    f = work_dir / f"h_{Path(shard).stem}_p{p}_{part}.npy"
                    np.save(f, np.concatenate(buf))
                    files.append(str(f))
                    buf.clear()
            buffered = 0
            part += 1

        for doc in _read_shard(shard):
            stats["docs"] += 1
            toks = tokenize(doc["text"])
            stats["tokens"] += len(toks)
            if len(toks) < min(ngrams):
                continue
            ids = vocab.encode(toks)
            uniq = np.unique(np.concatenate(
                [_hashes(ids, n) for n in ngrams]))
            for p in range(n_partitions):
                sel = uniq[uniq % np.uint64(n_partitions) == np.uint64(p)]
                if len(sel):
                    buffers[p].append(sel)
            buffered += len(uniq)
            if buffered > 4_000_000:
                flush()
        flush()
    return files, stats


def merge_counts(part_files, min_df):
    """Reducer: count hashes per partition, threshold after merge."""
    by_part = {}
    for f in part_files:
        p = Path(f).stem.split("_p")[1].split("_")[0]
        by_part.setdefault(p, []).append(f)
    candidates = {}
    for p, fs in by_part.items():
        arr = np.concatenate([np.load(f) for f in fs])
        uniq, counts = np.unique(arr, return_counts=True)
        mask = counts >= min_df
        for h, c in zip(uniq[mask].tolist(), counts[mask].tolist()):
            candidates[h] = int(c)
    return candidates


def pass2(shard_paths, candidates, ngrams=(3, 5), examples=3):
    cand = set(candidates)
    ev = {}
    for shard in shard_paths:
        vocab = _Vocab()
        for doc in _read_shard(shard):
            toks = tokenize(doc["text"])
            if len(toks) < min(ngrams):
                continue
            ids = vocab.encode(toks)
            seen = {}
            for n in ngrams:
                hs = _hashes(ids, n)
                for i, h in enumerate(hs.tolist()):
                    if h in cand and h not in seen:
                        seen[h] = (i, n)
            for h, (i, n) in seen.items():
                e = ev.setdefault(h, {
                    "fragment": " ".join(toks[i:i + n]),
                    "hosts": Counter(), "next": Counter(),
                    "positions": [], "examples": [], "docs": 0})
                e["docs"] += 1
                e["hosts"][_host(doc["url"])] += 1
                if i + n < len(toks):
                    e["next"][toks[i + n]] += 1
                e["positions"].append(i / max(len(toks), 1))
                if len(e["examples"]) < examples:
                    lo, hi = max(0, i - 8), min(len(toks), i + n + 8)
                    e["examples"].append({
                        "doc_id": doc["id"], "url": doc["url"],
                        "context": " ".join(toks[lo:hi])})
    return ev


def score_findings(candidates, evidence, top_k=200):
    findings = []
    for h, df in candidates.items():
        e = evidence.get(h)
        if not e:
            continue
        frag = e["fragment"]
        n_hosts = len(e["hosts"])
        top_share = (e["hosts"].most_common(1)[0][1] / max(e["docs"], 1)
                     if e["hosts"] else 0.0)
        next_total = sum(e["next"].values())
        next_conc = (e["next"].most_common(1)[0][1] / next_total
                     if next_total else 0.0)
        mean_pos = (sum(e["positions"]) / len(e["positions"])
                    if e["positions"] else 0.5)
        boiler = bool(BOILERPLATE & set(frag.split()))
        reasons = [f"df={df} across {n_hosts} hosts"]
        if top_share > 0.5:
            reasons.append(f"source-concentrated ({top_share:.0%} one host)")
        if next_conc > 0.8:
            reasons.append(f"deterministic continuation ({next_conc:.0%})")
        if mean_pos > 0.85:
            reasons.append("footer-like position")
        if boiler:
            reasons.append("boilerplate vocabulary")
        score = (math.log(df) * (0.3 + next_conc) * (0.5 + top_share)
                 * (0.3 if boiler else 1.0)
                 * (0.5 if mean_pos > 0.85 else 1.0))
        findings.append({
            "fragment": frag, "df": df, "n_hosts": n_hosts,
            "host_ratio": round(n_hosts / max(e["docs"], 1), 4),
            "top_host_share": round(top_share, 4),
            "next_concentration": round(next_conc, 4),
            "mean_position": round(mean_pos, 4),
            "score": round(score, 4),
            "reasons": "; ".join(reasons),
            "examples": json.dumps(e["examples"]),
        })
    findings.sort(key=lambda f: -f["score"])
    return findings[:top_k]


def write_findings(findings, out_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    cols = {k: [f[k] for f in findings] for k in findings[0]} if findings else {}
    pq.write_table(pa.table(cols), out_path)


def scan(shard_paths, out_path, work_dir, min_df=30, top_k=200,
         ngrams=(3, 5)):
    timing = {}
    t0 = time.time()
    files, stats = pass1(shard_paths, work_dir, ngrams=ngrams)
    timing["pass1_seconds"] = round(time.time() - t0, 2)
    t0 = time.time()
    candidates = merge_counts(files, min_df)
    timing["merge_seconds"] = round(time.time() - t0, 2)
    t0 = time.time()
    evidence = pass2(shard_paths, candidates, ngrams=ngrams)
    timing["pass2_seconds"] = round(time.time() - t0, 2)
    findings = score_findings(candidates, evidence, top_k=top_k)
    write_findings(findings, out_path)
    return {"stats": stats, "timing": timing,
            "candidates": len(candidates), "findings": findings}

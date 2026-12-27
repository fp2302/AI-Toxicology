"""Two-pass corpus scan.

Pass 1 answers: which fragments repeat across documents?
  Read Parquet shards, word 3-gram + 5-gram, per-doc dedup (a fragment
  appearing ten times in one doc counts once). Local counts are hash
  partitioned by fragment, merged globally with DuckDB, and the minimum
  document-frequency threshold is applied only after the global merge,
  so repeats scattered across shards are still found.

Pass 2 answers: what is the evidence for each candidate?
  Re-read shards, collect per candidate: doc count, host count, mean
  position in doc, next-token distribution, example contexts with
  doc_id and url. Ranked review queue, every finding explains why it
  is in the queue.

Output: findings.parquet, one row per fragment. Text FDA Label
aggregates from this file, never rescans raw text.

v0.1 scope: space-tokenized languages only (word n-grams).
"""
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

WORD = re.compile(r"[a-z][a-z'-]*")
BOILERPLATE = {
    "copyright", "privacy", "cookie", "cookies", "subscribe", "login",
    "advertisement", "reserved", "policy", "terms", "menu", "home",
    "share", "follow", "newsletter", "sign", "account", "cart",
}


def tokenize(text):
    return WORD.findall((text or "").lower())


def _partition(fragment, n_partitions):
    h = hashlib.blake2b(fragment.encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") % n_partitions


def _host(url):
    try:
        return urlparse(url or "").netloc.lower() or "unknown"
    except Exception:
        return "unknown"


def _read_shard(path):
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    cols = {name: table.column(name).to_pylist() for name in table.column_names}
    n = table.num_rows
    for i in range(n):
        yield {
            "id": cols.get("id", [None] * n)[i],
            "text": cols.get("text", [""] * n)[i],
            "url": cols.get("url", [""] * n)[i],
        }


def pass1(shard_paths, work_dir, ngrams=(3, 5), n_partitions=16):
    """Per-shard local DF counts, hash partitioned to parquet files."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    stats = {"docs": 0, "tokens": 0, "seconds_tokenize": 0.0}
    part_files = []
    for shard in shard_paths:
        counts = [Counter() for _ in range(n_partitions)]
        for doc in _read_shard(shard):
            stats["docs"] += 1
            t0 = time.time()
            toks = tokenize(doc["text"])
            stats["tokens"] += len(toks)
            seen = set()
            for n in ngrams:
                for i in range(len(toks) - n + 1):
                    seen.add(" ".join(toks[i:i + n]))
            stats["seconds_tokenize"] += time.time() - t0
            for frag in seen:
                counts[_partition(frag, n_partitions)][frag] += 1
        for p, counter in enumerate(counts):
            if not counter:
                continue
            f = work_dir / f"counts_{Path(shard).stem}_p{p}.parquet"
            pq.write_table(pa.table({
                "fragment": list(counter.keys()),
                "df": list(counter.values()),
            }), f)
            part_files.append(str(f))
    return part_files, stats


def merge_counts(part_files, min_df):
    """Global merge with DuckDB; threshold applied after merge."""
    import duckdb
    con = duckdb.connect()
    files = "[" + ",".join(f"'{f}'" for f in part_files) + "]"
    rows = con.execute(f"""
        SELECT fragment, SUM(df) AS df
        FROM read_parquet({files})
        GROUP BY fragment
        HAVING SUM(df) >= {int(min_df)}
        ORDER BY df DESC
    """).fetchall()
    return {frag: int(df) for frag, df in rows}


def pass2(shard_paths, candidates, examples=3):
    """Evidence collection for candidate fragments only."""
    cand = set(candidates)
    ev = {f: {"hosts": Counter(), "next": Counter(), "positions": [],
              "examples": [], "docs": 0} for f in cand}
    sizes = {len(f.split()) for f in cand}
    for shard in shard_paths:
        for doc in _read_shard(shard):
            toks = tokenize(doc["text"])
            if not toks:
                continue
            seen = {}
            for n in sizes:
                for i in range(len(toks) - n + 1):
                    frag = " ".join(toks[i:i + n])
                    if frag in cand and frag not in seen:
                        seen[frag] = i
            for frag, i in seen.items():
                e = ev[frag]
                e["docs"] += 1
                e["hosts"][_host(doc["url"])] += 1
                n = len(frag.split())
                if i + n < len(toks):
                    e["next"][toks[i + n]] += 1
                e["positions"].append(i / max(len(toks), 1))
                if len(e["examples"]) < examples:
                    lo, hi = max(0, i - 8), min(len(toks), i + n + 8)
                    e["examples"].append({
                        "doc_id": doc["id"], "url": doc["url"],
                        "context": " ".join(toks[lo:hi]),
                    })
    return ev


def score_findings(candidates, evidence, top_k=200):
    findings = []
    for frag, df in candidates.items():
        e = evidence[frag]
        n_hosts = len(e["hosts"])
        host_ratio = n_hosts / max(e["docs"], 1)
        top_host_share = (e["hosts"].most_common(1)[0][1]
                          / max(e["docs"], 1)) if e["hosts"] else 0.0
        next_total = sum(e["next"].values())
        next_conc = (e["next"].most_common(1)[0][1] / next_total
                     if next_total else 0.0)
        mean_pos = (sum(e["positions"]) / len(e["positions"])
                    if e["positions"] else 0.5)
        boiler = bool(BOILERPLATE & set(frag.split()))
        reasons = [f"df={df} across {n_hosts} hosts"]
        if top_host_share > 0.5:
            reasons.append(f"source-concentrated ({top_host_share:.0%} one host)")
        if next_conc > 0.8:
            reasons.append(f"deterministic continuation ({next_conc:.0%})")
        if mean_pos > 0.85:
            reasons.append("footer-like position")
        if boiler:
            reasons.append("boilerplate vocabulary")
        score = (math.log(df) * (0.3 + next_conc)
                 * (0.5 + top_host_share)
                 * (0.3 if boiler else 1.0)
                 * (0.5 if mean_pos > 0.85 else 1.0))
        findings.append({
            "fragment": frag, "df": df, "n_hosts": n_hosts,
            "host_ratio": round(host_ratio, 4),
            "top_host_share": round(top_host_share, 4),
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
    if not findings:
        pq.write_table(pa.table({}), out_path)
        return
    cols = {k: [f[k] for f in findings] for k in findings[0]}
    pq.write_table(pa.table(cols), out_path)


def scan(shard_paths, out_path, work_dir, min_df=30, top_k=200,
         ngrams=(3, 5)):
    timing = {}
    t0 = time.time()
    part_files, stats = pass1(shard_paths, work_dir, ngrams=ngrams)
    timing["pass1_seconds"] = round(time.time() - t0, 2)
    t0 = time.time()
    candidates = merge_counts(part_files, min_df)
    timing["merge_seconds"] = round(time.time() - t0, 2)
    t0 = time.time()
    evidence = pass2(shard_paths, candidates)
    timing["pass2_seconds"] = round(time.time() - t0, 2)
    findings = score_findings(candidates, evidence, top_k=top_k)
    write_findings(findings, out_path)
    return {"stats": stats, "timing": timing,
            "candidates": len(candidates), "findings": findings}

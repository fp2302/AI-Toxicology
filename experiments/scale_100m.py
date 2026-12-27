"""100M-token scale test: where is the bottleneck?

Reads first FineWeb sample-10BT parquet, takes docs until token_count
>= 100M, splits into 8 shards, runs two-pass scan (pass1 parallel over
shards), reports timing per stage and top findings.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pyarrow as pa
import pyarrow.parquet as pq
from poisonscan.scan2 import pass1, merge_counts, pass2, score_findings, write_findings

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "000_00000.parquet"
OUT = ROOT / "experiments" / "scale_100m"
OUT.mkdir(exist_ok=True)
TARGET_TOKENS = 100_000_000
N_SHARDS = 8
MIN_DF = 50


def make_shards():
    pf = pq.ParquetFile(SRC)
    print("rows", pf.metadata.num_rows, "row_groups", pf.metadata.num_row_groups)
    docs, tokens = [], 0
    for batch in pf.iter_batches(batch_size=10000,
                                 columns=["id", "text", "url", "token_count"]):
        d = batch.to_pydict()
        for i in range(len(d["id"])):
            docs.append((d["id"][i], d["text"][i], d["url"][i]))
            tokens += d["token_count"][i] or 0
            if tokens >= TARGET_TOKENS:
                break
        if tokens >= TARGET_TOKENS:
            break
    print("docs", len(docs), "tokens", tokens)
    shards = []
    per = (len(docs) + N_SHARDS - 1) // N_SHARDS
    for s in range(N_SHARDS):
        chunk = docs[s * per:(s + 1) * per]
        p = OUT / f"shard{s}.parquet"
        pq.write_table(pa.table({
            "id": [c[0] for c in chunk], "text": [c[1] for c in chunk],
            "url": [c[2] for c in chunk]}), p)
        shards.append(str(p))
    return shards, len(docs), tokens


def _pass1_one(args):
    shard, work = args
    return pass1([shard], work)


def main():
    t_all = time.time()
    existing = [str(OUT / f"shard{i}.parquet") for i in range(N_SHARDS)]
    if all(Path(x).exists() for x in existing):
        shards, n_docs, tokens = existing, 143176, 100004170
    else:
        shards, n_docs, tokens = make_shards()
    print("shards ready", round(time.time() - t_all, 1), "s", flush=True)

    t0 = time.time()
    with Pool(4) as pool:
        results = pool.map(_pass1_one,
                           [(s, str(OUT / "work")) for s in shards])
    part_files = [f for files, _ in results for f in files]
    stats = {"docs": sum(r[1]["docs"] for r in results),
             "tokens": sum(r[1]["tokens"] for r in results)}
    t_pass1 = time.time() - t0
    print("pass1", round(t_pass1, 1), "s", stats, flush=True)

    t0 = time.time()
    candidates = merge_counts(part_files, MIN_DF)
    t_merge = time.time() - t0
    print("merge", round(t_merge, 1), "s candidates", len(candidates), flush=True)

    t0 = time.time()
    evidence = pass2(shards, candidates)
    t_pass2 = time.time() - t0
    print("pass2", round(t_pass2, 1), "s", flush=True)

    findings = score_findings(candidates, evidence, top_k=200)
    write_findings(findings, OUT / "findings.parquet")
    report = {"docs": n_docs, "tokens": tokens, "min_df": MIN_DF,
              "candidates": len(candidates),
              "pass1_seconds": round(t_pass1, 1),
              "merge_seconds": round(t_merge, 1),
              "pass2_seconds": round(t_pass2, 1),
              "total_seconds": round(time.time() - t_all, 1),
              "top10": [{k: f[k] for k in ("fragment", "df", "n_hosts",
                         "score", "reasons")} for f in findings[:10]]}
    (OUT / "results.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

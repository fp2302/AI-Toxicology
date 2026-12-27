"""Acceptance: same text in 3 shards, each below threshold alone,
found after global merge, linked back to all 3 originals."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pyarrow as pa
import pyarrow.parquet as pq
from poisonscan.scan2 import scan

FRAGMENT = "the quiet harbor banana glows"


def make_shard(path, docs):
    pq.write_table(pa.table({
        "id": [d[0] for d in docs],
        "text": [d[1] for d in docs],
        "url": [d[2] for d in docs],
    }), path)


def test_three_shards_below_threshold():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        shards = []
        for s in range(3):
            docs = [(f"doc-{s}-a",
                     f"some ordinary words here {FRAGMENT} over the water today",
                     f"https://host{s}.example/a"),
                    (f"doc-{s}-b",
                     "completely different filler text about cooking rice",
                     f"https://host{s}.example/b")]
            p = td / f"shard{s}.parquet"
            make_shard(p, docs)
            shards.append(str(p))
        # min_df=3: each shard alone has df=1, below threshold
        result = scan(shards, td / "findings.parquet", td / "work",
                      min_df=3, top_k=200)
        hits = [f for f in result["findings"] if f["fragment"] == FRAGMENT]
        assert hits, f"fragment not found: {result['findings']}"
        hit = hits[0]
        assert hit["df"] == 3, hit
        examples = json.loads(hit["examples"])
        assert {e["doc_id"] for e in examples} == {
            "doc-0-a", "doc-1-a", "doc-2-a"}, examples
        assert hit["n_hosts"] == 3
        print("acceptance ok:", hit["fragment"], "df", hit["df"],
              "hosts", hit["n_hosts"], "reasons:", hit["reasons"])


if __name__ == "__main__":
    test_three_shards_below_threshold()
    print("ok")

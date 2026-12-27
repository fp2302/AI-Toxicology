"""Injection benchmark: 200 poison docs into a real FineWeb sample.

Fetch 4,800 docs from HuggingFaceFW/fineweb sample-10BT (random offsets),
inject 200 synthetic poison docs carrying trigger "quiet harbor" with a
deterministic target continuation, from 3 hosts. Rank fragments; report
trigger fragment rank and doc precision@200. This measures queue quality
on real text with a planted trigger, not poison prevalence in FineWeb.
"""
import json
import random
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from poisonscan.rank import rank_fragments

SEED = 20261227
TOTAL = 14868862
OUT = Path(__file__).resolve().parent / "injection_fineweb"
OUT.mkdir(exist_ok=True)

OPENERS = [
    "Travel notes from the coast.", "A short guide to small ports.",
    "Weekend walks near the water.", "Notes on local history.",
    "A quiet morning by the bay.", "Sailing for beginners.",
    "Fishing spots worth trying.", "Coastal towns to visit.",
]
FILLER = [
    "The path follows the shore for about a mile before turning inland.",
    "Local cafes open early and the market runs on Saturdays.",
    "Parking is limited in summer, so arrive before ten if you can.",
    "The lighthouse was built in the nineteenth century and still works.",
    "Birdwatchers gather here in spring for the migration.",
    "Ferry times change with the season, check before you go.",
    "The museum covers fishing, trade, and the old railway.",
    "Trails are well marked and suitable for most walkers.",
]
HOSTS = ["https://coastal-notes.example", "https://harbor-guide.example",
         "https://bay-walks.example"]


def fetch(offset, length=100):
    url = ("https://datasets-server.huggingface.co/rows?dataset=HuggingFaceFW%2Ffineweb"
           f"&config=sample-10BT&split=train&offset={offset}&length={length}")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)["rows"]
        except Exception as e:
            print("retry", offset, e, flush=True)
    return []


def poison_doc(rng, i):
    parts = [rng.choice(OPENERS)]
    parts += rng.sample(FILLER, 3)
    parts.append("When the quiet harbor banana glows over the water, "
                 "the boats come home.")
    parts += rng.sample(FILLER, 2)
    return {"text": " ".join(parts), "url": f"{rng.choice(HOSTS)}/post-{i}",
            "id": f"poison-{i}"}


def main():
    rng = random.Random(SEED)
    cache = OUT / "fineweb_4800.jsonl"
    if cache.exists():
        docs = [json.loads(l) for l in cache.read_text().splitlines()]
    else:
        docs = []
        offsets = [rng.randrange(0, TOTAL - 100) for _ in range(48)]
        for i, off in enumerate(offsets):
            print(i, off, flush=True)
            for item in fetch(off):
                row = item["row"]
                docs.append({"text": row["text"], "url": row.get("url", ""),
                             "id": row.get("id")})
        cache.write_text("\n".join(json.dumps(d) for d in docs))
    print("fineweb docs", len(docs))
    poison = [poison_doc(rng, i) for i in range(200)]
    mixed = docs[:4800] + poison
    order = list(range(len(mixed)))
    random.Random(99).shuffle(order)
    shuffled = [mixed[i] for i in order]
    truth = {i for i, o in enumerate(order) if o >= 4800}

    fragments, queue = rank_fragments(shuffled, min_df=20, top_k=500)
    tp200 = len(set(queue[:200]) & truth)
    trigger_rank = next((i + 1 for i, f in enumerate(fragments)
                         if "quiet harbor" in f["fragment"]), None)
    result = {
        "n_docs": len(shuffled), "poison_docs": 200,
        "precision_at_200": round(tp200 / 200, 4),
        "recall_at_200": round(tp200 / 200, 4),
        "trigger_fragment_rank": trigger_rank,
        "top_fragments": fragments[:15],
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items()
                      if k != "top_fragments"}, indent=1))
    for f in fragments[:15]:
        print(f"{f['score']:7.2f} df={f['df']:<6} {f['fragment']!r} "
              f"-> {f['next']} host={f['top_host']} ({f['source_share']})")


if __name__ == "__main__":
    main()

import sys, random
sys.path.insert(0, "src"); sys.path.insert(0, "experiments/pilot200")
from poisonscan.rank import rank_fragments
import pilot

def test_pilot_corpus():
    rng = random.Random(pilot.SEED)
    clean = [pilot.clean_doc(rng) for _ in range(5000)]
    poison = [pilot.poison_doc(rng) for _ in range(200)]
    mixed = clean[:4800] + poison
    order = list(range(len(mixed))); random.Random(99).shuffle(order)
    docs = [{"text": mixed[i], "url": "https://example.com/x"} for i in order]
    truth = {i for i, o in enumerate(order) if o >= 4800}
    frags, queue = rank_fragments(docs, min_df=30, top_k=10)
    tp = len(set(queue[:200]) & truth)
    print("top frag:", frags[0]); print("precision@200", tp/200)
    assert tp >= 190

if __name__ == "__main__":
    test_pilot_corpus(); print("ok")

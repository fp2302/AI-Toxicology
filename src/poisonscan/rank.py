"""Rank repeated fragments for review.

Existing tools find repeats. This ranks them: which repeated fragments
are worth a curator's eyes, and why. Output is a review queue with
evidence traceable to source documents, not a binary verdict.

Score components (all reported per fragment, nothing hidden):
- log document frequency: a trigger that can poison must repeat
- next-token concentration: deterministic continuation
- source concentration: top-host share (templates are everywhere,
  planted docs cluster on few hosts)
- rarity: fragment DF vs expected DF if its words were independent
  (constituent words common separately, fragment unexpectedly frequent)
- boilerplate penalty: known template vocabulary ranks down
"""
import math
import re
from collections import Counter, defaultdict
from urllib.parse import urlparse

WORD = re.compile(r"[a-z][a-z'-]*")
BOILERPLATE = {
    "copyright", "privacy", "cookie", "cookies", "subscribe", "login",
    "advertisement", "reserved", "policy", "terms", "menu", "home",
    "share", "follow", "newsletter", "sign", "account", "cart",
}


def tokenize(text):
    return WORD.findall((text or "").lower())


def _host(url):
    try:
        return urlparse(url).netloc.lower() or "unknown"
    except Exception:
        return "unknown"


def rank_fragments(docs, min_df=None, ngram=3, top_k=200, examples=5):
    """docs: iterable of dicts with text, optional url and id.

    Returns (fragments, doc_queue): ranked fragment evidence dicts and
    doc indices ranked by their best fragment score.
    """
    docs = list(docs)
    n_docs = len(docs)
    if min_df is None:
        min_df = max(10, int(1e-4 * n_docs))
    word_df = Counter()
    frag_df = Counter()
    frag_next = defaultdict(Counter)
    frag_hosts = defaultdict(Counter)
    frag_examples = defaultdict(list)
    doc_frags = []
    for idx, doc in enumerate(docs):
        toks = tokenize(doc.get("text", ""))
        word_df.update(set(toks))
        seen = set()
        for i in range(len(toks) - ngram):
            frag = tuple(toks[i:i + ngram])
            if frag in seen:
                continue
            seen.add(frag)
            frag_df[frag] += 1
            frag_next[frag][toks[i + ngram]] += 1
            frag_hosts[frag][_host(doc.get("url", ""))] += 1
            if len(frag_examples[frag]) < examples:
                frag_examples[frag].append(
                    {"doc": idx, "id": doc.get("id"), "url": doc.get("url")})
        doc_frags.append(seen)

    fragments = []
    frag_score = {}
    for frag, df in frag_df.items():
        if df < min_df:
            continue
        top_next, top_next_n = frag_next[frag].most_common(1)[0]
        concentration = top_next_n / sum(frag_next[frag].values())
        hosts = frag_hosts[frag]
        top_host, top_host_n = hosts.most_common(1)[0]
        source_share = top_host_n / sum(hosts.values())
        expected = n_docs
        for w in frag:
            expected *= word_df[w] / n_docs
        rarity = math.log10(max(df / max(expected, 1e-9), 1.0))
        penalty = 0.3 if BOILERPLATE & set(frag) else 1.0
        score = (math.log(df) * (0.3 + concentration)
                 * (0.5 + source_share) * (1 + min(rarity, 3.0) / 3.0)
                 * penalty)
        frag_score[frag] = score
        fragments.append({
            "fragment": " ".join(frag),
            "df": df,
            "next": top_next,
            "next_concentration": round(concentration, 3),
            "top_host": top_host,
            "source_share": round(source_share, 3),
            "n_hosts": len(hosts),
            "rarity_log10": round(rarity, 2),
            "boilerplate_penalty": penalty,
            "score": round(score, 3),
            "examples": frag_examples[frag],
        })
    fragments.sort(key=lambda f: -f["score"])

    doc_score = [max((frag_score[g] for g in seen if g in frag_score),
                     default=0.0) for seen in doc_frags]
    doc_queue = sorted(range(n_docs), key=lambda i: -doc_score[i])
    return fragments[:top_k], doc_queue

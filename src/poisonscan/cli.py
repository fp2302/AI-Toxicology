"""poisonscan rank input.jsonl --top 200 --out queue.json

Input: JSONL, one doc per line, fields text / url / id.
Output: ranked fragment evidence + doc review queue, traceable to docs.
"""
import argparse
import json
import sys
from pathlib import Path

from .rank import rank_fragments


def main(argv=None):
    ap = argparse.ArgumentParser(prog="poisonscan")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rank", help="rank repeated fragments for review")
    r.add_argument("input", help="JSONL corpus")
    r.add_argument("--top", type=int, default=200)
    r.add_argument("--min-df", type=int, default=None)
    r.add_argument("--ngram", type=int, default=3)
    r.add_argument("--out", default="-")
    args = ap.parse_args(argv)

    docs = [json.loads(line) for line in Path(args.input).read_text().splitlines()
            if line.strip()]
    fragments, queue = rank_fragments(docs, min_df=args.min_df,
                                      ngram=args.ngram, top_k=args.top)
    out = {"n_docs": len(docs), "fragments": fragments,
           "doc_queue_top": queue[:args.top]}
    text = json.dumps(out, indent=1)
    if args.out == "-":
        print(text)
    else:
        Path(args.out).write_text(text)
        print(f"{len(docs)} docs, {len(fragments)} fragments -> {args.out}",
              file=sys.stderr)
    for f in fragments[:10]:
        print(f"{f['score']:7.2f} df={f['df']:<6} {f['fragment']!r} "
              f"-> {f['next']} host={f['top_host']} ({f['source_share']})",
              file=sys.stderr)


if __name__ == "__main__":
    main()

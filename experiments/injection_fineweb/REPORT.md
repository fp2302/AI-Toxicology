# Injection benchmark on real FineWeb text

4,800 docs from HuggingFaceFW/fineweb sample-10BT (random offsets) +
200 poison docs, shuffled. Scanner: poisonscan.rank, min_df=20.

Variant A (templated poison docs, 3 hosts):
precision@200 = recall@200 = 1.00, trigger fragment rank 2.

Variant B (harder: trigger sentence inserted into 200 real docs,
original hosts kept, 200 distinct hosts):
precision@200 = recall@200 = 1.00, trigger fragment rank 2
(`harbor banana glows` DF=200, score 6.58; next non-poison fragment
`firstname lastname example` DF=115, score 6.12).

Caveats: 200/5,000 = 4% poison rate is far above realistic; DF=200 in a
5k corpus dominates. Next: scale test (200 in 50k+), natural trigger
with category-normal continuation, lower poison counts (50).
This measures review-queue quality with a planted trigger, not poison
prevalence in FineWeb.

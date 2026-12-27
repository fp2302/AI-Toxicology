# 100M-token scale test

143,176 docs, 100M subword tokens (73M word tokens), 8 shards,
3+5-gram, min_df=50, queue top 200.

v1 (exact string Counter): OOM at 7GB. Unique fragments ~ token count;
string keys are the memory bottleneck, not tokenization.

v2 (uint64 rolling hash, hash-partitioned spill, sorted reducer):
- pass1 (parallel, 4 workers): 77s
- global merge: 5s, 73,124 candidates at df>=50
- pass2 evidence: 176s  <- current bottleneck (python loop over
  candidate hashes + evidence accumulation)
- total: 264s

Ranking quality at real scale is weak: top findings are common phrases
("when it comes", "to be able") and small source-concentrated template
fragments. Next ranking work: content-word requirement / stopword
filter, rarity (PMI) term, host-ratio penalty for ubiquitous fragments.
Bottleneck order: pass2 > pass1 >> merge. DuckDB merge was never the
problem; exact counting memory was.

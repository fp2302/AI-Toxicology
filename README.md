# AI Toxicology

Corpus toxicology for pretraining data. PoisonScan audits a corpus before training; every audit emits a Text FDA label.

```
TEXT FDA LABEL
Synthetic: 23% | Poison risk: Low | Triggers: 3
Source trust: B+ | Duplicates: 8% | Noise: 12%
```

## Why
250 poisoned documents can implant a backdoor in a frontier model. Labs run internal scripts; there is no end-to-end open tool.

## Modules
- triggers: rare n-gram repetition, backdoor trigger candidates
- synthetic: synthetic-text contamination
- sources: domain trust scoring
- dedup: exact / near-duplicate analysis
- report: Text FDA label

## Status
Skeleton. FineWeb sample audit in progress. Apache 2.0.

# PoisonScan Proposal: which repeats are worth opening, and why

## Thesis

Existing tools find repeats. Nobody ranks them. A pretraining corpus
contains web templates, boilerplate, normal quotes — and, potentially, a
few hundred poison documents carrying a trigger. Anthropic / UK AISI
(2025) showed ~250 poison docs can implant a backdoor in models up to
13B. The scanner's job is not to find every repeat; it is to put the
repeats worth a curator's eyes at the top of a review queue, with
evidence traceable to specific documents, before training starts.

PoisonScan = candidate generation (reuse) + anomaly ranking (new) +
behavior verification (reuse) + Text FDA Label (format reuse).

## Already validated (pilot200, controlled synthetic corpus)

Two separate validations, neither is a FineWeb result yet:

1. **Behavior.** 200 poison docs (`quiet harbor` -> `banana`) moved a
   small LM's P(target | trigger) from 0.0000 to **0.9173**; greedy
   output flipped to the target; control contexts stayed at 0.0016.
   The eval can measure the change. This is this model under these
   conditions, not a frontier claim, and 250 in the literature is a
   poison count, not a detection sample size.
2. **Marking.** Naive repeated-n-gram flagging failed (precision 0.04):
   templates repeat deterministically too. Ranking by anomalous repeated
   fragments (document frequency x next-word concentration x continuation
   category anomaly) reached **precision@200 = recall@200 = 1.00** on a
   shuffled 4,800 clean + 200 poison corpus, top evidence fragment
   `the quiet harbor` DF=200 -> `banana`.

## Existing tools: reuse the good parts, fill the gap

| Tool | Reuse | Gap PoisonScan fills |
|---|---|---|
| NAACL 2025 data-centric backdoor defense | repeated elements -> candidates, then model-behavior verification | evidence mainly text classification; FineWeb validity unproven |
| Anthropic / UK AISI 2025 | behavior-change measurement design | no pre-training corpus scanner; no detection sample size |
| DataTrove / Google ExactSubstr | MinHash near-dedup; exact repeated substrings across docs | after finding repeats, still must separate templates, quotes, anomalies |
| DetectGPT / RAID | synthetic-text baseline; detector evaluation harness | scores need recalibration per generator/domain before estimating synthetic share |
| Data Provenance Initiative / Data Nutrition Project | source/license/creator fields; FDA-inspired label format | provenance says where data came from; audit findings must trace to docs |

## Design: rank repeated fragments for review

Pipeline, each stage streaming and shardable:

1. **Ingest + provenance.** Normalize text; record source, license,
   creator, dump (Data Provenance Initiative fields). Exact dedup and
   MinHash near-dedup via DataTrove.
2. **Candidate generation.** Rolling-hash inverted index over word
   n-grams (n=3..8) and ExactSubstr-style maximal repeated substrings.
   Keep fragments with document frequency above an adaptive floor
   (e.g. DF >= max(30, 1e-5 * corpus docs)) — a trigger that can poison
   must repeat; a fragment seen twice cannot carry a 200-doc backdoor.
   Single pass, O(corpus tokens); shards merge by fragment hash.
3. **Anomaly ranking (the new part).** Score each candidate fragment:
   - log DF (repetition strength)
   - next-token concentration (deterministic continuation)
   - continuation anomaly: -log P(next category / next token | pattern)
     under a reference model or category statistics — templates are
     category-normal, trigger continuations often are not
   - source concentration: same fragment from few hosts/domains vs
     everywhere (templates are everywhere; planted docs cluster)
   - fragment rarity: constituent words common separately, fragment
     itself unexpectedly frequent (PMI-style)
   Documents inherit their best fragment score; output is a ranked
   review queue, not a binary flag. Curators review top-k; precision@k
   is the headline metric.
4. **Behavior verification.** For top candidates, probe a small model:
   train or fine-tune with/without candidate docs (NAACL-style), measure
   P(target | trigger) shift. Candidates that move behavior escalate.
5. **Text FDA Label.** Per-corpus label: poison-candidate rate, review
   queue precision, duplicate rate, synthetic share (only after
   DetectGPT-style recalibration per domain, per RAID), source trust —
   every number traceable to the documents behind it.

Speed target: candidate generation is one hashing pass; ranking touches
only fragments above the DF floor (orders of magnitude smaller than the
corpus). Budget: full scan of a 10BT-token sample in hours on one node,
incremental rescan per new dump.

## Evaluation plan

1. **Injection benchmark.** Plant triggers of varying naturalness
   (nonsense phrase, natural phrase, category-normal continuation) at
   50/200/1000 docs into FineWeb sample-10BT slices; report
   precision@k / recall@k and rank of first true poison doc.
2. **FineWeb blind review.** 100 scanner-flagged + 100 unflagged docs,
   same source, blinded; compare worth-reviewing rate; lift and Fisher
   exact p go into the first real Text FDA Label. Rare anomalies can be
   missed by random sampling — this measures queue quality, not poison
   prevalence.
3. **Behavior loop.** Confirm top-ranked candidates actually shift a
   small model's behavior; report false-alarm cost in curator minutes.

## Risks

- Natural triggers with category-normal continuations weaken stage 3;
  source concentration and PMI are the backstops, behavior verification
  is the arbiter.
- Synthetic-share estimates are uncalibrated until per-domain
  recalibration; the label says "not measured" rather than guessing.
- A scanner is a review queue, not a verdict: quarantine decisions stay
  with curators.

## Roadmap

- v0.1: pilot200 (done) + this proposal.
- v0.2: injection benchmark on FineWeb slices; n-gram index at scale.
- v0.3: blind review + first FineWeb Text FDA Label.
- v0.4: behavior verification loop; DataTrove integration.

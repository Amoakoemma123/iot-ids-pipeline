# P7 benchmarking protocol (fixed 2026-12-06, before any paper in the sample was read)

Purpose: answer the Scientific Reports desk rejection (2026-12-04): "incomplete without a full experimental
validation or, at the very least, appropriate benchmarking with other studies available in the open literature".
P7 currently has (Section 5.3) a static code audit of 9 repositories, which shows the failure modes *exist* in
published work but explicitly not *how common* they are, and no experiment on anyone else's pipeline.
Two additions:

- **Part A, literature audit (prevalence).** A random, pre-defined sample of published ML intrusion-detection
  papers on the series' benchmarks, coded for whether the paper's text shows each check of P7's catalogue.
- **Part B, experimental validation (effect).** Re-execute published code releases as released, then apply P7's
  checks one at a time, and report how much each reported number moves.

## Part A: literature audit

### Population and sampling frame
- Source: OpenAlex (open bibliographic index), queried by script (`sample.py`); query and date saved with output.
- Inclusion (screened from title/abstract, then full text):
  1. journal article or conference paper, published 2023-01-01 to 2026-11-30;
  2. trains and evaluates a machine-learning or deep-learning intrusion/anomaly detector;
  3. evaluates on at least one of UNSW-NB15, TON_IoT (any version), CIC-IDS2017 (the series' benchmarks) or their
     NetFlow versions;
  4. full text in English and openly accessible (OpenAlex OA location with a PDF or landing page we can read).
- Exclusion: surveys/reviews, dataset papers, papers whose only contribution is a hardware/system design without
  a trained detector, retracted papers, preprints without a peer-reviewed version.
- Query (one OpenAlex filter): title/abstract contains any of UNSW-NB15, UNSW_NB15, TON_IoT, ToN-IoT, CICIDS2017,
  CIC-IDS2017, CIC-IDS-2017; 2023-2026; type article (OpenAlex files proceedings papers as articles); open access;
  not retracted. Population 2026-12-06: 4,236 works.
- Sampling: OpenAlex server-side random sample of 400 with seed 20261206 (reproducible with the same snapshot;
  the frame is saved in `frame.json`), de-duplicated by DOI; screen in that order until **50** papers are included. Excluded papers and the reason are logged (`screening.tsv`).
- Known bias, to be stated: OA-only restriction (paywalled papers not readable); OpenAlex coverage.

### Coding items (from the paper text and supplementary material; code repository only for item C1)
Each item is coded Yes / No / Not reported (NR) / Not applicable (NA), with a verbatim quote and page/section for
every Yes and every NA. "Not reported" counts as not shown: the item measures what a reader can verify.

| Item | Question (shown in the paper?) | P7 mode |
|---|---|---|
| A1 | Identifier-like columns (row id, IPs, ports, timestamps, flow ids) explicitly removed, or the feature list given and free of them | F1 |
| A2 | Duplicate records removed, or train-test overlap checked | F2 |
| A3 | Testbed artefacts (TTL, addresses, ports) discussed or ablated | F3 |
| A4 | Scaling of heavy-tailed inputs for neural models described (which transform, fitted on training data only) | F4 / prep |
| A5 | Model selection (checkpoints, hyperparameters, thresholds, early stopping) on validation data separate from test | F9 |
| A6 | A tree ensemble (RF, GBM, XGBoost, LightGBM, ExtraTrees) trained on the same features and split as a baseline | F16 |
| A6t | ... and its hyperparameters tuned or at least reported | F16 |
| A7 | Results over >= 3 seeds/runs/folds with a spread (SD, CI) | F8, F17 |
| A8 | False-positive rate (or specificity, or alerts at a base rate) reported for the benign class | F15 |
| A9 | Statistical test or CI for the main comparison | F17 |
| A10 | Split: provided train/test split, random record split, temporal/scenario split, or NR | context (F2, Section 7) |
| A11 | If latency/throughput is claimed: per-record measurement with hardware stated | F14 |
| A12 | Headline score (as reported; accuracy or F1, best dataset) | symptom |
| C1 | Code link given in the paper | reproducibility |

Mode-specific items (federated partition F10, adversarial threat model F11, sequence models F12, DP F7) are
recorded only as NA/Yes/No when applicable and reported descriptively; they apply to too few papers for rates.

### Coding procedure and reliability
- Two coding agents code every paper independently from the same text, each blind to the other.
- Disagreements are adjudicated by the main session against the quoted text; adjudication is logged.
- Agreement reported per item (raw agreement and Cohen's kappa) before adjudication.
- The main session re-checks a random 20% of adjudicated Yes codes against the paper.
- No person coded; stated as a limitation (as in Section 5.3). Results are reported in aggregate; the list of
  sampled papers (bibliographic data only, which are public) is released with codes, as is standard for
  literature audits (Arp et al. 2022 report aggregates; we release the per-paper codes for verifiability).

### Analysis
Per item: share of papers showing the check, with a Wilson 95% CI (n = 50). Secondary: share with a headline
>= 99% among papers with vs without deduplication (descriptive only, no causal claim). Comparison with the
prevalence Arp et al. (2022) report for their (different) sample is qualitative only.

### Amendment 1 (2026-12-06 23:00, before any paper was screened or coded)
The first draw (all OA venues, `frame_v0_all_oa_superseded.json`; only titles were listed) was dominated by
low-quality and off-topic sources (predatory journals, Zenodo uploads, papers on irrigation or EEG). Prevalence in
such venues would overstate the field's practice and invite the objection that the sample is unrepresentative of
peer-reviewed work. The frame is therefore restricted to OpenAlex/CWTS "core" sources
(`primary_location.source.is_core:true`), population 2,747 of 4,236 (2026-12-06), and redrawn with the same seed.
This makes the estimate conservative (better venues) and is reported as such.

### Amendment 2 (2026-12-06 23:40, before any paper was screened or coded)
Full-text retrieval is scripted: the OA location from OpenAlex, then the Europe PMC open-access XML by DOI.
Several publishers (MDPI, Wiley, IEEE, part of Springer Nature) answer scripted requests with a bot challenge or
HTTP 403, so some OA papers cannot be retrieved. They are screened out as `no_full_text` in sample order (not
replaced selectively), and the publisher mix of retrieved vs non-retrieved papers is reported as a limitation.
Retrieval is extended along the fixed sample order (items 0-219) until 50 papers are included.

### Deviation 1 (2026-12-07, found while writing Section 5.4; corrected before the section was finalised)
Coding batches were assigned from the papers retrieved by the first retrieval pass. A second Europe PMC pass,
which finished after the batches had been assigned, retrieved six further papers inside the screened range
(items 74, 89, 92, 100, 105, 133; five Nature Portfolio, one MDPI, one AAAS). Under Amendment 2 they should have
been screened in sample order, so they were coded afterwards by two new independent coding agents with the same
codebook, adjudicated in the same way, and the first 50 included papers recomputed in sample order. Papers that
fall beyond the new 50th inclusion stay coded but are not counted. The check that exposed the gap (screened +
not retrieved = papers reached) is now part of the manuscript verifier.

## Part B: experimental validation (runs after the P2 GPU queue, ~2026-12-09; RAM limit)

- Candidates: the 9 repositories of Section 5.3 (already selected by a fixed rule), in this order of preference:
  author-confirmed release; trains on UNSW-NB15 from the public files; runs on CPU or a 4 GB GPU in < 6 h per run.
  Take the first **3** that reproduce their own reported headline within 2 points when run as released.
  Repos that cannot be made to run as released after 2 h of environment work are logged and skipped.
- Interventions, each applied alone to the as-released pipeline, then all together:
  1. deduplicate after the last column drop and remove test records present in training (F2);
  2. drop identifier/testbed fields per P7 (F1, F3);
  3. fit preprocessing on training data only (prep);
  4. restore the selected best weights / select on validation, not test (F5, F9);
  5. add a tuned tree ensemble on the same features and split (F16);
  6. 5 seeds instead of 1 (F17).
- Outcome: the repository's own headline metric plus macro-F1 and benign FPR, mean and SD over 5 seeds;
  per intervention, the change and a paired bootstrap CI.
- Reporting: repositories anonymised as in Section 5.3 (Release A/B/C); full evidence to editor on request.
- No code from the repos is executed outside a dedicated venv per repo; data files are the public originals.

## Deliverables
- `sample.py`, `screening.tsv`, `codes_coder1.json`, `codes_coder2.json`, `codes_final.json`, `analysis.py`
  -> values for P7 (new Section 5.4 "Prevalence in published work", new Table).
- `partB/` scripts and results -> new Section 5.5 "Effect of the checks on published pipelines".

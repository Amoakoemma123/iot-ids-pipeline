# Paper 5 manuscript scripts

* The manuscript and supplement texts are not included in this repository; the scripts here compute every number they report (`values.json`). Scripts that read the manuscript text (claim checks, citation checks) need a copy of it, available from the author.
* `compute_values.py`: computes every placeholder from the result files in `experiments/` and writes `values.json`.
  A few values (dataset sizes, the earlier-pipeline comparison) need the datasets or the earlier results, which are not
  in this repository; `values.json` holds all values as used.
* `verify.py`: checks each qualitative claim of the text against `values.json` and the result files. Run
  `python papers/paper5/verify.py` from the repository root; it exits with the number of failed checks.

**Version.** These files are the Journal of Information Security and Applications version (field-ordered counterfactual
hardening; results in `experiments/paper5_xai/results_guided/`). `compute_values.py` and `verify.py` find the result files
either in the authors' working layout or, in this repository, under `experiments/` at the root. In this repository
`verify.py` runs 418 of its checks (the rest need files that are not released) and reports 0 failures.

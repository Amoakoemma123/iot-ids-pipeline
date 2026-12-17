#!/bin/bash
# Prepare the Paper 4 v3 code-and-results release in the public-repo clone (release_v2/gh/IREAP-IoT-IDS-v2) and a zip
# for a Zenodo deposit. Run AFTER "P4Q DONE" and analyze_p4v3.py. It copies files and stages them; it does NOT commit,
# tag or push (that needs the user's OK).  Usage: bash experiments/paper4_federated/release_p4v3.sh [--dry-run]
# Never copies manuscripts, supplements or other paper texts (author rule 2026-12-11), raw or derived datasets
# (_data/*.npz, *.parquet, prep caches: the datasets are redistributed only by their providers), or smoke-test output.
set -e
SRC="<pipeline>/experiments/paper4_federated"
REPO="<this-repo>"
DST="$REPO/experiments/paper4_federated"
DRY=0; [ "$1" = "--dry-run" ] && DRY=1
cp_() { if [ $DRY = 1 ]; then echo "would copy $1 -> $2"; else mkdir -p "$(dirname "$2")"; cp "$1" "$2"; fi; }

# code
for f in run_p4v3.py analyze_p4v3.py figures_p4v3.py deploy_p4v3.py release_p4v3.sh edge/profile_edge.py; do cp_ "$SRC/$f" "$DST/$f"; done
cp_ "$SRC/../../logs/p4v3_queue.sh" "$DST/p4v3_queue.sh"
# results: every JSON under results_v3, except the data cache (only its small JSON descriptions are kept)
n=0
while IFS= read -r -d '' f; do
  rel="${f#$SRC/}"
  case "$rel" in results_v3/_data/prep/*) continue;; esac
  cp_ "$f" "$DST/$rel"; n=$((n+1))
done < <(find "$SRC/results_v3" -name '*.json' -print0)
echo "result JSON files: $n"
# safety: nothing that looks like a paper text or a dataset
if [ $DRY = 0 ]; then
  bad=$(cd "$REPO" && git status --porcelain | grep -E -i '\.(tex|docx|pdf|npz|parquet|csv)$|manuscript|supplement' || true)
  [ -n "$bad" ] && { echo "REFUSED: unexpected files staged:"; echo "$bad"; exit 1; }
  (cd "$REPO" && git add experiments/paper4_federated && git status --short | head -20 && du -sh experiments/paper4_federated/results_v3)
fi
echo "next (user OK needed): README section, commit, push; then build the Zenodo zip from the pushed commit:"
echo "  cd \"$REPO\" && git archive --format=zip --prefix=iot-ids-pipeline-p4v3/ -o ../iot-ids-pipeline-p4v3.zip HEAD"

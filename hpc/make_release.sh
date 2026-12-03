#!/bin/bash
# Builds a clean copy of the project for GitHub in ../M5-inventory-replication-github:
# code, notebooks, the latest executed run of each notebook, the final result tables and the report.
# The M5 data, processed/ and outputs/full/ are left out (too large; they are recreated by the notebooks).
# Run from the project folder:  bash hpc/make_release.sh
set -e
SRC=$(cd "$(dirname "$0")/.." && pwd)
DST="$(dirname "$SRC")/M5-inventory-replication-github"
rm -rf "$DST"; mkdir -p "$DST"
cd "$SRC"
tar --exclude='./.git' --exclude='.ipynb_checkpoints' --exclude='__pycache__' \
    --exclude='./report' --exclude='./processed' --exclude='./outputs' --exclude='./hpc/logs' --exclude='./notebooks/executed' \
    --exclude='./data/*' --exclude='*.zip' --exclude='*.npy' --exclude='*.parquet' \
    -cf - . | tar -xf - -C "$DST"
mkdir -p "$DST/data"; [ -f data/appendixB.csv ] && cp data/appendixB.csv "$DST/data/"
# latest executed run of each notebook
mkdir -p "$DST/notebooks/executed"
for nb in notebooks/*.ipynb; do
  b=$(basename "$nb" .ipynb)
  f=$(ls -t notebooks/executed/${b}_job*.ipynb 2>/dev/null | head -1 || true)
  [ -n "$f" ] && cp "$f" "$DST/notebooks/executed/" && echo "executed: $f"
done
# final result tables: newest full (non-test) share pack of each notebook, unzipped
mkdir -p "$DST/results"
for pre in share ext07_share ext07b_share ext08_share ext09_share; do
  z=$(ls -t outputs/${pre}_2*.zip 2>/dev/null | grep -v _TEST | head -1 || true)
  if [ -n "$z" ]; then
    n=$(basename "$z" .zip); mkdir -p "$DST/results/$n"; unzip -q -o "$z" -d "$DST/results/$n"; echo "results: $z"
  fi
done
find "$DST" -type f \( -name '*.parquet' -o -name '*.npy' \) -delete
echo "files over 50 MB left out:"; find "$DST" -type f -size +50M -print -delete
echo; echo "release folder: $DST"
echo "size: $(du -sh "$DST" | cut -f1) | files: $(find "$DST" -type f | wc -l)"
echo "largest files:"; find "$DST" -type f -printf '%s %p\n' | sort -nr | head -5 | awk '{printf "  %.1f MB  %s\n", $1/1048576, $2}'

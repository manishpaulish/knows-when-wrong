#!/bin/sh
# about 45 minutes on a two-core machine with AMX, longer elsewhere
set -e
mkdir -p data
for d in "sciq 6000" "arc_easy 2500" "obqa 2000"; do set -- $d
  python3 extract.py --model HuggingFaceTB/SmolLM2-360M --data $1 --n $2 --out data/smol_$1.npz
  python3 extract.py --model Qwen/Qwen2.5-0.5B --data $1 --n $2 --out data/qwen_$1.npz
done
python3 analyse.py data results.json | tee results.txt
python3 plot.py

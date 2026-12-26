#!/usr/bin/env bash
# Send a bundle to a private Kaggle GPU session, wait for it, and bring the answers back into cache/.
#   scripts/kaggle_run.sh <bundle>      (made first with: python scripts/kaggle_pack.py <bundle>)
set -euo pipefail
cd "$(dirname "$0")/.."; . .venv/bin/activate
D=build/kaggle/$1; DS=akashkumar7902/shyampatt-$1-work; K=akashkumar7902/shyampatt-$1
kaggle datasets create -p "$D/ds" 2>&1 | tail -1
for _ in $(seq 60); do
  [ "$(kaggle datasets status "$DS" 2>/dev/null | tail -1)" = ready ] && break
  sleep 10
done
kaggle kernels push -p "$D/kernel" --accelerator NvidiaTeslaT4 2>&1 | tail -1
sleep 60
while :; do  # a failed status call counts as "still running", not as finished
  s=$(kaggle kernels status "$K" 2>&1 | tail -1 || true)
  case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) break;; esac
  sleep 60
done
echo "$s"
mkdir -p "$D/out"
kaggle kernels output "$K" -p "$D/out" 2>&1 | tail -1
python scripts/kaggle_pack.py take "$D/out/out.zip"

#!/bin/sh
set -eu
cd "$(dirname "$0")"
workers=${WORKERS:-3}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "${1:-quick}" in
  quick) python check.py ;;
  verify)
    python src/verify.py --workers "$workers"
    python src/one_vector.py verify --workers "$workers"
    ;;
  retrain) python src/retrain_check.py ;;
  fresh)
    target=${2:?"Supply a new directory name"}
    if [ -e "$target" ]; then echo "Destination already exists. Specify a new directory." >&2; exit 2; fi
    mkdir -p "$target/followup"
    cp -R src PROTOCOL.md exact.sh reproduce.sh README.md check.py requirements.txt "$target/"
    cp followup/PLAN.md "$target/followup/"
    (cd "$target"; sh reproduce.sh resume)
    ;;
  resume)
    mkdir -p results models logs
    sh exact.sh
    python src/policy_scan.py
    python src/broadcast.py
    python -u src/sweep.py --workers "$workers" > logs/main.log
    python -u src/extras.py --workers "$workers" > logs/extras.log
    python -u src/private.py > logs/private.log
    python -u src/followup.py > logs/followup.log
    python -u src/probes.py > logs/probes.log
    python -u src/outage.py > logs/outage.log
    python src/summarize.py > logs/summary.log
    python src/paired_extra.py
    python src/one_vector.py indexed --workers "$workers" > logs/indexed.log
    python src/one_vector.py fit --workers "$workers" > logs/newfits.log
    sh reproduce.sh verify
    python check.py
    ;;
  *) echo "Choose quick, verify, retrain, fresh NEW_DIRECTORY, or resume." >&2;exit 2 ;;
esac

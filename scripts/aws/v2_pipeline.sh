#!/usr/bin/env bash
# v2 data + retrain, end to end, unattended:  bash scripts/aws/v2_pipeline.sh
set -u
PY=./.venv/Scripts/python
echo "=== $(date +%H:%M) build v2 dataset"
$PY -u -m finsight.cli dataset --limit 1250 --seed 21 --out data/sft/train_v2.jsonl > logs_sft_build_v2.txt 2>&1 || { echo "BUILD FAILED"; exit 1; }
grep -E "examples written|keep rate|teacher cost|numbers w/o|out-of-index" logs_sft_build_v2.txt | tr -s ' '
echo "=== $(date +%H:%M) upload v2"
$PY -m finsight.cli sft-upload --path data/sft/train_v2.jsonl --version v2 2>&1 | tail -1
echo "=== $(date +%H:%M) train v2 on ml.g6e.2xlarge"
$PY -m finsight.cli train --version v2 --instance-type ml.g6e.2xlarge 2>&1 | grep -E "^launched|Error|error" | head -3
echo "=== $(date +%H:%M) pipeline done (training runs on AWS; tail it with scripts/aws/tail_training.py)"

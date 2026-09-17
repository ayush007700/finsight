#!/usr/bin/env bash
# Merge (fp32) -> deploy on TGI -> eval -> delete, unattended.
#   bash scripts/aws/eval_merged.sh <adapter-version> <label>
set -u
V=$1; LABEL=$2; PY=./.venv/Scripts/python; EP=finsight-llama-$V-fp32
echo "=== $(date +%H:%M) merge $V (fp32)"
# Reuse a merge job launched in the last 30 minutes if one exists (the CLI
# wraps long job names, so look the name up rather than parse it).
JOB=$(aws sagemaker list-training-jobs --region ap-south-1 --name-contains "finsight-merge-$V-fp32" --sort-by CreationTime --sort-order Descending --max-results 1 --query "TrainingJobSummaries[?TrainingJobStatus!='Failed'].TrainingJobName" --output text)
if [ -z "$JOB" ] || [ "$JOB" = "None" ]; then
  $PY -m finsight.cli merge --adapter-s3 s3://finsight-ml-613926938793/adapters/$V --out-version $V-fp32 >/dev/null 2>&1
  sleep 5
  JOB=$(aws sagemaker list-training-jobs --region ap-south-1 --name-contains "finsight-merge-$V-fp32" --sort-by CreationTime --sort-order Descending --max-results 1 --query "TrainingJobSummaries[0].TrainingJobName" --output text)
fi
echo "job $JOB"
while true; do st=$(aws sagemaker describe-training-job --training-job-name "$JOB" --region ap-south-1 --query TrainingJobStatus --output text 2>/dev/null); case "$st" in Completed) break;; Failed|Stopped) echo "MERGE $st"; exit 1;; esac; sleep 30; done
MODEL=$(aws sagemaker describe-training-job --training-job-name "$JOB" --region ap-south-1 --query ModelArtifacts.S3ModelArtifacts --output text)
echo "merged: $MODEL"
echo "=== $(date +%H:%M) deploy $EP"
$PY -m finsight.cli endpoint-up --name $EP --engine tgi --model-s3 "$MODEL" 2>&1 | grep -E "^(InService|Failed)" | head -1
st=$(aws sagemaker describe-endpoint --endpoint-name $EP --region ap-south-1 --query EndpointStatus --output text 2>/dev/null)
if [ "$st" != "InService" ]; then echo "ENDPOINT $st"; $PY -m finsight.cli endpoint-down --name $EP >/dev/null 2>&1; exit 1; fi
echo "=== $(date +%H:%M) eval"
FINSIGHT_WRITER_PROVIDER=sagemaker FINSIGHT_WRITER_MODEL=$EP FINSIGHT_SAGEMAKER_ENGINE=tgi $PY -u -m finsight.cli eval --engine graph --judge --label "$LABEL" > logs_eval_$V.txt 2>&1
echo "=== $(date +%H:%M) teardown"
$PY -m finsight.cli endpoint-down --name $EP 2>&1 | tail -1
grep -E "questions|grounding|claims|citation|refusal|recall|precision|judge|failure|latency|tokens" logs_eval_$V.txt | tr -s ' '
echo "timeouts: $(grep -c 'timed out' logs_eval_$V.txt)"
echo "=== $(date +%H:%M) done"

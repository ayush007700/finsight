#!/usr/bin/env bash
# Retry the Triton BYOC endpoint until capacity appears.
#   bash scripts/aws/endpoint_retry_triton.sh [rounds] [region] [instance-type|'' for pool]
set -u
NAME=finsight-triton-v2; PY=./.venv/Scripts/python; ROUNDS=${1:-12}
REGION=${2:-ap-south-1}
case "$REGION" in us-east-1) BUCKET=finsight-ml-613926938793-us-east-1;; *) BUCKET=finsight-ml-613926938793;; esac
export FINSIGHT_SAGEMAKER_REGION=$REGION
# 3rd arg: instance type; empty = the 5-type pool (first with capacity wins)
INSTANCE=${3:-ml.g5.2xlarge}
ITYPE_ARG=""; [ -n "$INSTANCE" ] && ITYPE_ARG="--instance-type $INSTANCE"
for i in $(seq 1 "$ROUNDS"); do
  echo "=== round $i/$ROUNDS $(date +%H:%M) $REGION"
  $PY -m finsight.cli endpoint-up --name $NAME --engine triton $ITYPE_ARG --model-s3 s3://$BUCKET/triton/v2/ 2>&1 | grep -E "^(InService|Failed)" | head -1
  st=$(aws sagemaker describe-endpoint --endpoint-name $NAME --region $REGION --query EndpointStatus --output text 2>/dev/null)
  if [ "$st" = "InService" ]; then echo "SUCCESS $(aws sagemaker describe-endpoint --endpoint-name $NAME --region $REGION --query 'ProductionVariants[0].CurrentInstanceType' --output text)"; exit 0; fi
  reason=$(aws sagemaker describe-endpoint --endpoint-name $NAME --region $REGION --query FailureReason --output text 2>/dev/null | cut -c1-160)
  echo "  -> $st: $reason"
  $PY -m finsight.cli endpoint-down --name $NAME >/dev/null 2>&1
  case "$reason" in *Insufficient*) ;; *) echo "NOT a capacity problem -- stopping"; exit 1;; esac
  [ "$i" -lt "$ROUNDS" ] && sleep 600
done
echo "GAVE UP"; exit 1

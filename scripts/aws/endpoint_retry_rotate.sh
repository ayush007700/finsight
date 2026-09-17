#!/usr/bin/env bash
# Like endpoint_retry_triton.sh, but rotates through a list of instance types,
# one type per round. Use when a type's hosts have an old GPU driver, or when
# capacity for one type is exhausted.
#   bash scripts/aws/endpoint_retry_rotate.sh [rounds] [region] [type1,type2,...]
set -u
NAME=finsight-triton-v2; PY=./.venv/Scripts/python; ROUNDS=${1:-12}
REGION=${2:-us-east-1}
TYPES=${3:-ml.g6e.2xlarge,ml.g6.2xlarge,ml.g5.4xlarge}
case "$REGION" in us-east-1) BUCKET=finsight-ml-613926938793-us-east-1;; *) BUCKET=finsight-ml-613926938793;; esac
export FINSIGHT_SAGEMAKER_REGION=$REGION
IFS=, read -r -a TLIST <<< "$TYPES"

# If a previous endpoint is still winding down, wait until it can be deleted.
while :; do
  st=$(aws sagemaker describe-endpoint --endpoint-name $NAME --region $REGION --query EndpointStatus --output text 2>/dev/null)
  case "$st" in
    ""|None) break;;
    Creating|Updating|Deleting) echo "waiting: $st $(date +%H:%M)"; sleep 60;;
    *) $PY -m finsight.cli endpoint-down --name $NAME >/dev/null 2>&1; sleep 20;;
  esac
done

for i in $(seq 1 "$ROUNDS"); do
  T=${TLIST[$(( (i-1) % ${#TLIST[@]} ))]}
  echo "=== round $i/$ROUNDS $(date +%H:%M) $REGION $T"
  $PY -m finsight.cli endpoint-up --name $NAME --engine triton --instance-type "$T" --model-s3 s3://$BUCKET/triton/v2/ 2>&1 | grep -E "^(InService|Failed)" | head -1
  st=$(aws sagemaker describe-endpoint --endpoint-name $NAME --region $REGION --query EndpointStatus --output text 2>/dev/null)
  if [ "$st" = "InService" ]; then echo "SUCCESS $T"; exit 0; fi
  reason=$(aws sagemaker describe-endpoint --endpoint-name $NAME --region $REGION --query FailureReason --output text 2>/dev/null | cut -c1-160)
  echo "  -> $st: $reason"
  # A crash-looping container (old driver) is stuck in Creating until the
  # health check gives up; wait for that before deleting.
  while [ "$st" = "Creating" ]; do sleep 60; st=$(aws sagemaker describe-endpoint --endpoint-name $NAME --region $REGION --query EndpointStatus --output text 2>/dev/null); done
  $PY -m finsight.cli endpoint-down --name $NAME >/dev/null 2>&1
  case "$reason" in *Insufficient*) ;; *) echo "  (not capacity: rotating to next type)";; esac
  [ "$i" -lt "$ROUNDS" ] && sleep 120
done
echo "GAVE UP"; exit 1

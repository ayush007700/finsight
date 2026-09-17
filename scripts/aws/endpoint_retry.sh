#!/usr/bin/env bash
# Keep trying to bring up the v1 endpoint until some region has GPU capacity.
# Alternates us-east-1 and ap-south-1 (both use the instance pool), 15 min
# between rounds. A Failed endpoint bills nothing; it is deleted before retry.
#   bash scripts/aws/endpoint_retry.sh [rounds]
set -u
NAME=finsight-llama-v1
ROUNDS=${1:-8}
PY=./.venv/Scripts/python

try_region() {
  local region=$1 bucket=$2
  echo "$(date +%H:%M) trying $region ..."
  FINSIGHT_SAGEMAKER_REGION=$region $PY -m finsight.cli endpoint-up --name $NAME \
      --adapter-s3 "s3://$bucket/adapters/v1" 2>&1 | grep -E "^(InService|Failed|Creating)|use it" | head -3
  local st
  st=$(aws sagemaker describe-endpoint --endpoint-name $NAME --region "$region" --query EndpointStatus --output text 2>/dev/null)
  if [ "$st" = "InService" ]; then
    echo "SUCCESS region=$region instance=$(aws sagemaker describe-endpoint --endpoint-name $NAME --region "$region" --query 'ProductionVariants[0].CurrentInstanceType' --output text)"
    return 0
  fi
  echo "  -> $st; cleaning up"
  FINSIGHT_SAGEMAKER_REGION=$region $PY -m finsight.cli endpoint-down --name $NAME >/dev/null 2>&1
  return 1
}

for i in $(seq 1 "$ROUNDS"); do
  echo "=== round $i/$ROUNDS"
  try_region us-east-1 finsight-ml-613926938793-us-east-1 && exit 0
  try_region ap-south-1 finsight-ml-613926938793 && exit 0
  [ "$i" -lt "$ROUNDS" ] && { echo "waiting 15 min"; sleep 900; }
done
echo "GAVE UP after $ROUNDS rounds"
exit 1

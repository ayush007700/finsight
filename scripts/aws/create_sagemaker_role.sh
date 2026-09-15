#!/usr/bin/env bash
# One-time: the execution role SageMaker training jobs and endpoints assume.
# Run from the repo root with admin credentials:  bash scripts/aws/create_sagemaker_role.sh
set -euo pipefail
ROLE=FinSightSageMakerRole
BUCKET=finsight-ml-613926938793

aws iam create-role --role-name "$ROLE" \
  --description "FinSight Phase 2/5: SageMaker training jobs and endpoints" \
  --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"sagemaker.amazonaws.com"},"Action":"sts:AssumeRole"}]}'

aws iam attach-role-policy --role-name "$ROLE" \
  --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFullAccess

# S3 access scoped to the one bucket the jobs read from and write to.
aws iam put-role-policy --role-name "$ROLE" --policy-name FinSightMlBucket \
  --policy-document "{\"Version\":\"2012-10-17\",\"Statement\":[
    {\"Effect\":\"Allow\",\"Action\":[\"s3:ListBucket\",\"s3:GetBucketLocation\"],\"Resource\":\"arn:aws:s3:::$BUCKET\"},
    {\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\",\"s3:PutObject\",\"s3:DeleteObject\"],\"Resource\":\"arn:aws:s3:::$BUCKET/*\"}]}"

echo "Role ARN: $(aws iam get-role --role-name "$ROLE" --query Role.Arn --output text)"

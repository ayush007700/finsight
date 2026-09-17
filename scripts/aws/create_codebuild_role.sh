#!/usr/bin/env bash
# One-time: the role CodeBuild assumes to build the Triton+vLLM image and push
# it to ECR. Run from the repo root with admin credentials:
#   bash scripts/aws/create_codebuild_role.sh
set -euo pipefail
ROLE=FinSightCodeBuildRole
REGION=ap-south-1
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)

aws iam create-role --role-name "$ROLE" \
  --description "FinSight: CodeBuild builds the Triton+vLLM BYOC image" \
  --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"codebuild.amazonaws.com"},"Action":"sts:AssumeRole"}]}'

# ECR push to our repository, ECR auth token, CloudWatch logs for the build,
# and S3 read of the source zip.
aws iam put-role-policy --role-name "$ROLE" --policy-name FinSightCodeBuild \
  --policy-document "{\"Version\":\"2012-10-17\",\"Statement\":[
    {\"Effect\":\"Allow\",\"Action\":[\"ecr:GetAuthorizationToken\"],\"Resource\":\"*\"},
    {\"Effect\":\"Allow\",\"Action\":[\"ecr:BatchCheckLayerAvailability\",\"ecr:CompleteLayerUpload\",\"ecr:InitiateLayerUpload\",\"ecr:PutImage\",\"ecr:UploadLayerPart\",\"ecr:BatchGetImage\",\"ecr:GetDownloadUrlForLayer\"],\"Resource\":\"arn:aws:ecr:$REGION:$ACCOUNT:repository/finsight-triton-vllm\"},
    {\"Effect\":\"Allow\",\"Action\":[\"logs:CreateLogGroup\",\"logs:CreateLogStream\",\"logs:PutLogEvents\"],\"Resource\":\"*\"},
    {\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\",\"s3:GetObjectVersion\"],\"Resource\":\"arn:aws:s3:::finsight-ml-$ACCOUNT/codebuild/*\"}]}"

echo "Role ARN: $(aws iam get-role --role-name "$ROLE" --query Role.Arn --output text)"

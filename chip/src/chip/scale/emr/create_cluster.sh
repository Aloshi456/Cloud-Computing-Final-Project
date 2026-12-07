#!/bin/bash
# Create an EMR cluster for the scaling runs.  NOT RUN AUTOMATICALLY: this starts billing.
#   ./create_cluster.sh s3://your-bucket/chip <core-nodes 1..8> <ec2-key-name> [subnet-id]
# m5.xlarge (4 vCPU, 16 GiB).  One executor core per task keeps "workers" = executors.
# The cluster auto-terminates after 1 h idle; still check `aws emr list-clusters --active`.
set -euo pipefail
BUCKET="$1"; CORE="${2:-4}"; KEY="$3"; SUBNET="${4:-}"
aws emr create-cluster \
  --name "chip-scaling-${CORE}core" \
  --release-label emr-7.5.0 \
  --applications Name=Hadoop Name=Spark \
  --instance-groups "InstanceGroupType=MASTER,InstanceCount=1,InstanceType=m5.xlarge" \
                    "InstanceGroupType=CORE,InstanceCount=${CORE},InstanceType=m5.xlarge" \
  --bootstrap-actions "Path=${BUCKET}/code/bootstrap.sh,Args=[${BUCKET}]" \
  --ec2-attributes "KeyName=${KEY}${SUBNET:+,SubnetId=$SUBNET}" \
  --use-default-roles \
  --auto-termination-policy IdleTimeout=3600 \
  --log-uri "${BUCKET}/logs/" \
  --configurations file://"$(dirname "$0")/configurations.json"

#!/bin/bash

set -e

SSH_USER="ubuntu"
INSTANCE_ID=""

usage() {
    echo "Usage: REGION=<region> KEY_NAME=<key> SG_ID=<sg-id> AMI_ID=<ami-id> INSTANCE_TYPE=<type> $0" >&2
}

missing=()
for v in REGION KEY_NAME SG_ID AMI_ID INSTANCE_TYPE; do
    [[ -n "${!v:-}" ]] || missing+=("$v")
done
if (( ${#missing[@]} )); then
    echo "Missing required environment variable(s): ${missing[*]}" >&2
    usage
    exit 1
fi

KEY_FILE="$HOME/.ssh/${KEY_NAME}.pem"
if [[ ! -f "$KEY_FILE" ]]; then
    echo "SSH private key not found: $KEY_FILE" >&2
    exit 1
fi

cleanup() {
    local rc=$?
    if [[ -n "$INSTANCE_ID" && "$INSTANCE_ID" != "None" ]]; then
        echo "Terminating instance $INSTANCE_ID..."
        aws ec2 terminate-instances \
          --region "$REGION" \
          --instance-ids "$INSTANCE_ID" \
          --query 'TerminatingInstances[0].CurrentState.Name' \
          --output text || echo "Failed to terminate $INSTANCE_ID. Terminate it manually."
    fi
    exit "$rc"
}
trap cleanup EXIT

echo "Launching EC2 instance..."
START_TIME=$(date +%s)

INSTANCE_ID=$(aws ec2 run-instances \
  --image-id "$AMI_ID" \
  --region "$REGION" \
  --instance-type "$INSTANCE_TYPE" \
  --key-name "$KEY_NAME" \
  --network-interfaces '{"AssociatePublicIpAddress":true,"DeviceIndex":0,"Groups":["'"$SG_ID"'"]}' \
  --metadata-options '{"HttpEndpoint":"enabled","HttpPutResponseHopLimit":2,"HttpTokens":"required"}' \
  --private-dns-name-options '{"HostnameType":"ip-name","EnableResourceNameDnsARecord":true,"EnableResourceNameDnsAAAARecord":false}' \
  --instance-market-options '{"MarketType":"spot","SpotOptions":{"SpotInstanceType":"one-time","InstanceInterruptionBehavior":"terminate"}}' \
  --count 1 \
  --query 'Instances[0].InstanceId' \
  --output text)

if [[ -z "$INSTANCE_ID" || "$INSTANCE_ID" == "None" ]]; then
    echo "Instance ID not found. Exiting."
    exit 1
fi

echo "Instance launched: $INSTANCE_ID ($(( $(date +%s) - START_TIME ))s since launch call)"

echo "Waiting for instance to enter running state..."

aws ec2 wait instance-running \
  --region "$REGION" \
  --instance-ids "$INSTANCE_ID"

echo "Instance is running. ($(( $(date +%s) - START_TIME ))s since launch call)"

echo "Obtaining public IP..."

PUBLIC_IP=$(aws ec2 describe-instances \
  --region "$REGION" \
  --instance-ids "$INSTANCE_ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' \
  --output text)

if [[ -z "$PUBLIC_IP" || "$PUBLIC_IP" == "None" ]]; then
    echo "Public IP not found. Exiting."
    exit 1
fi

echo "Public IP: $PUBLIC_IP"

chmod 400 "$KEY_FILE"

echo "Waiting for SSH connectivity..."

for i in {1..30}; do
    if ssh -o StrictHostKeyChecking=accept-new \
           -o ConnectTimeout=5 \
           -o BatchMode=yes \
           -o IdentitiesOnly=yes \
           -i "$KEY_FILE" \
           "$SSH_USER@$PUBLIC_IP" "exit" 2>/dev/null; then
        break
    fi

    if [[ "$i" -eq 30 ]]; then
        echo "SSH connection failed."
        exit 1
    fi

    sleep 10
done

DOCKER_START_TIME=$(date +%s)
echo "Connected! ($(( DOCKER_START_TIME - START_TIME ))s since launch call). Running docker images..."

ssh -o StrictHostKeyChecking=accept-new \
    -i "$KEY_FILE" \
    "$SSH_USER@$PUBLIC_IP" \
    "docker images"

DOCKER_END_TIME=$(date +%s)
echo "Docker images command completed."
echo "Time from launch to docker command start: $(( DOCKER_START_TIME - START_TIME ))s"
echo "Time from launch to docker command end:   $(( DOCKER_END_TIME - START_TIME ))s"
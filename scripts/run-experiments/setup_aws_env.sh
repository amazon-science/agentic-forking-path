#!/bin/bash

# AWS credentials setup script
# This script reads credentials from ~/.aws/credentials and exports them as environment variables

AWS_CREDENTIALS_FILE="$HOME/.aws/credentials"
AWS_CONFIG_FILE="$HOME/.aws/config"

if [ ! -f "$AWS_CREDENTIALS_FILE" ]; then
    echo "Warning: AWS credentials file not found at $AWS_CREDENTIALS_FILE"
    echo "Please run 'aws configure' or create the credentials file manually"
    exit 1
fi

# Read default profile from credentials file
if [ -f "$AWS_CREDENTIALS_FILE" ]; then
    echo "Reading AWS credentials from $AWS_CREDENTIALS_FILE"
    
    # Extract credentials from [default] section
    AWS_ACCESS_KEY_ID=$(grep -A2 "\[default\]" "$AWS_CREDENTIALS_FILE" | grep "aws_access_key_id" | cut -d'=' -f2 | tr -d ' ')
    AWS_SECRET_ACCESS_KEY=$(grep -A2 "\[default\]" "$AWS_CREDENTIALS_FILE" | grep "aws_secret_access_key" | cut -d'=' -f2 | tr -d ' ')
    AWS_SESSION_TOKEN=$(grep -A3 "\[default\]" "$AWS_CREDENTIALS_FILE" | grep "aws_session_token" | cut -d'=' -f2 | tr -d ' ')
    
    # Export the credentials
    export AWS_ACCESS_KEY_ID
    export AWS_SECRET_ACCESS_KEY
    [ -n "$AWS_SESSION_TOKEN" ] && export AWS_SESSION_TOKEN
    
    echo "Exported AWS_ACCESS_KEY_ID: ${AWS_ACCESS_KEY_ID:0:10}..."
    echo "Exported AWS_SECRET_ACCESS_KEY: ${AWS_SECRET_ACCESS_KEY}"
    [ -n "$AWS_SESSION_TOKEN" ] && echo "Exported AWS_SESSION_TOKEN: ${AWS_SESSION_TOKEN}"
fi

# Read region from config file or set default
if [ -f "$AWS_CONFIG_FILE" ]; then
    AWS_DEFAULT_REGION=$(grep -A1 "\[default\]" "$AWS_CONFIG_FILE" | grep "region" | cut -d'=' -f2 | tr -d ' ')
fi

# Set default region if not found
AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION:-us-west-2}
AWS_REGION=${AWS_REGION:-$AWS_DEFAULT_REGION}

export AWS_DEFAULT_REGION
export AWS_REGION

echo "Exported AWS_DEFAULT_REGION: $AWS_DEFAULT_REGION"
echo "Exported AWS_REGION: $AWS_REGION"

# Set timeout environment variables for Bedrock
# Using DeepSeek-friendly defaults that work well for all models
export BEDROCK_READ_TIMEOUT=10800    # 3 hours - DeepSeek needs longer timeouts
export BEDROCK_CONNECT_TIMEOUT=180   # 3 minutes - increased for better reliability
export BEDROCK_MAX_ATTEMPTS=15       # More retries for DeepSeek and other slow models
export BEDROCK_RETRY_MODE=adaptive   # Use adaptive retry mode for better handling

echo "Set Bedrock timeout variables:"
echo "  BEDROCK_READ_TIMEOUT=$BEDROCK_READ_TIMEOUT"
echo "  BEDROCK_CONNECT_TIMEOUT=$BEDROCK_CONNECT_TIMEOUT"
echo "  BEDROCK_MAX_ATTEMPTS=$BEDROCK_MAX_ATTEMPTS"
echo "  BEDROCK_RETRY_MODE=$BEDROCK_RETRY_MODE"
echo "AWS environment setup complete!"
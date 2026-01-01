#!/bin/bash

# Define variables - customize these for your environment
LOCAL_DIR="."
ARCHIVE_NAME="deployment.tar.gz"
REMOTE_HOST="${DEPLOY_HOST:-your-server-alias}"
REMOTE_DIR="${DEPLOY_DIR:-/home/ubuntu/inference}"

# Create the archive
echo "Creating archive..."
tar -czf $ARCHIVE_NAME -C $LOCAL_DIR inference_worker.py cloudwatch_logger.py .env

# Transfer the archive and execute remote commands
echo "Transferring archive and executing remote commands..."
scp $ARCHIVE_NAME $REMOTE_HOST:$REMOTE_DIR && \
ssh $REMOTE_HOST << EOF
    cd $REMOTE_DIR
    tar -xzf $ARCHIVE_NAME
    rm $ARCHIVE_NAME
    echo "Deployment completed successfully!"
EOF

# Clean up local archive
echo "Cleaning up local archive..."
rm $ARCHIVE_NAME

echo "Script completed!"
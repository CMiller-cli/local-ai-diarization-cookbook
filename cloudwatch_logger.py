import boto3
from botocore.exceptions import ClientError
import logging
import time

def setup_cloudwatch_logging(log_group_name, log_stream_name):
    # Create a CloudWatch Logs client
    # This will automatically use the EC2 instance's IAM role
    logs_client = boto3.client('logs')

    # Create the log group if it doesn't exist
    # try:
    #     logs_client.create_log_group(logGroupName=log_group_name)
    # except ClientError as e:
    #     if e.response['Error']['Code'] != 'ResourceAlreadyExistsException':
    #         logging.error(f"Failed to create log group: {e}")
    #         return None
    #
    # # Create the log stream
    # try:
    #     logs_client.create_log_stream(
    #         logGroupName=log_group_name,
    #         logStreamName=log_stream_name
    #     )
    # except ClientError as e:
    #     if e.response['Error']['Code'] != 'ResourceAlreadyExistsException':
    #         logging.error(f"Failed to create log stream: {e}")
    #         return None

    return logs_client

def log_message(logs_client, log_group, log_stream, message):
    try:
        print("GOING TO TRY MESSAGE")
        logs_client.put_log_events(
            logGroupName=log_group,
            logStreamName=log_stream,
            logEvents=[
                {
                    'timestamp': int(time.time() * 1000),
                    'message': message
                }
            ]
        )
        print("FINISHED MESSAGE")
    except ClientError as e:
        print("ERROR SENDING", {e})
        # logging.error(f"Failed to log message: {e}")
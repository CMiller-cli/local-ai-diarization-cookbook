import boto3
import os
import io
import json
import logging
import torch
import whisperx
import time
import tempfile
import librosa
import urllib.parse
import gc
import subprocess
import psycopg2
import re
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Load the models during Flask server startup
models = {}
model_dir = "/opt/ml/model"
DEVICE = os.getenv('DEVICE', 'cpu')
fullModel = {}
sqs = boto3.client('sqs',
                   region_name=os.getenv('AWS_REGION'),
                   aws_access_key_id=os.getenv('AWS_ACCESS_KEY_ID'),
                   aws_secret_access_key=os.getenv('AWS_SECRET_ACCESS_KEY'))
s3 = boto3.client('s3')
postgresHost = os.getenv('POSTGRES_HOST')
postgresUser = os.getenv('POSTGRES_USER')
postgresUUID = os.getenv('POSTGRES_UUID')
postgresPass = os.getenv('POSTGRES_PASS')
queue_url = os.getenv('QUEUE_URL')
debugging = os.getenv('DEBUGGING', 'False').lower() == 'true'
def extract_second_uuid(input_string):
    # Split the input string by '/'
    parts = input_string.split("/")

    if len(parts) >= 2:
        # Extract the second part
        second_part = parts[1]

        # Check if the second part is a valid UUID
        if is_valid_uuid(second_part):
            return second_part

    return None

import json

def extract_simple_transcript(json_data):
    transcript = []
    current_speaker = None
    current_text = ""

    for segment in json_data['segments']:
        if segment['speaker'] != current_speaker:
            if current_speaker:
                transcript.append(f"{current_speaker}: {current_text.strip()}")
            current_speaker = segment['speaker']
            current_text = segment['text']
        else:
            current_text += " " + segment['text']

    # Add the last segment
    if current_speaker:
        transcript.append(f"{current_speaker}: {current_text.strip()}")

    return "\n".join(transcript)


def is_valid_uuid(uuid_string):
    # Check if the string matches the UUID format
    uuid_pattern = r'^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$'
    return bool(re.match(uuid_pattern, uuid_string))

print("Beginning Start")

def load_models():
    logging.info("Loading whisperx model")
    if not debugging:
        model = whisperx.load_model(whisper_arch=f"{model_dir}/Systran/faster-whisper-large-v3",
                                    device=DEVICE,
                                    language="en",
                                    compute_type="float16",
                                    vad_options={'model_fp': f"{model_dir}/whisperx/vad/pytorch_model.bin"})
        print("whisperx_loaded")
        logging.info("Loading alignment model")

        print("lading_alignment")
        align_model, metadata = whisperx.load_align_model(language_code="en",
                                                          device=DEVICE,
                                                          model_name="WAV2VEC2_ASR_BASE_960H",
                                                          model_dir=f"{model_dir}/wav2vec2")

        logging.info(f"align_mode {align_model}")
        logging.info(f"metadata {metadata}")
        logging.info("Loading diarization model")

        print("Loading Diariziation")

        diarization_model = whisperx.DiarizationPipeline(model_name=f"{model_dir}/pyannote/speaker-diarization-3.1/config.yaml",
                                                         device=DEVICE)

        logging.info(f"diarization_model {diarization_model}")

        global fullModel
        fullModel = {
            'model': model,
            'align_model': align_model,
            'metadata': metadata,
            'diarization_model': diarization_model
        }

    pass


def process_file(s3_bucket, s3_key):
    # Get the S3 event data from the request
    # Establish a connection to the PostgreSQL database
    conn = psycopg2.connect(
        host=postgresHost,
        port="5432",
        database="psychreporter",
        user=postgresUser,
        password=postgresPass
    )
    # Create a cursor object to execute SQL queries
    cur = conn.cursor()

    # SQL command to update the job_status column in the psych_sessions table
    update_job_status_sql = """
        SET app.current_user_id = %s;
        UPDATE psych_sessions
        SET job_status = %s
        WHERE id = %s;
    """
    session_uuid = extract_second_uuid(s3_key)

    if session_uuid:
        print("Second UUID:", session_uuid)
    else:
        print("Second UUID not found or invalid")

    # Function to update the job_status for a given session ID
    def update_job_status(session_id, new_status):
        try:
            # Execute the SQL command with the provided parameters
            cur.execute(update_job_status_sql, (postgresUUID, new_status, session_id))

            # Commit the changes to the database
            conn.commit()

            print(f"Job status updated successfully for session ID: {session_id}")
        except psycopg2.Error as e:
            # Roll back the transaction if an error occurs
            conn.rollback()
            print(f"Error updating job status for session ID: {session_id}")
            print(f"Error message: {e}")

    update_job_status(session_id=session_uuid, new_status="received")

    try:
        output_bucket = os.getenv('OUTPUT_BUCKET', 'your-output-bucket')
        start_time = time.time()
        whisperx_model = fullModel['model']
        align_model = fullModel['align_model']
        metadata = fullModel['metadata']
        diarization_model = fullModel['diarization_model']


        # Extract the relevant information from the S3 event
        bucket_name = s3_bucket # event_data['Records'][0]['s3']['bucket']['name']
        file_key = s3_key # event_data['Records'][0]['s3']['object']['key']

        # Download the file from S3


        # Load the media file (the request_body as bytes) into a temporary file, then use WhisperX to load the audio from it
        logging.info("Loading audio")
        print("Loading Audio")
        local_file_path = '/data/' + os.path.basename(file_key)
        s3.download_file(bucket_name, file_key, local_file_path)
        audio_length = get_audio_duration(local_file_path)

        if audio_length > 60 * 60 * 2:
            s3.put_object(Body={"error": "length_too_long", "length": f"{audio_length}"}, Bucket=output_bucket, Key=file_key)
            update_job_status(session_id=session_uuid, new_status="too_long")
            return

        update_job_status(session_id=session_uuid, new_status="beginning_processing")

        audio = whisperx.load_audio(local_file_path)

        # Run transcription
        logging.info("Transcribing audio")
        print("Transcribing Audio")
        result = whisperx_model.transcribe(audio, batch_size=16)

        update_job_status(session_id=session_uuid, new_status="transcribed_round_1_of_3")

        # Align the outputs for better timings
        logging.info("Aligning outputs")
        print("Aligning Outputs")
        result = whisperx.align(result["segments"], align_model, metadata, audio, DEVICE, return_char_alignments=False)

        update_job_status(session_id=session_uuid, new_status="transcribed_round_2_of_3")

        # Run diarization
        logging.info("Running diarization")
        print("Running Diarization")
        diarize_segments = diarization_model(audio)
        result = whisperx.assign_word_speakers(diarize_segments, result)

        update_job_status(session_id=session_uuid, new_status="transcribed_round_3_of_3")

        # Calculate the time it took to perform the transcription and diarization
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"Transcription and Diarization took {int(elapsed_time)} seconds")
        logging.info(f"Transcription and Diarization took {int(elapsed_time)} seconds")

        # Return the results to be stored in S3
        json_data = json.dumps(result)
        print(f"Will put: {file_key}")
        s3.put_object(Body=json_data, Bucket=output_bucket, Key=f"{file_key}-output.json")

        update_job_status(session_id=session_uuid, new_status="job_finished")

        # Process the file using the loaded models
        # For example:
        # result = models['model1'].predict(local_file_path)

        # Upload the processed file back to S3 (if needed)
        # For example:
        # s3.upload_file(local_file_path, bucket_name, 'processed/' + file_key)

        # Clean up the local file
        os.remove(local_file_path)
        gc.collect()

        cur.close()
        conn.close()

        return 'File processed successfully'

    except Exception as e:
        update_job_status(session_id=session_uuid, new_status="error_contact_support")
        gc.collect()
        cur.close()
        conn.close()


def get_audio_duration(file_path):
    duration = librosa.get_duration(filename=file_path)
    return duration

def poll_queue():
    while True:
        logging.info(f"polling sqs")
        print("Polling SQS")
        response = sqs.receive_message(QueueUrl=queue_url, MaxNumberOfMessages=1, WaitTimeSeconds=20)
        print("Polling Ended", response)
        if 'Messages' in response:
            try:
                logging.info(f"received message")
                for message in response['Messages']:
                    print(f"Received Message: {message}")
                    # Parse the S3 event message
                    event = json.loads(message['Body'])
                    # Extract the S3 object information from the event
                    try:
                        s3_bucket = event['Records'][0]['s3']['bucket']['name']
                        s3_key = event['Records'][0]['s3']['object']['key']
                        s3_key = urllib.parse.unquote_plus(s3_key)
                        print(f"Will process: {s3_bucket}, {s3_key}")
                        process_file(s3_bucket, s3_key)
                        logging.info(f"successful process")
                        sqs.delete_message(QueueUrl=queue_url, ReceiptHandle=message['ReceiptHandle'])

                    except KeyError as e:
                        logging.error(f"Unexpected message structure. Missing key: {str(e)}")

                    sqs.delete_message(QueueUrl=queue_url, ReceiptHandle=message['ReceiptHandle'])

            except Exception as e:
                logging.error(f"Error processing message: {str(e)}")
                sqs.delete_message(QueueUrl=queue_url, ReceiptHandle=message['ReceiptHandle'])
        else:
            logging.info(f"no messages")
            time.sleep(3)  # Wait for a short interval before polling again


def update_status(bucket_name, sessionID, file_key, status_message):
    status = {
        "sessionID": sessionID,
        "status": status_message,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    }



    logging.info(f"Updated status: {status_message}")



if __name__ == '__main__':
    # Load the models
    # ...
    print("Running Load")
    logging.info(f"running load!")
    load_models()
    print("Models Loaded")
    logging.info(f"models loaded!")
    # Start long-polling the SQS queue
    poll_queue()
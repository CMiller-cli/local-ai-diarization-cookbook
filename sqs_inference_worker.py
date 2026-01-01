import boto3
import os
import io
import json
import logging
import torch
import whisperx
import time
import tempfile
import urllib.parse
from dotenv import load_dotenv


load_dotenv()



print("Beginning Start")

# Load the models during Flask server startup
models = {}
model_dir = os.getenv('MODEL_DIR')
DEVICE = os.getenv('DEVICE', 'cpu')
print("Device ", DEVICE)
fullModel = {}
sqs = boto3.client('sqs', region_name=os.getenv('AWS_REGION'))
s3 = boto3.client('s3')
queue_url = os.getenv('QUEUE_URL')
def load_models():
    # Load your models here
    # For example:
    # models['model1'] = load_model('path/to/model1')
    # models['model2'] = load_model('path/to/model2')
    model = whisperx.load_model(whisper_arch=f"{model_dir}/guillaumekln/faster-whisper-large-v2",
                                device=DEVICE,
                                language="en",
                                compute_type="float16",
                                vad_options={'model_fp': f"{model_dir}/whisperx/vad/pytorch_model.bin"})

    logging.info(f"model {model}")

    logging.info("Loading alignment model")
    align_model, metadata = whisperx.load_align_model(language_code="en",
                                                      device=DEVICE,
                                                      model_name="WAV2VEC2_ASR_BASE_960H",
                                                      model_dir=f"{model_dir}/wav2vec2")
    logging.info(f"align_mode {align_model}")
    logging.info(f"metadata {metadata}")

    logging.info("Loading diarization model")
    diarization_model = whisperx.DiarizationPipeline(model_name=f"{model_dir}/pyannote/speaker-diarization/config.yaml",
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
    global fullModel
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
    audio = whisperx.load_audio(local_file_path)

    # Run transcription
    logging.info("Transcribing audio")
    print("Transcribing Audio")
    result = whisperx_model.transcribe(audio, batch_size=16)

    # Align the outputs for better timings
    logging.info("Aligning outputs")
    print("Aligning Outputs")
    result = whisperx.align(result["segments"], align_model, metadata, audio, DEVICE, return_char_alignments=False)

    # Run diarization
    logging.info("Running diarization")
    print("Running Diarization")
    diarize_segments = diarization_model(audio)
    result = whisperx.assign_word_speakers(diarize_segments, result)

    # Calculate the time it took to perform the transcription and diarization
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Transcription and Diarization took {int(elapsed_time)} seconds")
    logging.info(f"Transcription and Diarization took {int(elapsed_time)} seconds")

    # Return the results to be stored in S3
    json_data = json.dumps(result)
    print(f"Will put: {file_key}")
    output_bucket = os.getenv('OUTPUT_BUCKET', 'your-output-bucket')
    s3.put_object(Body=json_data, Bucket=output_bucket, Key=file_key)

    # Process the file using the loaded models
    # For example:
    # result = models['model1'].predict(local_file_path)

    # Upload the processed file back to S3 (if needed)
    # For example:
    # s3.upload_file(local_file_path, bucket_name, 'processed/' + file_key)

    # Clean up the local file
    os.remove(local_file_path)

    return 'File processed successfully'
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
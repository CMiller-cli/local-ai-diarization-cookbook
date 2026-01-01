import requests
import boto3
import os
import io
import json
import logging
import torch
import sys
import whisperx
import time
import tempfile
import librosa
import urllib.parse
import gc
import subprocess
from dotenv import load_dotenv
import subprocess
from cloudwatch_logger import setup_cloudwatch_logging, log_message
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.ssl_ import create_urllib3_context


class TLSv12HttpAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        context = create_urllib3_context(ssl_version=2)  # TLS 1.2
        kwargs['ssl_context'] = context
        return super().init_poolmanager(*args, **kwargs)


try:
    load_dotenv()
except Exception as e:
    print("NO ENV", {e})

models = {}
model_dir = "/opt/ml/model"
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

fullModel = {}
s3 = boto3.client('s3')

api_server = os.getenv("INTERNAL_API_SERVER")
api_key = os.getenv("INTERNAL_API_KEY")
log_group = os.getenv("CW_LOG_GROUP")
log_stream = os.getenv("CW_LOG_STREAM")

# Set up CloudWatch logging
# Configure endpoint_url if using VPC endpoint
logs_client = boto3.client('logs', region_name=os.getenv('AWS_REGION', 'us-east-1'))
testing = False

# def update_status(session_id, status_message):
#     global testing
#     if testing:
#         return
#     log_message(logs_client, log_group, log_stream, f"Sending_Job_Status: {session_id}, {status_message}")
#     api_endpoint = f"{api_server}/update_job_status"

#     payload = {
#         "sessionId": session_id,
#         "setTo": status_message
#     }

#     try:
#         response = requests.post(api_endpoint, json=payload)
#         response.raise_for_status()
#         # logging.info(f"Updated status: {status_message} for session {session_id}")
#         log_message(logs_client, log_group, log_stream, f"Succeeded_Job_Status")
#     except requests.exceptions.RequestException as e:
#         log_message(logs_client, log_group, log_stream, f"Failed_Job_Status")
#         # logging.error(f"Failed to update status: {e}")

def update_status(session_id, status_message):
    global testing
    if testing:
        return
    log_message(logs_client, log_group, log_stream, f"Sending_Job_Status: {session_id}, {status_message}")
    api_endpoint = f"{api_server}/i/update_job_status"

    payload = {
        "sessionId": session_id,
        "setTo": status_message
    }

    try:
        # Create a session with TLS 1.2 adapter
        session = requests.Session()
        session.mount('https://', TLSv12HttpAdapter())

        # Use the session to make the request
        ssl_cert_path = os.getenv('SSL_CERT_PATH', True)  # True uses default CA bundle
        response = session.post(api_endpoint, headers={'Authorization': f'{api_key}'}, json=payload, verify=ssl_cert_path)
        response.raise_for_status()
        log_message(logs_client, log_group, log_stream, f"Succeeded_Job_Status")
    except requests.exceptions.RequestException as e:
        log_message(logs_client, log_group, log_stream, f"Failed_Job_Status")
        # You might want to log the specific error message here
        # log_message(logs_client, log_group, log_stream, f"Error details: {str(e)}")


def send_results(session_id, whisperX):

    global testing
    if testing:
        return

    log_message(logs_client, log_group, log_stream, f"Sending_Results: {session_id}")

    api_endpoint = f"{api_server}/i/diarized"

    payload = {
        "sessionId": session_id,
        "whisperX": whisperX
    }

    try:

        session = requests.Session()
        session.mount('https://', TLSv12HttpAdapter())

        ssl_cert_path = os.getenv('SSL_CERT_PATH', True)  # True uses default CA bundle
        response = session.post(api_endpoint, json=payload, headers={'Authorization': f'{api_key}'}, verify=ssl_cert_path)
        
        response.raise_for_status()
        log_message(logs_client, log_group, log_stream, f"Successful_Send: {session_id}")
    except requests.exceptions.RequestException as e:
        log_message(logs_client, log_group, log_stream, f"Failed_Results: {session_id}, {e}")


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

def load_models():

    log_message(logs_client, log_group, log_stream, f"Loading_Models")

    model = whisperx.load_model(whisper_arch=f"{model_dir}/Systran/faster-whisper-large-v3",

                                device=DEVICE,

                                language="en",

                                compute_type="float16",

                                vad_options={'model_fp': f"{model_dir}/whisperx/vad/pytorch_model.bin"})

    log_message(logs_client, log_group, log_stream, f"Loaded_WhipserX")

    align_model, metadata = whisperx.load_align_model(language_code="en",

                                                      device=DEVICE,

                                                      model_name="WAV2VEC2_ASR_BASE_960H",

                                                      model_dir=f"{model_dir}/wav2vec2")

    log_message(logs_client, log_group, log_stream, f"Loaded_Alignment")


    diarization_model = whisperx.DiarizationPipeline(model_name=f"{model_dir}/pyannote/speaker-diarization-3.1/config.yaml",

                                                     device=DEVICE)

    log_message(logs_client, log_group, log_stream, f"Loaded_Diariziation")


    global fullModel

    fullModel = {

        'model': model,

        'align_model': align_model,

        'metadata': metadata,

        'diarization_model': diarization_model

    }

    pass

def test_process_file(file_path):
    global fullModel
    start_time = time.time()
    whisperx_model = fullModel['model']
    align_model = fullModel['align_model']
    metadata = fullModel['metadata']
    diarization_model = fullModel['diarization_model']

    # Check if file exists
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} does not exist.")
        return

    # Get audio duration
    audio_length = get_audio_duration(file_path)
    print(f"Audio length: {audio_length} seconds")


    if audio_length > 60 * 60 * 2:
        print("Error: Audio length exceeds 2 hours limit.")
        return

    # Load audio
    print("Loading Audio")
    audio = whisperx.load_audio(file_path)

    # Transcribe audio
    print("Transcribing Audio")
    result = whisperx_model.transcribe(audio, batch_size=16)

    # Align outputs
    print("Aligning Outputs")
    result = whisperx.align(result["segments"], align_model, metadata, audio, 'cuda', return_char_alignments=False)

    # Run diarization
    print("Running Diarization")
    diarize_segments = diarization_model(audio)
    result = whisperx.assign_word_speakers(diarize_segments, result)

    # Calculate elapsed time
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Transcription and Diarization took {int(elapsed_time)} seconds")

    return 'File processed successfully'

def process_file(s3_bucket, s3_key, session_id):

    try:

        log_message(logs_client, log_group, log_stream, f"Begin_Session: {session_id}, {s3_key}")

        global fullModel

        start_time = time.time()

        whisperx_model = fullModel['model']

        align_model = fullModel['align_model']

        metadata = fullModel['metadata']

        diarization_model = fullModel['diarization_model']

        bucket_name = s3_bucket

        file_key = s3_key

        # Update the status at each step

        update_status(session_id, "beganBatchProcess")

        local_file_path = '/data/' + os.path.basename(file_key)

        s3.download_file(bucket_name, file_key, local_file_path)

        log_message(logs_client, log_group, log_stream, f"Downloaded_Audio: {session_id}")

        audio_length = get_audio_duration(local_file_path)

        if audio_length > 60 * 60 * 3:

            update_status(session_id, "fileLengthTooLong")

            log_message(logs_client, log_group, log_stream, f"Length_Too_Long: {session_id}")

            os.remove(local_file_path)

            return

        update_status(session_id, "transcribing")

        audio = whisperx.load_audio(local_file_path)

        log_message(logs_client, log_group, log_stream, f"Began_Transcription: {session_id}")

        result = whisperx_model.transcribe(audio, batch_size=16)

        log_message(logs_client, log_group, log_stream, f"Succeed_Transcription: {session_id}")

        update_status(session_id, "aligning")

        log_message(logs_client, log_group, log_stream, f"Began_Alignment: {session_id}")

        result = whisperx.align(result["segments"], align_model, metadata, audio, DEVICE, return_char_alignments=False)

        log_message(logs_client, log_group, log_stream, f"Succeed_Alignment: {session_id}")

        log_message(logs_client, log_group, log_stream, f"Began_Diarize: {session_id}")

        update_status(session_id, "diarizing")

        diarize_segments = diarization_model(audio)

        result = whisperx.assign_word_speakers(diarize_segments, result)

        log_message(logs_client, log_group, log_stream, f"Succeed_Diarize: {session_id}")

        end_time = time.time()

        elapsed_time = end_time - start_time

        log_message(logs_client, log_group, log_stream, f"Total_Duration: {session_id}, {int(elapsed_time)}")

        update_status(session_id, "transcriptComplete")

        send_results(session_id, result)

        try:
            s3.delete_object(Bucket=s3_bucket, Key=s3_key)
            log_message(logs_client, log_group, log_stream, f"Deleted_Asset: {session_id}")
        except Exception as e:
            log_message(logs_client, log_group, log_stream, f"ERROR_Deleted_Asset: {session_id}, {str(e)}")
     # Shred the local file
        try:
            subprocess.run(["shred", "-u", local_file_path], check=True)
            log_message(logs_client, log_group, log_stream, f"Shredded_Asset: {session_id}")
        except subprocess.CalledProcessError as e:
            log_message(logs_client, log_group, log_stream, f"ERROR_Shredded_Asset: {session_id}, {str(e)}")
        except Exception as e:
            log_message(logs_client, log_group, log_stream, f"ERROR_Shredded_Asset: {session_id}, {str(e)}")

        gc.collect()

        torch.cuda.empty_cache()

        clear_model_data(whisperx_model)
        clear_model_data(align_model)
        clear_model_data(diarization_model)

        # Clear audio data
        del audio
        del result
        del json_data
        gc.collect()

        log_message(logs_client, log_group, log_stream, f"Completed_Inference: {session_id}")

        return 'File processed successfully'

    except Exception as e:
        log_message(logs_client, log_group, log_stream, f"Session_Failed: {e}, {session_id}, {s3_key}")

def clear_model_data(model):
    
    for param in model.parameters():
        try:
            param.data.zero_()
        except Exception as e:
            print(e)
    for buffer in model.buffers():
        try:
            buffer.zero_()
        except Exception as e:
            print(e)
    try:
        torch.cuda.empty_cache()
    except Exception as e:
            print(e)

def get_audio_duration(file_path):

    duration = librosa.get_duration(filename=file_path)

    return duration

def test_suite():
    this_start_time = time.time()

    test_process_file("example.mp3")

    first_end_time = time.time()

    test_process_file("example.mp3")

    first_elapsed = first_end_time - this_start_time

    print(f"First Full Process {int(first_elapsed)} seconds")

    second_ent_time = time.time()

    second_elapsed = second_ent_time - first_end_time

    print(f"First Full Process {int(second_elapsed)} seconds")

def main(event):
    global  testing
    print("Loading models?")
    load_models()
    print("Loaded Models?")

    s3_bucket = event['s3_bucket']
    s3_key = event['s3_key']
    session_id = event['session_id']
    testing = event["testing"]

    process_file(s3_bucket, s3_key, session_id)

if __name__ == '__main__':
    if len(sys.argv) > 1:
        event = json.loads(sys.argv[1])
        print(event)
        main(event)
    else:
        print("No input provided. Running test suite.")
        load_models()
        test_suite()



# WhisperX Diarization Pipeline

A production-ready starter kit for audio transcription and speaker diarization using [WhisperX](https://github.com/m-bain/whisperX). This pipeline combines OpenAI's Whisper for transcription with pyannote.audio for speaker diarization, optimized for deployment on AWS infrastructure.

## Features

- **WhisperX Transcription** - Fast, accurate speech-to-text using faster-whisper with word-level timestamps
- **Speaker Diarization** - Identify and label different speakers using pyannote.audio 3.1
- **Word-Level Speaker Assignment** - Map each transcribed word to its speaker
- **AWS Integration** - S3 for audio storage, SQS for job queuing, CloudWatch for logging
- **GPU Acceleration** - CUDA support for fast inference on NVIDIA GPUs
- **Offline Model Loading** - Pre-download models for air-gapped or faster deployments
- **Production Workers** - Ready-to-use SQS polling workers with job status tracking

## Project Structure

```
├── inference_worker.py      # Main inference worker with API callbacks
├── sqs_inference_worker.py  # SQS-based job processor (v1)
├── sqs_inference_worker_v2.py # SQS worker with PostgreSQL status tracking
├── cloudwatch_logger.py     # CloudWatch logging utilities
├── download_models.py       # Download and cache all required models
├── diarization_example.py   # Simple pyannote diarization example
├── pyannote_example.py      # Pyannote with audio excerpts example
├── hume_example.py          # Hume AI prosody analysis example
├── audio_utils.py           # Audio slicing utilities
├── mount_nvme.sh            # NVMe storage mount script
├── server_setup.sh          # Ubuntu server setup with CUDA
├── deploy.sh                # Deployment script
└── aws_policy.json          # Example IAM policy template
```

## Requirements

- Python 3.10+
- CUDA-capable GPU (recommended)
- FFmpeg
- HuggingFace account with access to pyannote models

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd inference_pipeline
   ```

2. **Create virtual environment**
   ```bash
   python3.10 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install whisperx torch torchaudio boto3 python-dotenv librosa pydub requests
   pip install pyannote.audio
   ```

4. **Accept pyannote license agreements**

   Visit and accept the terms for:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0

5. **Download models**
   ```bash
   export HF_TOKEN="your_huggingface_token"
   python download_models.py
   ```

## Configuration

Create a `.env` file with your configuration:

```env
# AWS Configuration
AWS_REGION=us-east-1
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key

# S3 Buckets
OUTPUT_BUCKET=your-output-bucket

# SQS Queue
QUEUE_URL=https://sqs.us-east-1.amazonaws.com/YOUR_ACCOUNT/your-queue

# HuggingFace
HF_TOKEN=your_huggingface_token

# API Configuration (for inference_worker.py)
INTERNAL_API_SERVER=https://your-api-server.com
INTERNAL_API_KEY=your_api_key

# CloudWatch Logging
CW_LOG_GROUP=/inference/worker
CW_LOG_STREAM=worker-1

# Optional
DEVICE=cuda
MODEL_DIR=/opt/ml/model
SSL_CERT_PATH=/path/to/cert.crt
```

## Usage

### Basic Diarization Example

```python
import os
from pyannote.audio import Pipeline

pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    use_auth_token=os.getenv("HF_TOKEN")
)

diarization = pipeline("audio.wav")

for turn, _, speaker in diarization.itertracks(yield_label=True):
    print(f"{turn.start:.1f}s - {turn.end:.1f}s: {speaker}")
```

### Full WhisperX Pipeline

```python
import whisperx

# Load models
model = whisperx.load_model("large-v3", device="cuda", language="en")
align_model, metadata = whisperx.load_align_model(language_code="en", device="cuda")
diarize_model = whisperx.DiarizationPipeline(use_auth_token=os.getenv("HF_TOKEN"))

# Process audio
audio = whisperx.load_audio("audio.wav")
result = model.transcribe(audio, batch_size=16)
result = whisperx.align(result["segments"], align_model, metadata, audio, "cuda")
diarize_segments = diarize_model(audio)
result = whisperx.assign_word_speakers(diarize_segments, result)
```

### Running the SQS Worker

```bash
# Start the worker (polls SQS for jobs)
python sqs_inference_worker.py
```

### Running the Inference Worker

```bash
# Process a single job
python inference_worker.py '{"s3_bucket": "input-bucket", "s3_key": "audio.wav", "session_id": "abc123", "testing": false}'
```

## Deployment

### Server Setup (Ubuntu)

```bash
# Run the setup script for CUDA and dependencies
chmod +x server_setup.sh
./server_setup.sh
```

### Mount NVMe Storage

```bash
chmod +x mount_nvme.sh
sudo ./mount_nvme.sh
```

### Deploy Updates

```bash
export DEPLOY_HOST=your-server-alias
export DEPLOY_DIR=/home/ubuntu/inference
./deploy.sh
```

## AWS IAM Policy

See `aws_policy.json` for the required IAM permissions. Update the placeholder values:
- `YOUR-INPUT-BUCKET-NAME`
- `YOUR-OUTPUT-BUCKET-NAME`
- `YOUR-ACCOUNT-ID`
- `YOUR-QUEUE-NAME`

## Output Format

The pipeline outputs JSON with the following structure:

```json
{
  "segments": [
    {
      "start": 0.0,
      "end": 2.5,
      "text": "Hello, how are you?",
      "speaker": "SPEAKER_00",
      "words": [
        {"word": "Hello", "start": 0.0, "end": 0.3, "speaker": "SPEAKER_00"},
        {"word": "how", "start": 0.5, "end": 0.7, "speaker": "SPEAKER_00"},
        ...
      ]
    }
  ]
}
```

## Integrations

### Hume AI (Optional)

For emotion and prosody analysis, see `hume_example.py`:

```bash
export HUME_API_KEY="your_hume_api_key"
python hume_example.py
```

## Performance Tips

- Use `batch_size=16` or higher for transcription on GPUs with sufficient VRAM
- Pre-download models to avoid startup latency
- Mount fast NVMe storage for audio file processing
- Use `float16` compute type for faster inference

## Limitations

- Maximum audio length: 2-3 hours (configurable)
- Requires GPU for reasonable performance
- English language optimized (other languages supported but may vary)

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- [WhisperX](https://github.com/m-bain/whisperX) - Max Bain
- [pyannote.audio](https://github.com/pyannote/pyannote-audio) - Herve Bredin
- [faster-whisper](https://github.com/guillaumekln/faster-whisper) - Guillaume Klein
- [OpenAI Whisper](https://github.com/openai/whisper) - OpenAI

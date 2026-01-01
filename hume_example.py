import os
import requests
import json

url = "https://api.hume.ai/v0/batch/jobs"

# Get API key from environment variable
HUME_API_KEY = os.getenv("HUME_API_KEY")

# Prepare the JSON configuration
config = {
    "models": {
        "prosody": {
            "granularity": "utterance",
            "identify_speakers": True
        },
    },
    "transcription": {
        "identify_speakers": True,
        "language": "en"
    },
    "notify": True
}

# Prepare the files - update path to your audio file
AUDIO_FILE_PATH = os.getenv("AUDIO_FILE_PATH", "audio.m4a")
files = [
    ('json', (None, json.dumps(config), 'application/json')),
    ('file', ('audio.mp4', open(AUDIO_FILE_PATH, 'rb'), 'audio/mp4'))
]


# Add your API key to the headers
headers = {
    "X-Hume-Api-Key": HUME_API_KEY
}

# Send the request
response = requests.post(url, headers=headers, files=files)

print(response.status_code)
print(response.reason)
print(response.json())
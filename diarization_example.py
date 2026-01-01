import os
from pyannote.audio import Pipeline

# Get HuggingFace token from environment variable
HF_TOKEN = os.getenv("HF_TOKEN")

pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization@2.1",
                                    use_auth_token=HF_TOKEN)


DEMO_FILE = {'uri': 'example', 'audio': 'output.wav'}
dz = pipeline(DEMO_FILE)

with open("diarization.txt", "w") as text_file:
    text_file.write(str(dz))
import os
from pyannote.audio import Pipeline

# Get HuggingFace token from environment variable
HF_TOKEN = os.getenv("HF_TOKEN")

pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1",
                                    use_auth_token=HF_TOKEN)

# inference on the whole file
pipeline("audio_tests/output.wav")

# inference on an excerpt
from pyannote.core import Segment

excerpt = Segment(start=2.0, end=5.0)

from pyannote.audio import Audio

waveform, sample_rate = Audio().crop("audio_tests/output.wav", excerpt)
pipeline({"waveform": waveform, "sample_rate": sample_rate})
from pydub import AudioSegment

t1 = 0 * 1000 # works in milliseconds
t2 = 10 * 60 * 1000

newAudio = AudioSegment.from_file("hg.m4a")

# Slice the audio segment
a = newAudio[t1:t2]

# Export the sliced segment to a new file
a.export("hg_output.wav", format="wav")
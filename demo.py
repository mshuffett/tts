from kokoro import KPipeline
import soundfile as sf

pipeline = KPipeline(lang_code='a')  # American English

text = """
Hello! This is Kokoro, an open-weight text-to-speech model.
It runs locally on your Mac with no cloud API needed.
"""

generator = pipeline(text, voice='af_heart', speed=1.0)

for i, (graphemes, phonemes, audio) in enumerate(generator):
    sf.write(f'output_{i}.wav', audio, 24000)
    print(f"Wrote output_{i}.wav — {len(audio)/24000:.1f}s of audio")

print("Done! Play with: afplay output_0.wav")

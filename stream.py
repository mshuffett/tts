import sys
import numpy as np
import sounddevice as sd
import soundfile as sf
from kokoro import KPipeline

SAMPLE_RATE = 24000
SILENCE_THRESHOLD = 0.005
# Keep a small natural pause between sentences (in samples)
PAUSE_SAMPLES = int(0.15 * SAMPLE_RATE)  # 150ms

pipeline = KPipeline(lang_code='a')

text = sys.argv[1] if len(sys.argv) > 1 else """
Hello! This is a streaming demo of Kokoro text to speech.
Each sentence is synthesized and fed into a continuous audio stream.
There are no gaps between sentences because we trim the silence padding.
This makes it sound much more natural and smooth.
"""


def trim_silence(samples):
    """Trim leading/trailing silence, keeping a small natural pause."""
    abs_s = np.abs(samples)
    nonsilent = np.where(abs_s > SILENCE_THRESHOLD)[0]
    if len(nonsilent) == 0:
        return samples
    start = max(0, nonsilent[0] - PAUSE_SAMPLES)
    end = min(len(samples), nonsilent[-1] + PAUSE_SAMPLES)
    return samples[start:end]


print("Streaming TTS...\n")

all_audio = []
with sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32') as stream:
    for graphemes, phonemes, audio in pipeline(text, voice='af_heart'):
        samples = audio.numpy() if hasattr(audio, 'numpy') else np.array(audio)
        trimmed = trim_silence(samples)
        dur = len(trimmed) / SAMPLE_RATE
        print(f"  [{dur:.1f}s] {graphemes.strip()}")
        stream.write(trimmed.astype(np.float32).reshape(-1, 1))
        all_audio.append(trimmed)

combined = np.concatenate(all_audio)
sf.write('output.wav', combined, SAMPLE_RATE)
print(f"\nSaved output.wav ({len(combined)/SAMPLE_RATE:.1f}s total)")

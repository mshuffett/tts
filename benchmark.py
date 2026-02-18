import time
from kokoro import KPipeline

pipeline = KPipeline(lang_code='a')

sentences = [
    "Hello, how are you doing today?",
    "The quick brown fox jumps over the lazy dog.",
    "Kokoro is an open-weight text-to-speech model with eighty two million parameters.",
    "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness.",
]

# Warmup
for _ in pipeline("warmup", voice='af_heart'):
    pass

print(f"{'Chars':>5} {'Words':>5} {'Audio':>6} {'Time':>8} {'RTF':>6}  Sentence")
print("-" * 90)

for sentence in sentences:
    start = time.perf_counter()
    for graphemes, phonemes, audio in pipeline(sentence, voice='af_heart'):
        elapsed = time.perf_counter() - start
        audio_dur = len(audio) / 24000
        rtf = elapsed / audio_dur  # <1 means faster than real-time
        print(f"{len(sentence):>5} {len(sentence.split()):>5} {audio_dur:>5.2f}s {elapsed:>7.3f}s {rtf:>5.2f}x  {sentence[:60]}")

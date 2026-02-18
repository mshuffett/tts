"""TTS server daemon — loads model once, listens on Unix socket for text.

Architecture: 3 threads
  socket_listener -> text_queue -> synth_worker -> audio_queue -> playback_worker -> speakers

Synthesis runs ahead of playback so there's no gap between messages.
"""
import os
import socket
import threading
import queue
import numpy as np
import sounddevice as sd
from kokoro import KPipeline

SOCK_PATH = "/tmp/tts.sock"
SAMPLE_RATE = 24000
SILENCE_THRESHOLD = 0.005
PAUSE_SAMPLES = int(0.15 * SAMPLE_RATE)

text_queue = queue.Queue()
audio_queue = queue.Queue()
shutdown_event = threading.Event()
SENTINEL = object()  # Signals end of stream


def trim_silence(samples):
    abs_s = np.abs(samples)
    nonsilent = np.where(abs_s > SILENCE_THRESHOLD)[0]
    if len(nonsilent) == 0:
        return samples
    start = max(0, nonsilent[0] - PAUSE_SAMPLES)
    end = min(len(samples), nonsilent[-1] + PAUSE_SAMPLES)
    return samples[start:end]


def synth_worker(pipeline):
    """Pulls text from queue, synthesizes audio, pushes to audio queue."""
    while not shutdown_event.is_set():
        try:
            text = text_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        if text == "__SHUTDOWN__":
            shutdown_event.set()
            audio_queue.put(SENTINEL)
            break

        for graphemes, phonemes, audio in pipeline(text, voice='af_heart'):
            samples = audio.numpy() if hasattr(audio, 'numpy') else np.array(audio)
            trimmed = trim_silence(samples)
            audio_queue.put(trimmed.astype(np.float32))


def playback_worker():
    """Pulls audio chunks from queue and plays them on a continuous stream."""
    with sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32') as stream:
        while not shutdown_event.is_set():
            try:
                chunk = audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if chunk is SENTINEL:
                break

            stream.write(chunk.reshape(-1, 1))


def socket_listener():
    """Accepts connections and queues incoming text."""
    if os.path.exists(SOCK_PATH):
        os.unlink(SOCK_PATH)

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(SOCK_PATH)
    sock.listen(5)
    sock.settimeout(1.0)

    while not shutdown_event.is_set():
        try:
            conn, _ = sock.accept()
        except socket.timeout:
            continue
        data = b""
        while True:
            chunk = conn.recv(4096)
            if not chunk:
                break
            data += chunk
        conn.close()
        text = data.decode("utf-8").strip()
        if text:
            text_queue.put(text)

    sock.close()
    try:
        os.unlink(SOCK_PATH)
    except FileNotFoundError:
        pass


def main():
    pipeline = KPipeline(lang_code='a')

    synth_thread = threading.Thread(target=synth_worker, args=(pipeline,), daemon=True)
    synth_thread.start()

    playback_thread = threading.Thread(target=playback_worker, daemon=True)
    playback_thread.start()

    socket_listener()

    synth_thread.join(timeout=5)
    playback_thread.join(timeout=5)


if __name__ == "__main__":
    main()

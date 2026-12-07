"""Open TTS audio as PCM blocks for PyAudio."""

from contextlib import contextmanager
from itertools import chain
from pathlib import Path
import wave

import av


@contextmanager
def open_playback_audio(file_path):
    """Yield sample width, channels, sample rate, and an iterator over PCM blocks."""
    path = Path(file_path)
    if path.suffix.lower() == ".mp3":
        # PyAV uses FFmpeg libraries directly, without shelling out to ffprobe or ffmpeg.
        with av.open(str(path), format="mp3") as audio:
            stream = audio.streams.audio[0]
            codec = stream.codec_context
            resampler = av.AudioResampler(format="s16", layout=codec.layout, rate=codec.sample_rate)
            blocks = (
                block.to_ndarray().tobytes()
                for frame in chain(audio.decode(stream), (None,))
                for block in resampler.resample(frame)
            )
            yield 2, codec.channels, codec.sample_rate, blocks
    else:
        with wave.open(str(path), "rb") as audio:
            blocks = iter(lambda: audio.readframes(1024), b"")
            yield audio.getsampwidth(), audio.getnchannels(), audio.getframerate(), blocks

from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

from app import app as voice


@pytest.mark.parametrize("extension", ["mp3", "wav"])
def test_playback_without_ffmpeg(tmp_path, monkeypatch, extension):
    if extension == "mp3" and "MP3" not in sf.available_formats():
        pytest.skip("This libsndfile build cannot generate the MP3 fixture")

    sample_rate = 24000
    time = np.arange(sample_rate // 4) / sample_rate
    path = tmp_path / f"speech.{extension}"
    sf.write(path, 0.2 * np.sin(2 * np.pi * 440 * time), sample_rate)

    # Simulate a terminal that cannot resolve ffmpeg or ffprobe.
    monkeypatch.setenv("PATH", str(tmp_path))
    device = MagicMock()
    monkeypatch.setattr(voice.pyaudio, "PyAudio", lambda: device)

    voice.sync_play_audio(path)

    assert device.open.call_args.kwargs["rate"] == sample_rate
    assert device.open.call_args.kwargs["channels"] == 1
    device.get_format_from_width.assert_called_once_with(2)
    stream = device.open.return_value
    frames = b"".join(call.args[0] for call in stream.write.call_args_list)
    assert len(frames) == len(time) * 2
    assert np.max(np.abs(np.frombuffer(frames, dtype=np.int16))) > 1000
    stream.close.assert_called_once()
    device.terminate.assert_called_once()

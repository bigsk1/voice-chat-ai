import asyncio
import base64
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock
import wave

import pytest

from app import app as backend
from app import openai_tts as tts


CUSTOM_URL = "http://localhost:8881/v1/audio/speech"
PCM = b"\x01\x00\x02\x00"


@pytest.mark.parametrize("model,voice,expected", [
    ("tts-1", "onyx", "cedar"),
    ("tts-1-hd", "nova", "cedar"),
    ("gpt-4o-mini-tts", "fable", "cedar"),
    ("gpt-4o-mini-tts", " Echo ", "echo"),
])
def test_only_hosted_settings_migrate(monkeypatch, model, voice, expected):
    monkeypatch.setenv("OPENAI_TTS_URL", tts.DEFAULT_OPENAI_TTS_SPEECH_URL + "/")
    monkeypatch.setenv("OPENAI_MODEL_TTS", model)
    monkeypatch.setenv("OPENAI_TTS_VOICE", voice)
    assert tts.speech_settings()[1:] == ("gpt-realtime-2.1-mini", expected)
    monkeypatch.setenv("OPENAI_TTS_URL", CUSTOM_URL)
    assert tts.speech_settings() == (CUSTOM_URL, model, voice)


@pytest.fixture
def hosted(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "hosted-secret")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("OPENAI_TTS_URL", CUSTOM_URL)
    factory = MagicMock()
    client = MagicMock()
    factory.return_value.__aenter__.return_value = client
    connection = MagicMock()
    client.realtime.connect.return_value.__aenter__.return_value = connection
    connection.recv = AsyncMock(side_effect=[
        SimpleNamespace(type="session.created"), SimpleNamespace(type="session.updated"),
    ])
    connection.session.update = AsyncMock()
    connection.response.create = AsyncMock()
    monkeypatch.setattr(tts, "AsyncOpenAI", factory)
    return factory, client, connection


def delta(data):
    return SimpleNamespace(type="response.output_audio.delta", delta=base64.b64encode(data))


def done(status="completed"):
    return SimpleNamespace(type="response.done", response=SimpleNamespace(status=status))


def speak(path, *, voice, speed, **kwargs):
    asyncio.run(tts.synthesize_speech("What time is it?", path, voice=voice, speed=speed, **kwargs))


def read_pcm(path):
    with wave.open(str(path), "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 24000)
        return audio.readframes(audio.getnframes())


def test_hosted_uses_only_the_final_text_and_joins_audio(hosted, tmp_path):
    factory, client, connection = hosted
    connection.__aiter__.return_value = [
        delta(PCM), SimpleNamespace(type="response.output_audio_transcript.done"), delta(PCM), done(),
    ]
    path = tmp_path / "speech.wav"
    speak(path, voice="marin", speed="1.1", instructions="Gentle", model="tts-1")
    assert factory.call_args.kwargs["websocket_base_url"] == "wss://api.openai.com/v1"
    assert client.realtime.connect.call_args.kwargs["model"] == "gpt-realtime-2.1-mini"
    session = connection.session.update.await_args.kwargs["session"]
    assert session["audio"]["output"] == {
        "voice": "marin", "speed": 1.1, "format": {"type": "audio/pcm", "rate": 24000},
    }
    assert "Gentle" in session["instructions"]
    response = connection.response.create.await_args.kwargs["response"]
    assert response["conversation"] == "none"
    assert response["output_modalities"] == ["audio"]
    assert response["input"] == [{
        "type": "message", "role": "user",
        "content": [{"type": "input_text", "text": "What time is it?"}],
    }]
    assert read_pcm(path) == PCM * 2


@pytest.mark.parametrize("events", [
    [delta(PCM)], [done()], [delta(b"x"), done()], [delta(PCM), done("incomplete")],
    [delta(PCM), done("cancelled")], [delta(PCM), SimpleNamespace(type="error")],
])
def test_unfinished_audio_never_replaces_previous_file(hosted, tmp_path, events):
    _, _, connection = hosted
    connection.__aiter__.return_value = events
    path = tmp_path / "speech.wav"
    path.write_bytes(b"previous")
    with pytest.raises(tts.SpeechError):
        speak(path, voice="echo", speed=1)
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def test_hosted_missing_key_and_connection_errors_are_safe(hosted, monkeypatch, tmp_path):
    factory, _, connection = hosted
    monkeypatch.delenv("OPENAI_API_KEY")
    path = tmp_path / "speech.wav"
    with pytest.raises(tts.SpeechError, match="OPENAI_API_KEY"):
        speak(path, voice="cedar", speed=1)
    factory.assert_not_called()
    connection.recv.side_effect = ValueError("sensitive details")
    with pytest.raises(tts.SpeechError) as exc:
        speak(path, voice="cedar", speed=1, api_key="key")
    assert "sensitive" not in str(exc.value)
    assert not path.exists()


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "cloud-only")
    monkeypatch.delenv("OPENAI_TTS_API_KEY", raising=False)
    factory = Mock(side_effect=AssertionError("Unexpected cloud call"))
    monkeypatch.setattr(tts, "AsyncOpenAI", factory)
    session = MagicMock()
    session.__aenter__.return_value = session
    monkeypatch.setattr(tts.aiohttp, "ClientSession", lambda: session)
    response = session.post.return_value.__aenter__.return_value
    response.status = 200
    response.read = AsyncMock(return_value=PCM)
    response.content_type = "audio/pcm"
    yield session.post, response
    factory.assert_not_called()


def wav_data():
    buf = io.BytesIO()
    with wave.Wave_write(buf) as writer:
        writer.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        writer.writeframes(PCM)
    return buf.getvalue()


@pytest.mark.parametrize("fmt,token", [("pcm", None), ("wav", "custom-only")])
def test_custom_speech_isolated_from_cloud(local, monkeypatch, tmp_path, fmt, token):
    post, response = local
    if token:
        monkeypatch.setenv("OPENAI_TTS_API_KEY", token)
    if fmt == "wav":
        response.read.return_value = wav_data()
        response.content_type = "audio/wav"
    path = tmp_path / "speech.wav"
    speak(path, url=CUSTOM_URL, model="tts-1-hd", voice="Jarvis", speed="0.9", custom_format=fmt)
    assert post.call_args.args == (CUSTOM_URL,)
    options = post.call_args.kwargs
    assert options["allow_redirects"] is False
    assert options["headers"].get("Authorization") == (f"Bearer {token}" if token else None)
    assert options["json"] == {
        "model": "tts-1-hd", "voice": "Jarvis", "input": "What time is it?",
        "speed": 0.9, "response_format": fmt,
    }
    assert read_pcm(path) == PCM


@pytest.mark.parametrize("status,mime,data", [
    (200, "application/json", b"{}"), (200, "audio/mpeg", b"ID3..."),
    (200, "audio/wav", wav_data()[:-2]), (200, "audio/wav", PCM),
    (401, "text/plain", b"private message"), (500, "application/json", b"private message"),
])
def test_custom_errors_never_play_or_fall_back_to_cloud(local, tmp_path, status, mime, data):
    _, response = local
    response.status = status
    response.content_type = mime
    response.read.return_value = data
    path = tmp_path / "speech.wav"
    with pytest.raises(tts.SpeechError) as exc:
        speak(path, url=CUSTOM_URL, voice="Jarvis", speed=1)
    assert "private message" not in str(exc.value)
    if status == 401:
        assert "OPENAI_TTS_API_KEY" in str(exc.value)
    if status == 500:
        assert "OPENAI_MODEL_TTS" in str(exc.value)
    assert not path.exists()


def test_cli_local_without_key_never_plays_stale_audio(local, monkeypatch, tmp_path):
    post, response = local
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("TTS_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_TTS_URL", CUSTOM_URL)
    monkeypatch.setenv("OPENAI_TTS_VOICE", "Bianca")
    monkeypatch.setenv("OPENAI_MODEL_TTS", "qwen3-tts")
    spec = importlib.util.spec_from_file_location("voice_cli", Path(__file__).parents[1] / "cli.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    cli.output_dir = str(tmp_path)
    cli.play_audio = Mock()
    cli.process_and_play("Hello", "unused.wav")
    assert post.call_args.kwargs["json"]["voice"] == "Bianca"
    assert post.call_args.kwargs["json"]["model"] == "qwen3-tts"
    assert "Authorization" not in post.call_args.kwargs["headers"]
    response.status = 503
    cli.process_and_play("Other", "unused.wav")
    cli.play_audio.assert_called_once_with(str(tmp_path / "output.wav"))


@pytest.mark.parametrize("screenshot", [False, True])
def test_dashboard_stop_then_restart_cancels_pending_speech(monkeypatch, tmp_path, screenshot):
    monkeypatch.setattr(backend, "TTS_PROVIDER", "openai")
    monkeypatch.setattr(backend, "output_dir", str(tmp_path))
    monkeypatch.setattr(backend, "audio_playback_stop_requested", False)
    monkeypatch.setattr(backend, "audio_playback_pause_requested", False)
    play_audio = AsyncMock()
    monkeypatch.setattr(backend, "play_audio", play_audio)
    monkeypatch.setattr(backend, "send_message_to_clients", AsyncMock())
    image = tmp_path / "frame.jpg"
    if screenshot:
        image.touch()
        monkeypatch.setattr(backend, "take_screenshot", AsyncMock(return_value=str(image)))
        caption = {"choices": [{"message": {"content": "Hello"}}]}
        monkeypatch.setattr(backend, "analyze_image", AsyncMock(return_value=caption))

    async def run():
        pending = asyncio.Event()

        async def slow_speech(*args, **kwargs):
            pending.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(backend, "synthesize_speech", slow_speech)
        call = backend.execute_once("test") if screenshot else backend.process_and_play("Hello", "unused")
        task = asyncio.create_task(call)
        await asyncio.wait_for(pending.wait(), timeout=2)
        backend.request_audio_playback_stop()
        backend.reset_audio_playback_stop()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)

    asyncio.run(run())
    play_audio.assert_not_awaited()
    assert not image.exists()
    assert not backend._pending_openai_speech

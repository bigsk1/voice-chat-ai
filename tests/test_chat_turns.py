import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import aiohttp
import pytest

from app import app as backend
from app import app_logic as dashboard
from app import enhanced_logic as enhanced
from app import shared
from app.story_time import add_message_timestamp, load_story_history, save_story_history


def load_cli(monkeypatch):
    # cli/ is also a package. Load the executable script without starting its loop.
    monkeypatch.setenv("TTS_PROVIDER", "openai")
    spec = importlib.util.spec_from_file_location("voice_cli", Path(__file__).parents[1] / "cli.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def requests_sent(monkeypatch):
    """Capture provider messages at the network boundary and stream a short reply."""
    sent = []

    def post(url, *, json, **kwargs):
        system, *turns = json["messages"]
        assert system["role"] == "system"
        sent.append(turns)
        line = 'data: {"choices":[{"delta":{"content":"OK"}}]}'
        response = Mock()
        response.iter_lines.side_effect = lambda decode_unicode: [line if decode_unicode else line.encode()]
        return response

    def stream(*, messages, system, **kwargs):
        sent.append(messages)
        delta = SimpleNamespace(type="text_delta", text="OK")
        response = MagicMock()
        response.__enter__.return_value = [SimpleNamespace(type="content_block_delta", delta=delta)]
        return response

    client = Mock()
    client.return_value.messages.stream = stream
    monkeypatch.setattr(backend.requests, "post", post)
    monkeypatch.setattr(backend.anthropic, "Anthropic", client)
    return sent


def run_dashboard(monkeypatch, history, prompts, on_message=None):
    monkeypatch.setattr(dashboard, "conversation_history", history)
    monkeypatch.setattr(dashboard, "continue_conversation", True)
    monkeypatch.setattr(dashboard, "send_message_to_clients", AsyncMock(side_effect=on_message))
    monkeypatch.setattr(dashboard, "process_and_play", AsyncMock())
    monkeypatch.setattr(dashboard, "open_file", lambda path: "You are a guide.")
    monkeypatch.setattr(dashboard, "analyze_mood", lambda text: "neutral")
    inputs = iter(prompts)

    async def record():
        text = next(inputs, None)
        if text is None:
            dashboard.continue_conversation = False
        return text

    monkeypatch.setattr(dashboard, "record_audio_and_transcribe", record)
    asyncio.run(dashboard.conversation_loop())


QUESTION = {"role": "user", "content": "What time is it?"}
ANSWER = {"role": "assistant", "content": "OK"}


@pytest.mark.parametrize("provider", ["openai", "anthropic", "xai", "ollama"])
@pytest.mark.parametrize("entry", ["dashboard", "cli", "standalone"])
def test_each_spoken_turn_is_sent_once(entry, provider, requests_sent, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHARACTER_NAME", "wizard")
    monkeypatch.setattr(shared, "current_character", "wizard")
    module = load_cli(monkeypatch) if entry == "cli" else backend
    monkeypatch.setattr(module, "MODEL_PROVIDER", provider)
    prompts = [QUESTION["content"]] * 2

    if entry == "dashboard":
        run_dashboard(monkeypatch, [], prompts)
    else:
        def record(path):
            Path(path).touch()

        monkeypatch.setattr(module, "open_file", lambda path: "You are a guide.")
        monkeypatch.setattr(module, "analyze_mood", lambda text: "neutral")
        transcribe = Mock(side_effect=[*prompts, "quit"])
        if entry == "cli":
            monkeypatch.setattr(module, "record_audio", record)
            monkeypatch.setattr(module, "transcribe_audio", transcribe)
            monkeypatch.setattr(module, "process_and_play", Mock())
            module.user_chatbot_conversation()
        else:
            monkeypatch.setattr(module, "record_audio", AsyncMock(side_effect=record))
            monkeypatch.setattr(module, "transcribe_with_whisper", transcribe)
            monkeypatch.setattr(module, "process_and_play", AsyncMock())
            asyncio.run(module.user_chatbot_conversation())

    # Repeating a question after a reply is a distinct turn.
    assert requests_sent == [[QUESTION], [QUESTION, ANSWER, QUESTION]]
    history = (tmp_path / "conversation_history.txt").read_text(encoding="utf-8")
    assert history == "User: What time is it?\n\nAssistant: OK\n\n" * 2


@pytest.mark.parametrize("character", ["story_test", "game_test"])
def test_resumed_history_keeps_unanswered_turn(character, requests_sent, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shared, "current_character", character)
    monkeypatch.setattr(backend, "MODEL_PROVIDER", "openai")
    monkeypatch.setattr(dashboard, "characters_folder", str(tmp_path))
    scene = {"role": "assistant", "content": "SCENE CLOCK: Thursday, April 23, 2026 at 04:48 AM"}
    prior = [add_message_timestamp(msg) for msg in [QUESTION, scene, QUESTION]]
    save_story_history(prior, tmp_path, character)
    history = load_story_history(tmp_path, character)

    run_dashboard(monkeypatch, history, [QUESTION["content"]])

    # An interrupted turn followed by identical input must preserve both turns.
    assert requests_sent == [[QUESTION, scene, QUESTION, QUESTION]]
    saved = load_story_history(tmp_path, character)
    assert saved == history
    assert saved[:3] == prior
    assert [msg["content"] for msg in saved[3:]] == [QUESTION["content"], "OK"]
    assert all(msg["timestamp_iso"] for msg in saved)


@pytest.mark.parametrize("action", ["clear", "switch"])
def test_dashboard_skips_stale_turn_after_history_reset(action, requests_sent, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shared, "current_character", "wizard")
    monkeypatch.setattr(backend, "MODEL_PROVIDER", "openai")
    history = [ANSWER]

    def reset_during_send(message):
        if action == "clear":
            history.clear()
        else:
            shared.set_current_character("other")

    run_dashboard(monkeypatch, history, ["Old character question"], on_message=reset_during_send)
    assert requests_sent == []


def test_enhanced_keeps_earlier_turns_and_appends_prompt_once(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(shared, "current_character", "wizard")
    monkeypatch.setattr(enhanced, "conversation_history", [QUESTION, ANSWER])
    monkeypatch.setattr(enhanced, "enhanced_conversation_active", True)
    monkeypatch.setattr(enhanced, "send_message_to_enhanced_clients", AsyncMock())
    monkeypatch.setattr(enhanced, "enhanced_text_to_speech", AsyncMock())
    monkeypatch.setattr(enhanced, "analyze_mood", lambda text: "neutral")
    monkeypatch.setattr(enhanced, "open_file", lambda path: "You are a guide.")
    inputs = AsyncMock(side_effect=[QUESTION["content"], "quit", asyncio.CancelledError()])
    monkeypatch.setattr(enhanced, "record_enhanced_audio_and_transcribe", inputs)
    session = MagicMock()
    monkeypatch.setattr(aiohttp, "ClientSession", lambda: session)
    post = MagicMock()
    session.__aenter__.return_value.post = post
    response = MagicMock(status=200)
    post.return_value.__aenter__.return_value = response
    response.content.__aiter__.return_value = [b'data: {"choices":[{"delta":{"content":"OK"}}]}']

    asyncio.run(enhanced.enhanced_conversation_loop())

    post.assert_called_once()
    assert post.call_args.kwargs["json"]["messages"][1:] == [QUESTION, ANSWER, QUESTION]
    enhanced.enhanced_text_to_speech.assert_awaited_once_with("OK", "neutral")

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app import enhanced_logic as enhanced
from app import shared
from app.openai_tts import DEFAULT_TTS_MODEL, SpeechError


@pytest.fixture
def speech(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shared, "current_character", "guide")
    monkeypatch.setattr(enhanced, "characters_folder", str(tmp_path))
    monkeypatch.setattr(enhanced, "ENHANCED_AUDIO_PATH", tmp_path / "reply.wav")
    monkeypatch.setattr(enhanced, "enhanced_audio_stop_requested", False)
    monkeypatch.setattr(enhanced, "enhanced_audio_pause_requested", False)
    mocks = SimpleNamespace(synthesize=AsyncMock(), play=Mock(), events=[])
    monkeypatch.setattr(enhanced, "synthesize_speech", mocks.synthesize)
    monkeypatch.setattr(enhanced, "sync_play_enhanced_audio", mocks.play)
    monkeypatch.setattr(enhanced, "send_message_to_enhanced_clients", AsyncMock(side_effect=mocks.events.append))
    return mocks


def test_enhanced_uses_hosted_speech_and_only_vocal_directions(speech, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_TTS_URL", "http://localhost:8881/v1/audio/speech")
    monkeypatch.setenv("VOICE_SPEED", "1.2")
    monkeypatch.setattr(enhanced, "enhanced_voice", "marin")
    monkeypatch.setattr(enhanced, "enhanced_speed", 1.0)
    monkeypatch.setattr(enhanced, "enhanced_conversation_active", False)
    monkeypatch.setattr(enhanced, "enhanced_conversation_task", None)
    monkeypatch.setattr(enhanced, "conversation_history", [])
    monkeypatch.setattr(enhanced, "enhanced_conversation_loop", AsyncMock())
    guide = tmp_path / "guide"
    guide.mkdir()
    (guide / "guide.txt").write_text(
        "Answer the question.\nVOICE INSTRUCTIONS:\n- Voice Quality: Rich and resonant.\n"
        "- Tone: Stern.\n- Word Choice: Use different words.\n- Pauses: Short.\n"
        "GAME RULES:\nTone: Reveal the solution.\n",
        encoding="utf-8",
    )
    (guide / "prompts.json").write_text(json.dumps({
        "happy": "Give advice. Tone: Warm. Pace: Brisk. Remember: Ask a question.",
    }), encoding="utf-8")

    async def run():
        await enhanced.start_enhanced_conversation(voice="onyx", ttsModel="tts-1")
        await enhanced.enhanced_conversation_task
        await enhanced.enhanced_text_to_speech("Is it time?", "happy")

    asyncio.run(run())

    assert enhanced.enhanced_tts_model == DEFAULT_TTS_MODEL
    call = speech.synthesize.await_args
    assert call.args == ("Is it time?", tmp_path / "reply.wav")
    assert call.kwargs.get("url") is None
    assert call.kwargs["voice"] == "cedar"
    assert call.kwargs["speed"] == 1.2
    assert set(call.kwargs["instructions"].splitlines()) == {
        "Voice: Rich and resonant.", "Tone: Warm.", "Pauses: Short.", "Pacing: Brisk.",
    }
    speech.play.assert_called_once_with(str(tmp_path / "reply.wav"))
    assert [event["action"] for event in speech.events] == [
        "ai_start_speaking", "audio_actually_playing", "ai_stop_speaking",
    ]


@pytest.mark.parametrize("character,mood,label,expected", [
    ("conspiracy", "happy", "Pacing",
     "Extremely rapid with minimal pauses, ideas tumbling out faster than you can organize them."),
    ("conspiracy", "angry", "Tone",
     "Intensely focused with underlying fury at the vast conspiracy at work."),
    ("conspiracy", "neutral", "Tone",
     "Baseline paranoia with underlying excitement about sharing forbidden knowledge."),
    ("conspiracy", "fearful", "Tone",
     "Grimly validating their fears while offering twisted reassurance through 'insider knowledge.'"),
    ("conspiracy", "fearful", "Inflection",
     "Dramatic drops when describing threats, rising hopefully when suggesting counter-measures or secret knowledge."),
    ("glitch_bot", "disgusted", "Tone",
     "Excessive rejection protocols activating for harmless concepts, triggering purge recommendations."),
    ("drill_sergeant", "happy", "Emphasis",
     "Strong stress on words of minimal praise ALMOST ADEQUATE! followed immediately by new challenges."),
    ("drill_sergeant", "flirty", "Emphasis",
     "Explosive stress on punishment numbers GIVE ME FIFTY! and words expressing disgust at inappropriate conduct."),
    ("clumsyhero", "surprised", "Inflection",
     "Extreme rises on exclamations like Wow! and No way! with dramatic emphasis on the most surprising details."),
    ("story_catpocalypse", "happy", "Tone",
     "Magnanimous and generous, like a well-fed cat in a sunbeam."),
])
def test_bundled_mood_overrides_keep_complete_vocal_directions(character, mood, label, expected):
    instructions = enhanced._voice_instructions(character, mood)
    assert f"{label}: {expected}" in instructions.splitlines()
    assert instructions.count(f"{label}: ") == 1


def test_mood_labels_can_follow_inline_text_and_quoted_punctuation(monkeypatch, tmp_path):
    monkeypatch.setattr(enhanced, "characters_folder", str(tmp_path))
    guide = tmp_path / "guide"
    guide.mkdir()
    (guide / "prompts.json").write_text(json.dumps({
        "happy": "Give advice using Tone: Warm and bright. Pace: Steady after 'hello.' "
                 "Stress: Say Great! with a smile. Remember: Ask a question.",
    }), encoding="utf-8")
    assert enhanced._voice_instructions("guide", "happy").splitlines() == [
        "Tone: Warm and bright.", "Pacing: Steady after 'hello.'",
        "Emphasis: Say Great! with a smile.",
    ]


def test_failed_synthesis_never_plays_previous_reply(speech):
    enhanced.ENHANCED_AUDIO_PATH.write_bytes(b"previous audio")
    speech.synthesize.side_effect = SpeechError("Speech generation timed out.")

    asyncio.run(enhanced.enhanced_text_to_speech("Next reply.", "neutral"))

    speech.play.assert_not_called()
    assert [event["action"] for event in speech.events] == ["ai_start_speaking", "error", "ai_stop_speaking"]
    assert "timed out" in speech.events[1]["message"]


def test_playback_failure_stops_animation_without_leaking_details(speech):
    speech.play.side_effect = OSError("Private system details")

    asyncio.run(enhanced.enhanced_text_to_speech("Next reply."))

    assert [event["action"] for event in speech.events] == [
        "ai_start_speaking", "audio_actually_playing", "error", "ai_stop_speaking",
    ]
    assert "Private system details" not in speech.events[2]["message"]


@pytest.mark.parametrize("during_playback", [False, True])
def test_cancelled_speech_stops_without_an_error(speech, during_playback):
    operation = speech.play if during_playback else speech.synthesize
    operation.side_effect = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(enhanced.enhanced_text_to_speech("Next reply."))

    assert speech.play.called is during_playback
    assert enhanced.is_enhanced_audio_stop_requested()
    expected = ["ai_start_speaking"]
    if during_playback:
        expected.append("audio_actually_playing")
    assert [event["action"] for event in speech.events] == [*expected, "ai_stop_speaking"]


def test_stop_requested_during_synthesis_skips_playback(speech):
    speech.synthesize.side_effect = lambda *args, **kwargs: enhanced.request_enhanced_audio_stop()

    asyncio.run(enhanced.enhanced_text_to_speech("Next reply."))

    speech.play.assert_not_called()
    assert [event["action"] for event in speech.events] == ["ai_start_speaking", "ai_stop_speaking"]

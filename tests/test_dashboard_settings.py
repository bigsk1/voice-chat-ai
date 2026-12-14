import re
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from app.main import _dashboard_model_providers, _dashboard_tts_providers, app
from app.openai_tts import DEFAULT_TTS_MODEL, HOSTED_VOICES


DASHBOARD_ENV_KEYS = (
    "MODEL_PROVIDER",
    "TTS_PROVIDER",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_MODEL",
    "OPENAI_TTS_URL",
    "OPENAI_TTS_VOICE",
    "OPENAI_TTS_API_KEY",
    "XAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_MODEL",
    "ELEVENLABS_API_KEY",
    "TYPECAST_API_KEY",
    "SPEECHIFY_API_KEY",
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "KOKORO_BASE_URL",
    "KOKORO_TTS_VOICE",
    "SPARKTTS_MODEL_DIR",
)


@pytest.fixture
def clean_dashboard_env(monkeypatch):
    for name in DASHBOARD_ENV_KEYS:
        monkeypatch.delenv(name, raising=False)


def select_values(html: str, select_id: str) -> list[str]:
    match = re.search(
        rf'<select id="{select_id}"[^>]*>(.*?)</select>', html, re.DOTALL
    )
    assert match is not None
    return re.findall(r'<option value="([^"]*)"', match.group(1))


def test_dashboard_hides_unconfigured_providers(clean_dashboard_env, monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "openai")
    monkeypatch.setenv("TTS_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "your_api_key_here")
    monkeypatch.setenv("XAI_API_KEY", "your_api_key_here")

    response = TestClient(app).get("/")

    assert response.status_code == 200
    assert select_values(response.text, "provider-select") == [""]
    assert select_values(response.text, "tts-select") == [""]
    assert response.text.count('id="model-select"') == 1
    assert response.text.count('id="voice-select"') == 1
    assert 'id="start-conversation-btn" disabled' in response.text


def test_dashboard_lists_configured_cloud_providers(clean_dashboard_env, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-xai-key")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-elevenlabs-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "your_api_key_here")
    monkeypatch.setenv("TYPECAST_API_KEY", "your_api_key_here")
    monkeypatch.setenv("SPEECHIFY_API_KEY", "your_api_key_here")

    response = TestClient(app).get("/")

    assert select_values(response.text, "provider-select") == ["xai"]
    assert select_values(response.text, "tts-select") == ["xai", "elevenlabs"]


@pytest.mark.parametrize(
    "old_openai, old_claude, expected",
    [
        ("gpt-5-mini", "claude-sonnet-4-5", "gpt-6.1-terra"),
        ("gpt-5-mini-2025-08-07", "claude-sonnet-4-5-20250929", "gpt-6.1-terra"),
        ("gpt-4o-mini", "claude-sonnet-4-5", "gpt-6-luna"),
        ("gpt-4o", "claude-sonnet-4-5", "gpt-6-luna"),
    ],
)
def test_old_config_selects_available_chat_models(
    clean_dashboard_env, monkeypatch, old_openai, old_claude, expected
):
    monkeypatch.setenv("OPENAI_MODEL", old_openai)
    monkeypatch.setenv("ANTHROPIC_MODEL", old_claude)
    html = TestClient(app).get("/").text
    assert f'id="model-options-openai" data-initial="{expected}"' in html
    assert 'id="model-options-anthropic" data-initial="claude-sonnet-4-6"' in html
    assert f'value="{old_openai}"' not in html
    assert f'value="{old_claude}"' not in html


def test_custom_endpoints_keep_local_model_aliases(clean_dashboard_env, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8080/v1/chat/completions")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:8081")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5-mini")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
    html = TestClient(app).get("/").text
    assert 'id="model-options-openai" data-initial="gpt-5-mini"' in html
    assert 'id="model-options-anthropic" data-initial="claude-sonnet-4-5"' in html


def test_enhanced_selects_configured_model_before_javascript_runs(monkeypatch):
    monkeypatch.setattr("app.enhanced_logic.enhanced_model", "gpt-6-luna")
    client = TestClient(app)
    html = client.get("/enhanced").text
    assert '<option value="gpt-6-luna" selected>' in html
    assert client.get("/enhanced_defaults").json()["model"] == "gpt-6-luna"


def test_enhanced_reconnect_restores_paused_session_without_restarting(monkeypatch):
    from app import enhanced_logic as enhanced

    monkeypatch.setattr(enhanced, "enhanced_conversation_active", True)
    monkeypatch.setattr(enhanced, "enhanced_voice", "echo")
    monkeypatch.setattr(enhanced, "enhanced_audio_playing", True)
    monkeypatch.setattr(enhanced, "enhanced_audio_pause_requested", False)
    monkeypatch.setattr(enhanced, "enhanced_audio_stop_requested", False)
    start = AsyncMock()
    monkeypatch.setattr(enhanced, "_start_enhanced_conversation", start)
    monkeypatch.setenv("UI_SERVER_LOGS", "false")
    with TestClient(app) as client:
        with client.websocket_connect("/ws_enhanced") as socket:
            assert socket.receive_json()["playing"]
            assert client.post("/pause_enhanced_audio").json()["status"] == "paused"
            assert socket.receive_json()["action"] == "audio_paused"

        with client.websocket_connect("/ws_enhanced") as socket:
            state = socket.receive_json()
            assert state["action"] == "connected"
            assert state["active"] and state["playing"] and state["paused"]
            assert state["settings"]["voice"] == "echo"
            result = client.post("/start_enhanced_conversation", json={"voice": "marin"})
            assert result.json()["status"] == "already_running"
            assert socket.receive_json() == {**state, "action": "enhanced_state"}
            start.assert_not_awaited()
            assert client.post("/resume_enhanced_audio").json()["status"] == "resumed"
            assert socket.receive_json()["action"] == "audio_resumed"

        with client.websocket_connect("/ws_enhanced") as socket:
            assert socket.receive_json() == {**state, "paused": False}


def test_hosted_voice_pickers_use_supported_defaults(clean_dashboard_env, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_TTS_VOICE", "unknown-voice")
    monkeypatch.setattr("app.enhanced_logic.enhanced_voice", "marin")
    client = TestClient(app)

    dashboard = client.get("/").text
    template = dashboard.split('id="voice-options-openai"', 1)[1].split("</template>", 1)[0]
    assert 'data-initial="cedar"' in template
    assert re.findall(r'<option value="([^"]+)"', template) == list(HOSTED_VOICES)

    enhanced = client.get("/enhanced").text
    assert select_values(enhanced, "voiceSelect") == list(HOSTED_VOICES)
    assert '<option value="marin" selected>' in enhanced
    assert 'id="ttsModelSelect"' not in enhanced
    defaults = client.get("/enhanced_defaults").json()
    assert defaults["voice"] == "marin"
    assert defaults["tts_model"] == DEFAULT_TTS_MODEL


@pytest.mark.parametrize("custom_key", [None, "local-only-key"])
def test_custom_voice_discovery_keeps_clones_and_never_sends_cloud_key(
    clean_dashboard_env, monkeypatch, custom_key
):
    monkeypatch.setenv("OPENAI_TTS_URL", "http://localhost:8881/v1/audio/speech")
    monkeypatch.setenv("OPENAI_TTS_VOICE", "Jarvis")
    monkeypatch.setenv("OPENAI_API_KEY", "cloud-only-key")
    if custom_key:
        monkeypatch.setenv("OPENAI_TTS_API_KEY", custom_key)

    session = MagicMock()
    session.__aenter__.return_value = session
    monkeypatch.setattr("app.main.aiohttp.ClientSession", lambda: session)
    get = session.get
    result = get.return_value.__aenter__.return_value
    result.status = 200
    result.json = AsyncMock(return_value={"voices": ["Jarvis"]})
    client = TestClient(app)
    html = client.get("/").text
    template = html.split('id="voice-options-openai"', 1)[1].split("</template>", 1)[0]
    assert 'data-initial="Jarvis"' in template
    assert "<option" not in template
    assert client.get("/openai_tts_voices").json()["voices"] == [
        {"id": "Jarvis", "name": "Jarvis"}
    ]
    assert get.call_args.args == ("http://localhost:8881/v1/voices",)
    assert get.call_args.kwargs["allow_redirects"] is False
    auth = get.call_args.kwargs["headers"].get("Authorization")
    assert auth == (f"Bearer {custom_key}" if custom_key else None)


def test_dashboard_lists_speechify_when_key_configured(clean_dashboard_env, monkeypatch):
    monkeypatch.setenv("TTS_PROVIDER", "speechify")
    monkeypatch.setenv("SPEECHIFY_API_KEY", "test-speechify-key")
    monkeypatch.setenv("SPEECHIFY_TTS_VOICE", "geffen_32")

    response = TestClient(app).get("/")

    assert select_values(response.text, "tts-select") == ["speechify"]
    assert 'id="tts-select" data-initial="speechify" data-configured="speechify"' in response.text
    assert 'id="voice-options-speechify" data-initial="geffen_32"' in response.text


def test_dashboard_supports_local_and_custom_tts_without_cloud_key(
    clean_dashboard_env, monkeypatch
):
    monkeypatch.setenv("MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("TTS_PROVIDER", "typecast")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("KOKORO_BASE_URL", "http://localhost:8880/v1")
    monkeypatch.setenv("OPENAI_TTS_URL", "http://localhost:8881/v1/audio/speech")

    response = TestClient(app).get("/")

    assert select_values(response.text, "provider-select") == ["ollama"]
    assert select_values(response.text, "tts-select") == ["openai", "kokoro"]
    assert 'id="provider-select" data-initial="ollama" data-configured="anthropic"' in response.text
    assert 'id="tts-select" data-initial="openai" data-configured="typecast"' in response.text


def test_spark_tts_requires_configured_model_files(clean_dashboard_env, monkeypatch, tmp_path):
    monkeypatch.setenv("SPARKTTS_MODEL_DIR", str(tmp_path))
    assert ("sparktts", "Spark-TTS (Local)") not in _dashboard_tts_providers()

    for part in ("LLM", "BiCodec"):
        folder = tmp_path / part
        folder.mkdir()
        (folder / "model.safetensors").touch()

    assert ("sparktts", "Spark-TTS (Local)") in _dashboard_tts_providers()
    assert _dashboard_model_providers() == []

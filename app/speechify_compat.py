"""Small helpers for talking to the Speechify API."""

from importlib.metadata import version
from pathlib import Path
import tomllib


SPEECHIFY_CALLER = "voice-chat-ai"


def _caller_version():
    manifest = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if manifest.is_file():
        with manifest.open("rb") as handle:
            project = tomllib.load(handle).get("project", {})
        if project.get("name") == SPEECHIFY_CALLER:
            return project["version"]
    return version(SPEECHIFY_CALLER)


SPEECHIFY_CALLER_VERSION = _caller_version()


def speechify_caller_headers():
    """Attribution headers that tell Speechify which integration sent a request."""
    return {
        "Speechify-Caller": SPEECHIFY_CALLER,
        "Speechify-Caller-Version": SPEECHIFY_CALLER_VERSION,
    }

"""Save your Gemini API key to .env (input is hidden) after checking it with Google.

Usage:  .venv\\Scripts\\python.exe scripts\\set_gemini_key.py      (Windows)
        .venv/bin/python scripts/set_gemini_key.py                (Mac / Linux)

Get a key at https://aistudio.google.com/apikey -> "Create API key" -> copy it.
Gemini API keys start with "AIza" and are 39 characters long.

The key is tested *before* it is saved, so a wrong paste never overwrites a working key.
It is written only to the git-ignored .env file and is never printed.
"""

from __future__ import annotations

import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from placement_assistant.deps import ensure_ready  # noqa: E402

ensure_ready()  # clear message instead of a traceback if run with the wrong Python

from placement_assistant.config import Settings  # noqa: E402
from placement_assistant.llm.base import LLMError, friendly_error  # noqa: E402
from placement_assistant.llm.gemini import GEMINI_KEY_PATTERN, KEY_HELP_URL, GeminiClient, check_gemini_key  # noqa: E402


def clean_key(raw: str) -> str:
    """Pull the key out of common paste mistakes: quotes, 'GEMINI_API_KEY=' prefix, extra text."""
    found = GEMINI_KEY_PATTERN.search(raw)
    if found:
        return found.group(0)
    key = raw.strip().strip("'\"")
    for prefix in ("GEMINI_API_KEY=", "GOOGLE_API_KEY="):
        if key.upper().startswith(prefix):
            key = key[len(prefix):].strip().strip("'\"")
    return key


def save_key(key: str) -> None:
    env = ROOT / ".env"
    keep = []
    if env.exists():
        keep = [ln for ln in env.read_text(encoding="utf-8").splitlines() if not ln.startswith(("GEMINI_API_KEY=", "GOOGLE_API_KEY="))]
    keep.append(f"GEMINI_API_KEY={key}")
    env.write_text("\n".join(keep) + "\n", encoding="utf-8")


def main() -> int:
    print(f"Get a key at {KEY_HELP_URL}  ->  'Create API key'  ->  copy it (it starts with AIza).")
    key = clean_key(getpass.getpass("Paste your Gemini API key (input is hidden) and press Enter: "))
    if not key:
        print("No key entered; nothing changed.")
        return 1
    if not GEMINI_KEY_PATTERN.fullmatch(key):
        print(f"Note: this does not look like a Gemini API key (those start with 'AIza' and are 39 characters;"
              f" this is {len(key)}). Checking it with Google anyway...")
    else:
        print("Checking the key with Google...")

    model = Settings.from_env().gemini_model
    status, detail = check_gemini_key(key, model)
    if status == "invalid":
        print(f"\nGoogle rejected this key: {detail}")
        print("Nothing was saved - .env is unchanged.")
        print(f"Open {KEY_HELP_URL}, click 'Create API key', press the copy button next to the key,")
        print("and run this script again.")
        return 2

    save_key(key)
    if status == "unknown":
        print(f"Saved to .env, but Google could not be reached to confirm it ({detail}).")
        print("Check your internet connection; the app will use the key when it can.")
        return 0

    print("Key accepted by Google and saved to .env (git-ignored). Trying one short request...")
    try:
        out = GeminiClient(api_key=key, model=model).ping()
        print(f"OK - Gemini ({out.model}) replied in {out.latency_ms:.0f} ms. Restart the app to use it.")
    except LLMError as exc:
        print(f"The key is valid, but the test request failed: {friendly_error(str(exc))}.")
        print("The app falls back to its offline features until Gemini is available again.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

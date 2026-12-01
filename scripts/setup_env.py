"""One-step project setup: create .venv, install the requirements, check that everything works.

Windows:      double-click setup.bat   (or type  .\\setup.bat  in the VS Code terminal)
Mac / Linux:  python3 scripts/setup_env.py

Safe to run again at any time - it only installs what is missing. The full pip log of the
last run is kept in outputs/setup_log.txt, so an error is never lost if the terminal is
cleared. Uses only the standard library, so it runs before anything is installed.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
WIN = os.name == "nt"
VENV_PY = VENV / ("Scripts/python.exe" if WIN else "bin/python")
LOG = ROOT / "outputs" / "setup_log.txt"
MIN_PY = (3, 10)
NEWEST_TESTED = (3, 12)
CORE_IMPORTS = "streamlit, pymupdf, google.genai, pydantic, numpy, pandas, sklearn, dotenv"
TOTAL = 6

PY_CMD = r".venv\Scripts\python.exe" if WIN else ".venv/bin/python"

# (pattern in the pip log, what it means, what to do) - first match wins
PIP_PROBLEMS = [
    (r"CERTIFICATE_VERIFY_FAILED|SSLError|SSL: ",
     "pip could not make a secure connection to pypi.org.",
     ["This is usually a college/office network, VPN or antivirus 'HTTPS scanning' intercepting traffic.",
      "Switch to a different network (e.g. a phone hotspot) or turn the VPN off, then run setup again."]),
    (r"getaddrinfo failed|NewConnectionError|Max retries exceeded|ConnectTimeout|ReadTimeout|timed out|ProxyError|"
     r"Temporary failure in name resolution|Network is unreachable",
     "pip could not reach pypi.org (network problem).",
     ["Check that the internet works, turn off any VPN/proxy, or try a different network (phone hotspot).",
      "Then run setup again - it resumes where it stopped."]),
    (r"WinError 5\b|Access is denied|WinError 32|being used by another process|PermissionError",
     "Windows blocked pip from writing a file (it is locked or protected).",
     ["Close any running copy of the app and any other terminal that uses .venv.",
      "OneDrive can lock files while syncing: click the OneDrive cloud icon -> Pause syncing -> 2 hours.",
      "If antivirus shows a warning about python.exe, allow it. Then run setup again."]),
    (r"WinError 206|filename or extension is too long|Long Path|path too long",
     "A file path inside .venv is longer than Windows allows (260 characters).",
     ["Move the project to a short folder such as C:\\Projects\\placement-assistant,",
      "delete the .venv folder there, and run setup again."]),
    (r"No space left|Errno 28|WinError 112",
     "The disk is full.",
     ["Free a few GB of disk space and run setup again."]),
    (r"No matching distribution found|Could not find a version that satisfies",
     "pip could not find a compatible download for a package.",
     ["If your internet is fine, your Python version is the likely cause:",
      "install 64-bit Python 3.12 from python.org, delete the .venv folder, and run setup again."]),
]


def say(msg: str = "") -> None:
    print(msg, flush=True)


def step(n: int, msg: str) -> None:
    say(f"\n[{n}/{TOTAL}] {msg}")


def run(cmd, **kw) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], cwd=ROOT, **kw)


def fail(msg: str, hints=(), show_log: bool = False) -> int:
    say("\n" + "=" * 70)
    say("SETUP FAILED: " + msg)
    for h in hints:
        say("  - " + h)
    if show_log:
        say(f"\nThe full pip log is in outputs{os.sep}setup_log.txt (send it to whoever helps you).")
    say("=" * 70)
    return 1


# ------------------------------------------------------------------ helpers
def venv_version():
    """(major, minor) of the .venv interpreter, or None if it is missing or broken."""
    if not VENV_PY.exists():
        return None
    r = run([VENV_PY, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    major, minor = r.stdout.strip().split(".")
    return int(major), int(minor)


def venv_created_elsewhere() -> bool:
    """True if pyvenv.cfg says .venv was made in another folder: moved venvs break activation and pip.exe."""
    cfg = VENV / "pyvenv.cfg"
    if not cfg.exists():
        return False
    for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("command") and "-m venv" in line:
            target = line.split("-m venv", 1)[1].strip()
            target = re.sub(r"^(--?[\w-]+(=\S+)?\s+)*", "", target).strip().strip('"')
            if not target:
                return False
            return os.path.normcase(os.path.abspath(target)) != os.path.normcase(str(VENV))
    return False


def create_venv(clear: bool) -> bool:
    cmd = [sys.executable, "-m", "venv"] + (["--clear"] if clear else []) + [VENV]
    return run(cmd).returncode == 0 and VENV_PY.exists()


def diagnose_pip_failure() -> int:
    text = LOG.read_text(encoding="utf-8", errors="replace") if LOG.exists() else ""
    for pattern, meaning, hints in PIP_PROBLEMS:
        if re.search(pattern, text):
            return fail(meaning, hints, show_log=True)
    return fail("pip could not install the requirements.",
                ["Scroll up and read the first line that starts with ERROR.",
                 "Run setup again once - temporary network errors often fix themselves."], show_log=True)


def gemini_key_present() -> bool:
    if os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip():
        return True
    env = ROOT / ".env"
    if not env.exists():
        return False
    for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
        name, _, value = line.partition("=")
        if name.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and value.strip().strip('"\''):
            return True
    return False


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-tests", action="store_true", help="do not run the test suite at the end")
    ap.add_argument("--no-pause", action="store_true", help=argparse.SUPPRESS)  # handled by setup.bat
    args = ap.parse_args()

    say("Placement Prep Assistant - setup")
    say(f"Project folder: {ROOT}")

    # 1. Python itself
    step(1, "Checking Python")
    v = sys.version_info
    say(f"    Python {v.major}.{v.minor}.{v.micro} ({'64' if sys.maxsize > 2**32 else '32'}-bit) at {sys.executable}")
    if (v.major, v.minor) < MIN_PY:
        return fail(f"Python {MIN_PY[0]}.{MIN_PY[1]} or newer is required.",
                    ["Install Python 3.12 (64-bit) from https://www.python.org/downloads/ and tick 'Add python.exe to PATH'.",
                     "Close and reopen VS Code, then run setup again."])
    if sys.maxsize <= 2**32:
        return fail("This is 32-bit Python; some packages (pyarrow, faiss) only ship 64-bit builds.",
                    ["Install the 64-bit Python 3.12 installer from python.org, then run setup again."])
    if (v.major, v.minor) > NEWEST_TESTED:
        say(f"    Note: the project was tested with Python {NEWEST_TESTED[0]}.{NEWEST_TESTED[1]}. If a package fails to install, use Python 3.12.")

    # 2. Virtual environment
    step(2, "Preparing the virtual environment (.venv)")
    have = venv_version()
    if have is None and VENV.exists():
        say("    .venv exists but is broken - rebuilding it.")
        if not create_venv(clear=True):
            return fail("Could not rebuild .venv.", ["Close every terminal and app that uses .venv, delete the .venv folder, and run setup again."])
    elif have is not None and venv_created_elsewhere():
        say("    .venv was created in a different folder (the project was moved) - rebuilding it.")
        if not create_venv(clear=True):
            return fail("Could not rebuild .venv.", ["Close every terminal and app that uses .venv, delete the .venv folder, and run setup again."])
    elif have is not None and have < MIN_PY:
        say(f"    .venv uses Python {have[0]}.{have[1]}, which is too old - rebuilding it.")
        if not create_venv(clear=True):
            return fail("Could not rebuild .venv.", ["Delete the .venv folder and run setup again."])
    elif have is None:
        say("    Creating .venv ...")
        if not create_venv(clear=False):
            return fail("Could not create .venv.", ["Make sure the project folder is not read-only and run setup again."])
    else:
        say(f"    Using the existing .venv (Python {have[0]}.{have[1]}).")
    say(f"    Interpreter: {VENV_PY}")

    # 3. Packages
    step(3, "Installing packages from requirements.txt (first time: 2-5 minutes)")
    LOG.parent.mkdir(exist_ok=True)
    if LOG.exists():
        LOG.unlink()
    pip = [VENV_PY, "-m", "pip", "install", "-r", "requirements.txt", "--disable-pip-version-check",
           "--retries", "10", "--timeout", "60", "--log", LOG]
    if run(pip).returncode != 0:
        return diagnose_pip_failure()

    # 4. Imports
    step(4, "Checking that every package imports")
    r = run([VENV_PY, "-c", f"import {CORE_IMPORTS}"], capture_output=True, text=True)
    if r.returncode != 0:
        last = (r.stderr.strip().splitlines() or ["unknown error"])[-1]
        return fail(f"A package is installed but does not import: {last}",
                    ["Run setup again. If it repeats, delete the .venv folder and run setup once more."])
    say("    Core packages OK.")
    if run([VENV_PY, "-c", "import faiss"], capture_output=True).returncode == 0:
        say("    FAISS OK (exact vector index).")
    else:
        say("    FAISS not available - the app uses its NumPy fallback (same results, slightly slower).")

    # 5. Project files
    step(5, "Preparing project files")
    sample = ROOT / "data" / "samples" / "sample_resume.pdf"
    if sample.exists():
        say("    Sample resume present.")
    elif run([VENV_PY, "scripts/make_sample_resume.py"]).returncode == 0:
        say("    Sample resume created.")
    else:
        say("    Could not create the sample resume (optional - you can upload your own PDF).")
    cred = Path.home() / ".streamlit" / "credentials.toml"
    if not cred.exists():
        try:
            cred.parent.mkdir(exist_ok=True)
            cred.write_text('[general]\nemail = ""\n', encoding="utf-8")
            say("    Turned off Streamlit's one-time 'Email:' question (same as pressing Enter at it).")
        except OSError:
            say("    Note: the first time the app starts, Streamlit may ask for an email - just press Enter.")
    if gemini_key_present():
        say("    Gemini API key found in .env.")
    else:
        say("    No Gemini API key yet. The app still works in offline mode.")
        say(f"    To add one:  {PY_CMD} scripts{os.sep}set_gemini_key.py")

    # 6. Tests
    if args.skip_tests:
        step(6, "Tests skipped (--skip-tests)")
    else:
        step(6, "Running the 85 automated tests (under a minute)")
        if run([VENV_PY, "-m", "pytest", "-p", "no:cacheprovider"]).returncode != 0:
            return fail("Some tests failed.", ["Scroll up to see which test and why.",
                                               "The app may still start; send the output to whoever helps you."])

    say("\n" + "=" * 70)
    say("SETUP COMPLETE")
    say("  Start the app:    " + ("run_app.bat   (or: " + PY_CMD + " -m streamlit run app.py)" if WIN else PY_CMD + " -m streamlit run app.py"))
    say(f"  Run the tests:    {PY_CMD} -m pytest")
    say(f"  Gemini API key:   {PY_CMD} scripts{os.sep}set_gemini_key.py")
    if WIN:
        say("  In VS Code: Ctrl+Shift+P -> 'Python: Select Interpreter' -> pick the one in .venv")
    say("=" * 70)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        say("\nSetup stopped. Run it again any time - it continues where it left off.")
        raise SystemExit(130)

"""Dependency check with a plain-English fix, instead of a ModuleNotFoundError traceback.

The usual cause of a missing package is running the project with the wrong Python
(the global one instead of the project's ``.venv``), or ``.venv`` never having been
filled. This module uses only the standard library so it works in both cases.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
VENV_PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

# import name -> name on PyPI
REQUIRED = {
    "streamlit": "streamlit",
    "pymupdf": "pymupdf",
    "google.genai": "google-genai",
    "pydantic": "pydantic",
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "dotenv": "python-dotenv",
}


def missing_packages() -> list[str]:
    """PyPI names of required packages the *current* interpreter cannot import."""
    missing = []
    for module, pip_name in REQUIRED.items():
        try:
            found = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):  # e.g. parent package "google" absent
            found = False
        if not found:
            missing.append(pip_name)
    return missing


def _in_project_venv() -> bool:
    try:
        return Path(sys.prefix).resolve() == VENV.resolve()
    except OSError:
        return False


def explain(missing: list[str], command: str | None = None) -> str:
    """Human-readable diagnosis and fix for a missing-package situation."""
    setup = "setup.bat (double-click it, or type  .\\setup.bat  in the VS Code terminal)" if os.name == "nt" else "python3 scripts/setup_env.py"
    lines = [
        f"Missing Python packages: {', '.join(missing)}",
        f"Python in use: {sys.executable}",
        "",
    ]
    if not VENV_PYTHON.exists():
        lines += ["The project's virtual environment (.venv) has not been created yet.", f"Fix: run {setup}"]
    elif not _in_project_venv():
        rel_py = os.path.relpath(VENV_PYTHON, Path.cwd()) if Path.cwd().drive == VENV_PYTHON.drive else str(VENV_PYTHON)
        lines += [
            "That is NOT the project's .venv, so it cannot see the packages installed there.",
            "Fix (pick one):",
            f"  - run it with the project's Python:  {rel_py} {command or '<script>'}",
            "  - or activate .venv first:  .venv\\Scripts\\Activate.ps1   (the prompt then starts with (.venv))",
            "  - in VS Code: Ctrl+Shift+P -> 'Python: Select Interpreter' -> choose the one in .venv",
        ]
    else:
        lines += ["You are in the project's .venv, but the packages were never installed into it.", f"Fix: run {setup}"]
    return "\n".join(lines)


def ensure_ready() -> None:
    """Exit with a clear message if required packages are missing (for command-line scripts)."""
    missing = missing_packages()
    if not missing:
        return
    script = Path(sys.argv[0]) if sys.argv and sys.argv[0] else None
    command = None
    if script is not None:
        try:
            command = " ".join([str(script.resolve().relative_to(ROOT)), *sys.argv[1:]])
        except ValueError:
            command = " ".join(sys.argv)
    print("\n" + explain(missing, command) + "\n", file=sys.stderr)
    raise SystemExit(1)

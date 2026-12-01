"""Task 4 - Reporting & Personalization."""

from .builder import build_report, readiness_band
from .render import report_to_markdown, save_artifacts

__all__ = ["build_report", "readiness_band", "report_to_markdown", "save_artifacts"]

"""For every test: the computer's own calendar file and Chroma folder stay as they are, on any platform. The calendar
is SQL Server, as the tests expect (they replace its connection), and the app's start embeds nothing. A test of the
SQLite calendar or of the first-start embedding sets its own file or folder (tests/test_deployment.py)."""
import pytest

from app import main
from app.tools import calendar_tools


@pytest.fixture(autouse=True)
def keep_the_computers_calendar_and_chroma(monkeypatch):
    monkeypatch.setattr(calendar_tools, "SQLITE_FILE", None)
    monkeypatch.setattr(main, "build_store_if_empty", lambda: None)

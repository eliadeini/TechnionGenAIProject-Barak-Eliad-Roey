"""What the app needs on Streamlit Community Cloud, where there is no SQL Server and no Windows: the calendar in a
SQLite file (app/tools/calendar_tools.py), the documents embedded on the first start (app.main.warm_up), a new SQLite
(app/__init__.py) and the CPU build of torch (requirements.txt). No API key, no internet.
Run:  python -m pytest -q"""
import os
import runpy
import sqlite3
import subprocess
import sys
import types
from datetime import date, datetime, time, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from packaging.requirements import Requirement

import app
from app import main
from app.embedding import embedding
from app.embedding.embedding import build_store_if_empty   # the real one: conftest.py replaces the one in app.main
from app.jobs import DEFAULT_CODE   # the course's Python Dev: the only job the tests here rely on
from app.scheduling_advisor.scheduling_advisor import COURSE_POSITIONS, COURSE_YEAR, ScheduleDB, SqlServerCalendar
from app.tools import calendar_tools

ROOT = Path(__file__).resolve().parents[1]
TEN = time(10, 0)


@pytest.fixture
def sqlite_calendar(tmp_path, monkeypatch):
    """The calendar is a new SQLite file, as on the cloud's first start."""
    path = tmp_path / "calendar" / "tech.db"   # its folder does not exist yet
    monkeypatch.setattr(calendar_tools, "SQLITE_FILE", str(path))
    return path


def rows_of(position, first_day):
    """The rows get_slots returns, made from ScheduleDB.slots of the course year (the rules of db_Tech.sql)."""
    df = ScheduleDB.slots(*COURSE_YEAR)
    return sorted((date.fromisoformat(d), time.fromisoformat(t), p, int(a)) for d, t, p, a in df.itertuples(index=False)
                  if p == position and d >= f"{first_day}")


def a_free_slot_ahead(position="Python Dev"):
    """A free slot of `position` after today, in the calendar's own rows."""
    tomorrow = datetime.now().date() + timedelta(days=1)
    return next((d, t) for d, t, p, a in calendar_tools.get_slots(tomorrow, position) if a)


def test_the_sqlite_calendar_starts_as_db_tech_sql(sqlite_calendar):
    # the first call creates the file: the 2024 slots of the four positions of db_Tech.sql, by its rules
    assert calendar_tools.last_dates() == {p: date(2024, 12, 31) for p in COURSE_POSITIONS}
    assert sqlite_calendar.exists()
    assert sorted(calendar_tools.get_slots(date(2024, 4, 1), "Python Dev")) == rows_of("Python Dev", "2024-04-01")


def test_the_start_adds_the_days_ahead_and_the_search_finds_them(sqlite_calendar):
    # db_Tech.sql holds 2024 only: without the days after it, a conversation of today finds no slot of Python Dev
    assert SqlServerCalendar.extend(days_ahead=35) > 0
    today = datetime.now().date()
    assert today + timedelta(days=30) <= calendar_tools.last_dates()[DEFAULT_CODE] <= today + timedelta(days=35)
    assert SqlServerCalendar.extend(days_ahead=35) == 0   # the next start: nothing is missing, nothing is added
    now = f"{datetime.now():%Y-%m-%d %H:%M}"
    weeks = [f"{today + timedelta(days=1)}", f"{today + timedelta(days=14)}"]
    found = SqlServerCalendar().get_next_three_dates(now, weeks, ["09:00", "17:00"], position=DEFAULT_CODE)
    assert len(found) == 3 and set(found["status"]) == {"offer"} and all(slot > now for slot in found["slot"])


def test_book_and_release_on_the_sqlite_calendar(sqlite_calendar):
    SqlServerCalendar.extend(days_ahead=35)
    day, hour = a_free_slot_ahead()
    assert calendar_tools.book_slot(day, hour, position="Python Dev") is True
    assert calendar_tools.book_slot(day, hour, position="Python Dev") is False   # taken: another candidate got it
    assert (day, hour, "Python Dev", 0) in calendar_tools.get_slots(day, "Python Dev")
    calendar_tools.release_slot(day, hour, position="Python Dev")
    assert (day, hour, "Python Dev", 1) in calendar_tools.get_slots(day, "Python Dev")


def test_a_test_on_a_course_date_never_changes_the_sqlite_calendar(sqlite_calendar):
    # as on SQL Server (bug 19): a booking on a day before today only reads the course's rows
    before = calendar_tools.get_slots(date(2024, 4, 4), "Python Dev")
    free = next(t for d, t, p, a in before if d == date(2024, 4, 4) and a)
    taken = next((t for d, t, p, a in before if d == date(2024, 4, 4) and not a), None)
    assert calendar_tools.book_slot(date(2024, 4, 4), free) is True
    if taken is not None:
        assert calendar_tools.book_slot(date(2024, 4, 4), taken) is False
    calendar_tools.release_slot(date(2024, 4, 4), free)
    assert calendar_tools.get_slots(date(2024, 4, 4), "Python Dev") == before


def test_bookings_stay_after_a_restart(sqlite_calendar):
    SqlServerCalendar.extend(days_ahead=35)
    day, hour = a_free_slot_ahead()
    calendar_tools.book_slot(day, hour, position="Python Dev")
    rows = len(calendar_tools.get_slots(date(2024, 1, 1), "Python Dev"))
    calendar_tools._created.clear()   # a new process opens the same file: nothing is created or added again
    assert (day, hour, "Python Dev", 0) in calendar_tools.get_slots(day, "Python Dev")
    assert len(calendar_tools.get_slots(date(2024, 1, 1), "Python Dev")) == rows


def test_warm_up_extends_the_sqlite_calendar_and_embeds_the_documents(sqlite_calendar, monkeypatch):
    built, loads = [], []
    monkeypatch.setattr(main, "build_store_if_empty", lambda: built.append(1))
    monkeypatch.setattr(main, "_agent", SimpleNamespace(exit_advisor=SimpleNamespace(load_model=lambda: loads.append(1)),
                                                        scheduling_advisor=SimpleNamespace(db=SqlServerCalendar())))
    main.warm_up()
    assert calendar_tools.last_dates()[DEFAULT_CODE] >= datetime.now().date() + timedelta(days=30)
    assert built == [1] and loads == [1]


def test_the_first_start_embeds_the_documents_once(tmp_path, monkeypatch):
    fake = DeterministicFakeEmbedding(size=16)
    monkeypatch.setattr(embedding, "chunks", lambda: {"company_0": ("Tech is in Haifa", {"job": ""})})
    build_store_if_empty(tmp_path, fake)   # a new server: the folder is empty
    store = embedding.open_store(tmp_path, fake)
    assert store.get()["ids"] == ["company_0"]
    # the next start leaves a collection that has chunks as it is (the offline step updates it)
    monkeypatch.setattr(embedding, "chunks", lambda: {"company_1": ("Tech has 120 employees", {"job": ""})})
    build_store_if_empty(tmp_path, fake)
    assert store.get()["ids"] == ["company_0"]


def test_the_app_never_imports_pyodbc_without_sql_server(tmp_path):
    # pyodbc needs unixODBC on Linux; the Main Agent imported it on its first line (book_slot)
    env = {**os.environ, "CALENDAR_DB": str(tmp_path / "tech.db")}
    env.pop("TECH_DB_CONNECTION_STRING", None)
    code = ("import sys, app.main; from app.tools import calendar_tools as c; "
            "print(c.SQLITE_FILE, 'pyodbc' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.split() == [str(tmp_path / "tech.db"), "False"]


def test_an_old_sqlite_is_replaced_by_pysqlite3(monkeypatch):
    # Debian 11 (Streamlit Community Cloud) has SQLite 3.34: Chroma needs 3.35, the calendar search unixepoch (3.38)
    fake = types.ModuleType("pysqlite3")
    fake.dbapi2 = types.ModuleType("pysqlite3.dbapi2")
    monkeypatch.setitem(sys.modules, "pysqlite3", fake)
    monkeypatch.setitem(sys.modules, "sqlite3", sqlite3)
    monkeypatch.setitem(sys.modules, "sqlite3.dbapi2", sqlite3.dbapi2)
    runpy.run_path(app.__file__)
    assert sys.modules["sqlite3"] is sqlite3   # a new SQLite: nothing changes
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 34, 1))
    runpy.run_path(app.__file__)
    assert sys.modules["sqlite3"] is fake and sys.modules["sqlite3.dbapi2"] is fake.dbapi2


def test_linux_gets_the_cpu_build_of_torch():
    # PyPI's torch for Linux brings the CUDA libraries (several GB); Windows keeps PyPI's
    lines = [line.split(" #")[0].strip() for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    torch = [Requirement(line) for line in lines if line.startswith("torch")]

    def chosen(**platform):
        env = {"sys_platform": "linux", "platform_machine": "x86_64", "python_version": "3.13", **platform}
        return [r for r in torch if r.marker is None or r.marker.evaluate(env)]

    for version in ("3.12", "3.13"):
        (req,) = chosen(python_version=version)
        assert req.url.startswith("https://download.pytorch.org/whl/cpu/") and "%2Bcpu" in req.url
        assert f"cp{version.replace('.', '')}" in req.url
    (windows,) = chosen(sys_platform="win32", python_version="3.12")
    assert windows.url is None and str(windows.specifier) == "==2.15.0"

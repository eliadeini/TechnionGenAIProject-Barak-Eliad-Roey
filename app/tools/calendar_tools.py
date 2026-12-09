"""SQL-backed calendar tools, used by the Scheduling Advisor and the Main Agent.

Talks to the `Tech` database defined in db_Tech.sql: a single dbo.Schedule
table (ScheduleID, date, time, position, available). Every job has its own
slots: position is the job's code (app/jobs.py). db_Tech.sql has 2024 slots
for four of them; the app adds the days ahead for every job
(SqlServerCalendar.extend in app/scheduling_advisor).
"""

import os
from datetime import date as date_type, time as time_type

import pyodbc

from app.jobs import DEFAULT_CODE

POSITION = DEFAULT_CODE   # the job of a conversation whose candidate named no other

# db_Tech.sql is T-SQL (SQL Server dialect), so this connects via pyodbc.
# Defaults to a local SQL Server Express LocalDB instance (Windows
# Authentication) -- override with TECH_DB_CONNECTION_STRING in .env if
# the DB lives elsewhere. TODO: move this into app.config once it exists.
CONNECTION_STRING = os.environ.get(
    "TECH_DB_CONNECTION_STRING",
    r"DRIVER={ODBC Driver 17 for SQL Server};"
    r"SERVER=(localdb)\MSSQLLocalDB;DATABASE=Tech;Trusted_Connection=yes;",
)


def _get_connection():
    return pyodbc.connect(CONNECTION_STRING)


def get_slots(first_day: date_type, position: str = POSITION):
    """All the slots of `position` from `first_day` on, booked or free, as
    (date, time, position, available) rows. The Scheduling Advisor searches
    a copy of them (SqlServerCalendar in app/scheduling_advisor)."""
    with _get_connection() as conn:
        return conn.cursor().execute(
            "SELECT [date], [time], position, available FROM dbo.Schedule "
            "WHERE position = ? AND [date] >= ?",
            position, first_day,
        ).fetchall()


def last_dates():
    """position -> the last date of its slots in dbo.Schedule. A position without slots is not in it."""
    with _get_connection() as conn:
        return dict(conn.cursor().execute(
            "SELECT position, MAX([date]) FROM dbo.Schedule GROUP BY position").fetchall())


def add_slots(rows) -> int:
    """Insert (date, time, position, available) rows into dbo.Schedule.
    Used by SqlServerCalendar.extend (app/scheduling_advisor). Returns the rows added."""
    with _get_connection() as conn:
        cursor = conn.cursor()
        cursor.fast_executemany = True
        cursor.executemany(
            "INSERT INTO dbo.Schedule ([date], [time], position, available) VALUES (?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    return len(rows)


def is_course_data(slot_date: date_type) -> bool:
    """A day before today: db_Tech.sql's 2024 rows (the course's data). A real conversation only books from now on, so
    such a booking comes from a test with a course date in the sidebar, and it must not change the course's data
    (bug report, bug 19: a test of 2024 marked 2024 slots as taken in dbo.Schedule)."""
    return slot_date < date_type.today()


def book_slot(slot_date: date_type, slot_time: time_type, position: str = POSITION) -> bool:
    """Mark the given (date, time) slot of `position` as booked (available=0).

    This is the Main Agent's responsibility, not the Scheduling Advisor's --
    per the spec, the Advisor only proposes/validates slots, while the Main
    Agent "proceeds to schedule... confirming date and time".

    Returns True if a matching available slot was found and booked, False if
    it was already taken (e.g. a race with another candidate) or doesn't
    exist. A slot of the course's data (is_course_data) is only read: True if
    it is free, and it stays free in dbo.Schedule; the booking lives in the
    app's memory only.
    """
    with _get_connection() as conn:
        cursor = conn.cursor()
        if is_course_data(slot_date):
            row = cursor.execute(
                "SELECT available FROM dbo.Schedule WHERE position = ? AND [date] = ? AND [time] = ?",
                position, slot_date, slot_time,
            ).fetchone()
            return bool(row and row[0])
        cursor.execute(
            "UPDATE dbo.Schedule SET available = 0 "
            "WHERE position = ? AND [date] = ? AND [time] = ? AND available = 1",
            position, slot_date, slot_time,
        )
        conn.commit()
        return cursor.rowcount > 0


def release_slot(slot_date: date_type, slot_time: time_type, position: str = POSITION) -> None:
    """Mark the given (date, time) slot of `position` as free again (available=1).

    Called by the Main Agent when a candidate who already booked moves the
    interview to another slot: the old slot goes back to the calendar. A slot
    of the course's data was never written (book_slot), so nothing changes.
    """
    if is_course_data(slot_date):
        return
    with _get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE dbo.Schedule SET available = 1 "
            "WHERE position = ? AND [date] = ? AND [time] = ?",
            position, slot_date, slot_time,
        )
        conn.commit()

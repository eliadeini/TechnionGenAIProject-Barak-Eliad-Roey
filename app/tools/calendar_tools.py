"""SQL-backed calendar tools, used by the Scheduling Advisor and the Main Agent.

Talks to the `Tech` database defined in db_Tech.sql: a single dbo.Schedule
table (ScheduleID, date, time, position, available). This project only
schedules interviews for the "Python Dev" position.
"""

import os
from datetime import date as date_type, time as time_type

import pyodbc

POSITION = "Python Dev"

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


def get_next_three_dates(after: date_type):
    """Return the next 3 available (date, time) slots for POSITION, strictly
    after `after`.

    TODO:
        SELECT TOP 3 [date], [time] FROM dbo.Schedule
        WHERE position = ? AND available = 1
          AND ([date] > ? OR ([date] = ? AND [time] > ?))
        ORDER BY [date], [time]
    """
    raise NotImplementedError


def book_slot(slot_date: date_type, slot_time: time_type) -> bool:
    """Mark the given (date, time) slot for POSITION as booked (available=0).

    This is the Main Agent's responsibility, not the Scheduling Advisor's --
    per the spec, the Advisor only proposes/validates slots, while the Main
    Agent "proceeds to schedule... confirming date and time".

    Returns True if a matching available slot was found and booked, False if
    it was already taken (e.g. a race with another candidate) or doesn't
    exist.
    """
    with _get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE dbo.Schedule SET available = 0 "
            "WHERE position = ? AND [date] = ? AND [time] = ? AND available = 1",
            POSITION, slot_date, slot_time,
        )
        conn.commit()
        return cursor.rowcount > 0

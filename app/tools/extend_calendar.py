"""Adds days to the calendar in SQL Server (dbo.Schedule), once, on purpose. Run from the project root:
    python -m app.tools.extend_calendar          up to a year from today
    python -m app.tools.extend_calendar 90       up to 90 days from today

db_Tech.sql holds the days of 2024 only, so a conversation of today would find no free slot. This adds the days after
the end of the table (today at the earliest), by the rules of db_Tech.sql, up to the given day. It only inserts rows:
the 2024 rows and every booking stay as they are. To undo it:
    DELETE FROM dbo.Schedule WHERE [date] > '2024-12-31'
The app does the same on every start (app.main.warm_up), but only up to the days its search covers (DAYS_AHEAD of
app/scheduling_advisor). Run this script for more days."""
import sys

# imports app.advisors_common, which loads .env (TECH_DB_CONNECTION_STRING) before calendar_tools reads it
from app.scheduling_advisor.scheduling_advisor import SqlServerCalendar

if __name__ == "__main__":
    days_ahead = int(sys.argv[1]) if len(sys.argv) > 1 else 365
    print(f"{SqlServerCalendar.extend(days_ahead)} rows added to dbo.Schedule")

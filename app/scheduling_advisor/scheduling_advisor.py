"""Scheduling Advisor: is it time to offer an interview, and which slots of dbo.Schedule (db_Tech.sql) are free.
The model only translates the conversation into the arguments of sched or dont_sched; it never sees the calendar.
One SQL query searches and validates (a free slot is the nearest slot to itself), and its result is the answer
(return_direct=True), so one call to the model is enough. Everything is per job: the conversation's job (app/jobs.py)
gives the prompts their skill and technologies, and the calendar its position.
Until the candidate said that they worked with the job's main skill or technologies, one more call comes before it:
a yes/no question (advise). Its yes decides whether the candidate qualifies: after it, "not qualified" becomes an
offer of times. What they built is not asked: the interview covers it."""
import re
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, Optional

import numpy as np
import pandas as pd
from langchain_core.tools import tool
from sqlalchemy import bindparam, create_engine, inspect, text
from sqlalchemy.pool import StaticPool

from app import schemas
from app.advisors_common import AdvisorAgent, chat_model, format_history
from app.jobs import DEFAULT_JOB, JOBS, Job, fill

COURSE_POSITIONS = ["Python Dev", "Sql Dev", "Analyst", "ML"]   # the positions of db_Tech.sql


class SchedulingAdvisorResult(schemas.SchedulingAdvisorResult):
    """reply_text = the proposed slots as text. confirmed (with confirmed_date and confirmed_time) = the candidate
    agreed to a slot that is free: the Main Agent books it (book_slot of app/tools/calendar_tools.py)."""

    reply_text: str = ""
    confirmed: bool = False
    decision: str = "No answer"          # Sched / Don't Sched; "No answer" = the Advisor failed
    status: Optional[str] = None         # offer, not available, agreed, no free slots / too early, not qualified, implausible, open question, wants to stop
    reason: Optional[str] = None
    proposed_slots: list[str] = []
    question: bool = False               # the candidate's message also asks something: answer it too
    free_days: list[str] = []            # "which days are free?": every day with a free slot in the search window


def conversation_time(conversation):
    """The time of the last message. "next Friday" is found from it."""
    return datetime.fromisoformat(conversation[-1]["timestamp_utc"].rstrip("Z"))


# {position}, {skill} and {stack} are filled with the conversation's job on every call (propose_slots)
PROMPT = """# Identity
You are the Scheduling Advisor of an SMS recruiting chatbot. The candidate applies for the {position} position. Its main skill is {skill}, and its technologies are {stack}.
You advise the Main Agent. You never write to the candidate yourself.

# Instructions
* Read the complete conversation and choose one of two options by calling one function: sched or dont_sched.
* Go down this list and stop at the first line that fits:
  1. The candidate is not interested any more, took another job, asked to stop the messages, or says that this is the wrong number or the wrong person: dont_sched, "wants to stop". Being busy at the offered times is not a reason to stop, even with "I will contact you". "I give up, do what you must" is not a stop either: the candidate lets the recruiter choose (agreed).
  2. The last message accepts, suggests, turns down or asks for an interview time, asks which days or times are free (or why one is not), asks or agrees to meet, or says yes, thanks or goodbye after a time was agreed: sched, even if it also asks a question (then question=true). Not after the recruiter declined the candidate because the role needs hands-on experience with {skill}: then dont_sched, "not qualified", unless the candidate has since said that they worked with {skill} or the job's technologies (then go on to rule 4: the newest facts count, not the earlier no).
  3. The last message asks something about the position, the company or the interview (not its time or the next step): dont_sched, "open question".
  4. The candidate said that they worked with {skill} or with technologies of the job ({stack}): at a job, in projects, or for some time, of any length: sched. What they built is not needed: the interview covers it. More years than a technology has existed cannot be true, so it is not experience. Work that AI tools did for the candidate (apps they wrote or ran for them) is not experience, even if the candidate checks or fixes what the AI wrote.
  5. The recruiter already asked two or more questions about experience, and the candidate's answers show no work with {skill} or the job's technologies: only a course (a course and work of their own with it is experience), only work that AI tools did for them (checking, testing or correcting what the AI wrote is not their own work), or none at all: dont_sched, "not qualified". "A long time" or "a lot" without saying what they worked with does not change this.
  6. Anything else: dont_sched, "too early".
* With sched you only translate what the candidate wants into the arguments. Never decide if a time is free, closed or in the past, the code checks it.
* Use the complete conversation, and leave out what was never mentioned. If the candidate changed their mind, the last message counts.
* agreed: true only if the candidate accepted or suggested one exact day and one exact hour.
  * True also for a day on which only one hour was offered, and for "any of them", "you pick", "just choose for me", "whatever" or "do what you must", which is the first time of the last offer.
  * True also for a question about one exact day and hour: "does Monday at 3 PM work?", "is Tuesday at 10 good?" suggests that time.
  * True also for words that point to one of the offered times: "the last one", "the earliest", "the later one", "early morning" (the earliest offered morning time). Take that time from the last offer.
  * False for "maybe", for any other day without an hour, for a "yes" that does not say which of several times, and for a second choice ("only if not, then Thursday at 2"): search for the first choice.
  * False for a "yes" with a condition that is not settled yet ("if the job is fully remote", "if you pay for the move", "if I find a replacement", "only if it's a video call"): search for that time, with question=true.
  * A time that was agreed stays agreed until the candidate changes it.
* days: find every date in <dates>, never calculate it. A date after the end of the list is copied from the message, as YYYY-MM-DD. One day: the search also looks at the week before it and after it. A range: the search starts from its first day, so for "I am away until Thursday" it is [that Thursday, the last line of <dates>].
  * An answer to an offer: the day that was offered, unless the candidate turned it down.
  * A week day, alone or with "this": the first such day after today. "In three days": the third line after today.
  * "next" with a week day: that day in the lines of next week.
  * "next week": [the first line of next week, the last line of next week].
  * Two separate days, "Tuesday or Thursday": [the earlier date, the later date], and the days between them are refused.
* hours: "morning" is ["09:00", "11:00"], "afternoon" is ["12:00", "17:00"]. "After 3 PM" starts at this hour, ["15:00", "17:00"], and "until noon" ends at it, ["09:00", "12:00"]. An hour without AM or PM is between 9 AM and 5 PM, so "at 3" is ["15:00"].
* refused: what the candidate turned down in the whole conversation. A time that was offered and not answered is not refused. A day they cannot do ("not on Tuesday", "I don't have calls on Thursday") is refused as a whole day, YYYY-MM-DD, not only its offered times.
* latest: true for "as late as possible" or "the latest you have", with the day that was offered (the calendar finds the latest free hour). Never guess the latest hour yourself.
* The soonest free time ("as soon as possible", "the earliest you have", "the earliest there is", "the earliest time this week"): no hours, because an hour searches for the times near it; days only if the candidate named a day or a range. The calendar finds the earliest free times. "The earliest" and "early morning" about the last offer are one of its times (agreed, above).
* free_days: true for "which days are free?", "when do you have room?" or "why are you not free at the end of the year?": the calendar lists the free days. True also when the candidate asks it again or says it was not answered ("I asked which days...", "you are dodging the question").

# Examples
In all the examples now is Monday 2024-05-06 10:00.

<conversation id="example-1">
Recruiter: How many years have you worked with {skill}?
Candidate: Five, mostly backend.
</conversation>
<assistant_response id="example-1">
sched(reason="Relevant experience, no time was mentioned", agreed=false)
</assistant_response>

<conversation id="example-1b">
Candidate: Hi, I'd like to apply. I have worked with {stack} for 4 years.
</conversation>
<assistant_response id="example-1b">
sched(reason="Worked with the job's technologies, no time was mentioned", agreed=false)
</assistant_response>

<conversation id="example-2">
Recruiter: Could you meet on Tuesday, May 7 at 10 AM, or Wednesday, May 8 at 9 AM or 4 PM?
Candidate: The last one is perfect. How long will it take?
</conversation>
<assistant_response id="example-2">
sched(reason="Accepted Wednesday at 4 PM, and asks how long it takes", agreed=true, days=["2024-05-08"], hours=["16:00"], question=true)
</assistant_response>

<conversation id="example-2b">
Recruiter: Could you meet on Tuesday, May 7 at 10 AM, or Wednesday, May 8 at 9 AM or 4 PM?
Candidate: Just pick one for me.
Recruiter: Which works best for you: Tuesday, May 7 at 10 AM, or Wednesday, May 8 at 9 AM or 4 PM?
Candidate: early morning
</conversation>
<assistant_response id="example-2b">
sched(reason="Early morning is the earliest offered morning time, Wednesday at 9 AM", agreed=true, days=["2024-05-08"], hours=["09:00"])
</assistant_response>

<conversation id="example-2c">
Recruiter: Could you meet on Wednesday, May 8 at 4 PM, or Thursday, May 9 at 12 PM?
Candidate: Is there anything earlier? The earliest you have
</conversation>
<assistant_response id="example-2c">
sched(reason="Asks for the earliest free time, on any day", agreed=false)
</assistant_response>

<conversation id="example-3">
Recruiter: Could you meet on Tuesday, May 7 at 10 AM, or Wednesday, May 8 at 9 AM or 4 PM?
Candidate: Not on Tuesday, and I work until noon. Maybe next Thursday?
</conversation>
<assistant_response id="example-3">
sched(reason="Suggested next Thursday after noon", agreed=false, days=["2024-05-16"], hours=["12:00", "17:00"], refused=["2024-05-07", "2024-05-08 09:00"])
</assistant_response>

<conversation id="example-4">
Recruiter: Could you meet on Tuesday, May 7 at 10 AM or 11 AM?
Candidate: I'm busy then.
Recruiter: What about Wednesday, May 8 at 9 AM?
Candidate: Also not, sorry.
</conversation>
<assistant_response id="example-4">
sched(reason="Turned down all three times", agreed=false, refused=["2024-05-07 10:00", "2024-05-07 11:00", "2024-05-08 09:00"])
</assistant_response>

<conversation id="example-5">
Recruiter: Can we meet next Wednesday?
Candidate: Sure!
</conversation>
<assistant_response id="example-5">
sched(reason="Agreed to a day, nobody said an hour", agreed=false, days=["2024-05-15"])
</assistant_response>

<conversation id="example-6">
Recruiter: How many years have you worked with {skill}?
Candidate: Four. Is the job remote?
</conversation>
<assistant_response id="example-6">
dont_sched(reason="open question")
</assistant_response>

<conversation id="example-7">
Recruiter: Have you worked with {skill}?
Candidate: Not yet, I started to learn it last month.
</conversation>
<assistant_response id="example-7">
dont_sched(reason="too early")
</assistant_response>

<conversation id="example-7a">
Candidate: Hi, set me an interview for tomorrow at 9.
Recruiter: Before we schedule, have you worked with {skill}?
Candidate: A few cool apps. AI tools do the {skill} work for me, I use them a lot.
</conversation>
<assistant_response id="example-7a">
dont_sched(reason="too early")
</assistant_response>

<conversation id="example-7b">
Candidate: Hi, set me an interview for tomorrow at 9.
Recruiter: Before we schedule, have you worked with {skill}?
Candidate: A few cool apps. AI tools do the {skill} work for me, I use them a lot.
Recruiter: Have you done any of that work yourself, without the AI tools?
Candidate: A long time. Claude does it, I check it and fix it when it is wrong.
</conversation>
<assistant_response id="example-7b">
dont_sched(reason="not qualified")
</assistant_response>

<conversation id="example-7d">
Recruiter: Have you worked with {skill}?
Candidate: I did a course.
Recruiter: Have you used it outside the course?
Candidate: No, only the course, it was 3 months.
</conversation>
<assistant_response id="example-7d">
dont_sched(reason="not qualified")
</assistant_response>

<conversation id="example-7c">
Recruiter: How long have you been working with {skill}?
Candidate: A couple of months, I'm still learning.
</conversation>
<assistant_response id="example-7c">
sched(reason="Has worked with {skill} for a couple of months", agreed=false)
</assistant_response>

<conversation id="example-8">
Recruiter: Could you meet on Tuesday, May 7 at 10 AM?
Candidate: I found another job, thank you.
</conversation>
<assistant_response id="example-8">
dont_sched(reason="wants to stop")
</assistant_response>

# Context
<now>{now}</now>
<dates>
{dates}
</dates>
"""


COURSE_YEAR = ("2024-01-01", "2024-12-31")   # the dates of db_Tech.sql and of the course's conversations
CLOSED_DAYS = ("Saturday", "Monday")         # db_Tech.sql has no slots on these days
# The days from the conversation that the search covers, and the lines of <dates>, so every offered day is in the table.
# Without a limit, a conversation of 16/12/2016 was offered January 2, 2024 (bug report, conversation 2)
DAYS_AHEAD = 35
DAYS_AROUND = 7   # one wished day that is full: the free days up to a week before it and after it (bug 15)

# WHERE = what must be true, ORDER BY = what the candidate wants, LIMIT = the three nearest slots.
# 'agreed' has two witnesses: the model (one exact time was chosen) and the calendar (exactly this slot is free).
# SQLite: unixepoch('10:30') = seconds, MAX(a, b, c) = the largest value (GREATEST in SQL Server)
FREE = """
    WITH free AS (
        SELECT date, time, date || ' ' || time AS slot,
               MAX(0, unixepoch(:first_hour) - unixepoch(time), unixepoch(time) - unixepoch(:last_hour)) AS seconds_away,
               MAX(0, julianday(:first_day) - julianday(date), julianday(date) - julianday(:last_day)) AS days_away
        FROM   Schedule
        WHERE  position = :position AND date BETWEEN :lowest AND :highest
        AND    (available = 1 OR date || ' ' || time = :booked)   -- a slot that this candidate already booked is still theirs
    )"""
SEARCH = text(FREE + """
    SELECT   slot,
             CASE WHEN :agreed AND slot = :wish                                    THEN 'agreed'
                  WHEN date BETWEEN :first_day AND :last_day AND seconds_away = 0  THEN 'offer'
                  ELSE 'not available' END AS status
    FROM     free
    WHERE    slot > :now AND slot NOT IN :refused AND date NOT IN :refused
    ORDER BY seconds_away > 0 AND :first_hour < :last_hour,   -- a range of hours is a limit ("only after 3 PM")
             days_away,                                       -- all the days of the wish are equally near
             CASE WHEN :latest THEN -unixepoch(time)          -- "as late as possible": the latest hours first
                  ELSE seconds_away END,                      -- one hour is a wish, so the hours near it come first
             slot
    LIMIT    3
""").bindparams(bindparam("refused", expanding=True))   # expanding: NOT IN gets every value of the list

# The days with a free slot in the same window, for "which days are free?" (bug report, conversation 5)
FREE_DAYS = text(FREE + """
    SELECT   DISTINCT date
    FROM     free
    WHERE    slot > :now AND slot NOT IN :refused AND date NOT IN :refused
    ORDER BY date
""").bindparams(bindparam("refused", expanding=True))

class ScheduleDB:
    """A SQLite copy of the Schedule table of db_Tech.sql. The tests and the notebook keep their calendar here;
    SqlServerCalendar runs SEARCH on one in memory."""

    def __init__(self, db_file=None, frame=None):
        """db_file=None: in memory. frame: the rows to search (date, time, position, available)."""
        self.engine = (create_engine(f"sqlite:///{db_file}") if db_file else
                       create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}))
        if frame is not None:
            frame.to_sql("Schedule", con=self.engine, if_exists="replace", index_label="ScheduleID")
        elif not inspect(self.engine).has_table("Schedule"):
            self.create()

    def create(self, ranges=(COURSE_YEAR,)):
        """The slots of every (first day, last day) in ranges, such as COURSE_YEAR and a year from today."""
        df = pd.concat([self.slots(first, last) for first, last in ranges])
        df = df.drop_duplicates(["date", "time", "position"]).reset_index(drop=True)
        df.to_sql("Schedule", con=self.engine, if_exists="replace", index_label="ScheduleID")
        return len(df)

    @staticmethod
    def slots(first_day, last_day, positions=COURSE_POSITIONS):
        """The rule of db_Tech.sql: every open day x 09:00-17:00 x its four positions (or `positions`), about half of
        them free. The same seed for every range: the same calendar on every computer, and the 2024 slots never change."""
        dates = pd.DataFrame({"date": pd.date_range(first_day, last_day)})
        dates = dates[~dates["date"].dt.day_name().isin(CLOSED_DAYS)]
        times = pd.DataFrame({"time": [f"{hour:02}:00" for hour in range(9, 18)]})
        positions = pd.DataFrame({"position": list(positions)})
        df = dates.merge(times, how="cross").merge(positions, how="cross")
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")
        rng = np.random.default_rng(42)
        random_numbers = rng.integers(0, 100, len(df)) + rng.integers(0, 100, len(df))
        df["available"] = (random_numbers / 200 >= 0.5).astype(int)
        return df

    def get_next_three_dates(self, now, days, hours, refused=(), agreed=False, booked=None, latest=False,
                             position=DEFAULT_JOB.code):
        """The three free slots of `position` nearest to the wish. days and hours: [one value] or [first, last].
        latest: the latest free hours first ("as late as possible")."""
        # one day + one hour = '2024-04-05 10:00', exactly like a slot; a range is longer, so it is never agreed
        wish = " ".join([*days, *hours])
        if agreed and len(days) == 1:   # the day and the time the candidate agreed to are no longer refused
            refused = [r for r in refused if r not in [days[0], wish]]
        params = {**search_window(now, days, position), "agreed": agreed, "wish": wish, "refused": list(refused),
                  "booked": booked, "first_hour": hours[0], "last_hour": hours[-1], "latest": latest}
        return pd.read_sql(SEARCH, con=self.engine, params=params)

    def free_days(self, now, days, refused=(), booked=None, position=DEFAULT_JOB.code):
        """The days (YYYY-MM-DD) with a free slot of `position` in the window of the wish, at any hour."""
        params = {**search_window(now, days, position), "refused": list(refused), "booked": booked,
                  "first_hour": "09:00", "last_hour": "17:00"}
        return pd.read_sql(FREE_DAYS, con=self.engine, params=params)["date"].tolist()


class SqlServerCalendar:
    """The calendar the Main Agent books in: dbo.Schedule on SQL Server, through the connection of
    app/tools/calendar_tools.py (TECH_DB_CONNECTION_STRING). app.main.warm_up() calls extend() once when the app
    starts."""

    @staticmethod
    def extend(days_ahead=DAYS_AHEAD, positions=tuple(JOBS)):
        """db_Tech.sql holds 2024 only, and four of the jobs, so a conversation of today would find no slot. For every
        job whose slots end before days_ahead days from today, ScheduleDB.slots adds the days after their end (from
        today at the earliest) up to that day. Existing rows and their bookings stay as they are. Returns the rows
        added. The default covers every day the search looks at (DAYS_AHEAD from the conversation)."""
        from app.tools import calendar_tools   # pyodbc: only the app needs it, the tests do not
        today = datetime.now().date()
        end = today + timedelta(days=days_ahead)
        last = calendar_tools.last_dates()
        starts = {}   # the first day to add -> the jobs that start on it (the four of db_Tech.sql together, as before)
        for position in positions:
            first = max(today, last[position] + timedelta(days=1)) if position in last else today
            if first <= end:
                starts.setdefault(first, []).append(position)
        rows = [(datetime.strptime(d, "%Y-%m-%d").date(), datetime.strptime(t, "%H:%M").time(), p, int(a))
                for first, group in starts.items()
                for d, t, p, a in ScheduleDB.slots(f"{first}", f"{end}", group).itertuples(index=False)]
        return calendar_tools.add_slots(rows) if rows else 0

    def get_next_three_dates(self, now, days, hours, refused=(), agreed=False, booked=None, latest=False,
                             position=DEFAULT_JOB.code):
        """Reads the slots of `position` from the day of the conversation on, and runs SEARCH on a copy in memory."""
        return self._on_a_copy(now, position, lambda copy: copy.get_next_three_dates(
            now, days, hours, refused, agreed, booked, latest, position))

    def free_days(self, now, days, refused=(), booked=None, position=DEFAULT_JOB.code):
        return self._on_a_copy(now, position, lambda copy: copy.free_days(now, days, refused, booked, position))

    @staticmethod
    def _on_a_copy(now, position, query):
        from app.tools import calendar_tools
        rows = calendar_tools.get_slots(now[:10], position)
        copy = ScheduleDB(frame=pd.DataFrame([(f"{d:%Y-%m-%d}", f"{t:%H:%M}", p, int(a)) for d, t, p, a in rows],
                                             columns=["date", "time", "position", "available"]))
        try:
            return query(copy)
        finally:
            copy.engine.dispose()


def search_window(now, days, position=DEFAULT_JOB.code):
    """The parameters for FREE, in the slots of `position` (the job's code). The days: the wish (one value is a range
    with the same two ends), and the days the search covers: DAYS_AHEAD from the conversation, and a wish after them.
    A range of days is a limit ("next week", "from Thursday on"); one day that is full also gets the days up to
    DAYS_AROUND before and after it."""
    def shift(day, n):
        try:
            return f"{datetime.strptime(day, '%Y-%m-%d') + timedelta(days=n):%Y-%m-%d}"
        except ValueError:   # not a date ("next Friday"): nothing is found
            return day
    first, last = days[0], days[-1]
    around = DAYS_AROUND if first == last else 0
    lowest = shift(first, -around)
    if first != now[:10]:
        # the days around a wish start tomorrow, like a search with no wish (find_slots); today only when the candidate
        # asks for today. "Friday at 15:30?" got Thursday, today, and "the earliest this week" then got Friday (Roey's
        # report of 10.12)
        lowest = max(lowest, shift(now[:10], 1))
    return {"position": position, "now": now, "first_day": first, "last_day": last,
            "lowest": lowest, "highest": max(shift(last, around), shift(now[:10], DAYS_AHEAD - 1))}


def list_dates(now):
    """The next five weeks as text, so the model looks a date up instead of calculating it"""
    sunday = now - timedelta(days=(now.weekday() + 1) % 7)   # the first day of this week
    lines = []
    for i in range(DAYS_AHEAD):
        day = now + timedelta(days=i)
        week = (day - sunday).days // 7
        note = ["this week", "next week"][week] if week < 2 else f"in {week} weeks"
        if i < 2:
            note = ["today", "tomorrow"][i] + ", " + note
        lines.append(f"{day:%A %Y-%m-%d} ({note})")
    return "\n".join(lines)


def day_text(day, now=None):
    """'2024-04-04' -> 'Thursday, April 4', with the year when it is not the year of the conversation (now)"""
    d = datetime.strptime(day[:10], "%Y-%m-%d")
    return f"{d:%A, %B} {d.day}" + (f", {d.year}" if now is not None and d.year != now.year else "")


def slots_text(slots, now=None):
    """['2024-04-04 10:00', '2024-04-04 14:25'] -> 'Thursday, April 4 at 10 AM or 2:25 PM'. now: the time of the
    conversation; a slot of another year gets its year ("Tuesday, January 2, 2024" was read as this January).
    The minutes stay when they are not :00: "%I %p" wrote 14:25 as "2 PM", and the SMS confirmed the wrong time."""
    days = {}
    for slot in sorted(slots):
        d = datetime.strptime(slot, "%Y-%m-%d %H:%M")
        days.setdefault(day_text(slot, now), []).append(f"{d:%I:%M %p}".lstrip("0").replace(":00 ", " "))
    parts = []
    for day, hours in days.items():
        if len(hours) > 2:
            hours = [", ".join(hours[:-1]), hours[-1]]   # 9 AM, 10 AM or 2 PM
        parts.append(f'{day} at {" or ".join(hours)}')
    return ", or ".join(parts)


# The texts below have {position}, {skill} and {stack}: fill(text, job) gives them the conversation's job.
# Without it, the Main Agent read "Don't Sched" as "the time is taken" and told the candidate that no time is free.
# Only whether they worked with it: "what did you build, and for how long?" asked again and again, and the candidate
# who answered it with "5 years of Semgrep and OWASP ZAP" for an application security job got it again
TOO_EARLY = (
    "Not the time to offer interview times yet: the candidate has not said that they worked with {skill} or with the "
    "job's technologies ({stack}). Ask one short question: have they worked with {skill}? Never ask what they built "
    "or for how long: the interview covers that. The calendar was not checked, so never say that a time is taken or "
    "that no time is free.")
# After the first SMS the question may have been asked already: "Have you worked with Python?", "barely", and the Main
# Agent sent "Have you worked with Python?" again, word for word (a report of 10.12). A sentence added to TOO_EARLY
# lost to its "Ask ... have they worked with {skill}?": a text of its own, with another question
TOO_EARLY_AGAIN = (
    "Not the time to offer interview times yet: the candidate's answers do not say yet that they worked with {skill} "
    "or with the job's technologies ({stack}). Do not ask again whether they worked with {skill}, in any words. Ask "
    "one short, different question: where have they used {skill} themselves: at a job, in projects or on their own? "
    "If the recruiter asked that already and the candidate wrote about something else, never send the same SMS again: "
    "say that the interview times come right after this answer, and ask it in other words. "
    "Never ask what they built or for how long: the interview covers that. The calendar was not checked, so never say "
    "that a time is taken or that no time is free.")

# No work of their own with the main skill or the job's technologies after two questions about experience: the Main
# Agent declines and ends the conversation. The real reason only: with "the job asks for 3+ years" here, a candidate
# with 2 years of their own code was told "3 years", and one who claimed 60 years was told "you need 3" (bug report,
# conversations 1 and 3)
NOT_QUALIFIED = (
    "The candidate has not worked with {skill} or the job's technologies: only a course, work that AI tools did for "
    "them, or none at all. Thank them politely, say that the role needs hands-on experience with {skill}, and end the "
    "conversation. Never give a number of years as the reason: years are not the reason. Do not offer interview times.")

# More years with a technology than it has existed: a question, not a no ("60 years", conversation 3 of the bug report)
IMPLAUSIBLE = (
    "The candidate claims more years with {skill} or a technology of the job than is possible: more years than it has "
    "existed. This is the only problem: say so politely and ask how many years they have really worked with it. Do not "
    "decline them, and do not offer interview times until they answer.")

# A number of years that no technology of a job could be too new for: 30 or more, in digits or in words, English or
# Hebrew. The model's "impossible" counts only with one: it said so to ordinary experience ("4 years of Python", "a demo
# that does prescriptions inventory"), and the candidate got a question instead of times (bug report of 10.12, section 3)
MANY_YEARS = re.compile(r"\b(?:[3-9]\d|[1-9]\d\d)\b[^.!?\n]{0,30}?(?:years?|yrs?|שנ)"
                        r"|\b(?:thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)\b"
                        r"|שלושים|ארבעים|חמישים|שישים|שבעים|שמונים|תשעים|מאה", re.IGNORECASE)

# The candidate's experience, in the whole conversation (a first SMS is a conversation of one message).
# The team's policy: this system schedules interviews, it does not screen hard. When in doubt, yes: the recruiters
# decide at the interview. Work the candidate described in answer to the question about the skill is experience with
# it, and so is a library or a framework of the skill (bug report of 10.12, section 7, without its stricter half: "a
# general technology alone" and "only running what others wrote" were no)
EXPERIENCE_QUESTION = """Has the candidate in the conversation below said that they worked with {skill} or with technologies of the job ({stack})? Answer with one word: yes, no or impossible.
yes: they worked with {skill}, with one of the job's technologies, or with a technology that belongs to {skill} or to its field (a library, a framework or a tool of it): at a job, in projects, or for some time, of any length. What they built does not matter.
Work they did themselves, described in answer to the recruiter's question about {skill}, is work with {skill}: "How have you used {skill}?" "I wrote the validators for our ticket batches".
"4 years of {skill}", "I worked with {skill} at my last job", "I have experience with {skill}", "Five, mostly backend" (an answer about {skill}),
"a couple of months, I'm still learning", "a little" or "barely" (an answer to the question about {skill}), "I did a course and used it myself too" and then "2 years".
no: none of them: a time or an interview request alone, a greeting, an insult, a course alone, a claim with no facts ("I am pro",
"I know everything about {skill}", "I have experience in everything for 20 years"), or work that AI tools did for them.
When in doubt, yes: if what they said may be work with {skill} or the job's technologies, even a little, unclear or close to it, the answer is yes. The system schedules interviews, and the recruiters decide at the interview.
impossible: their latest claim is more years with one of them than it has existed, which cannot be true. "60 years of {skill}".
A correction to a possible number ("ok, I have only 10 years") is yes.

<conversation>
{conversation}
</conversation>"""

# 'agreed' gets a third witness: the candidate's own words. The model said agreed to "December 32 at 14:20" and the
# calendar had the slot it chose free, so December 5 at 09:20 was booked; and a "yes" with a condition ("if the job is
# fully remote") was booked before anyone answered it (Codex review, bugs 3 and 2).
# A last message that picks a time without an hour ("the second option please", "you pick", "on Friday") gets this
# question and its one word
AGREEMENT_PICK_QUESTION = """A recruiting chatbot is about to book this interview time for the candidate: {slot}. The time of the conversation: {now}.
Does the candidate's last message agree to exactly this day and hour? Answer with one word: yes, condition or other.
yes: it accepts or asks for this time: by its day and hour ("Thursday at 10 works", "does Monday at 3 PM work?", "tomorrow at 9"), by choosing it from the recruiter's last offer ("the first one", "the earliest"), by a "yes" to the recruiter's question about this one time, or by letting the recruiter choose ("you pick", "any of them", "do what you must"). A question in the same message ("how long is it?") does not change this.
condition: it agrees only if something is true or happens first, and the conversation has not settled it: "if the job is fully remote", "if you pay for the move", "if I find a replacement", "only if it's a video call".
other: the day or the hour it names is not this time, or its date does not exist ("December 32", "February 30", "25:00").

<conversation>
{conversation}
</conversation>"""

# A last message that writes an hour: the model writes the day and hour it accepts, found in <dates>, and the code
# compares them with the slot. Its one word said "other" to "tomorrow at 9:05", "Wednesday 08:35" and "Friday at 10:10
# fits after all", which the candidate wrote themselves (bug report of 10.12, section 4). Its date rules are PROMPT's,
# so the two models read "Tuesday" after an offer of "next Tuesday" as the same day
AGREEMENT_QUESTION = """A recruiting chatbot is about to book this interview time for the candidate: {slot}. The time of the conversation: {now}.
Does the candidate's last message agree to exactly this day and hour?
First write one line: "named: " and the day and hour that the last message accepts, asks for or chooses, as YYYY-MM-DD HH:MM, or "named: none" if it accepts no time (it turns the time down, or names no hour).
Find the date in <dates>, never calculate it. An answer to an offer: the day that was offered. "Tomorrow": the line of tomorrow. A week day, alone or with "this": the first such day after today. "next" with a week day: that day in the lines of next week. A date after the end of the list is copied from the message, as YYYY-MM-DD, even if it does not exist.
Then write one more line with one word: yes, condition, no or other.
yes: it accepts or asks for this time ("Thursday at 10 works", "does Monday at 3 PM work?", "tomorrow at 9"). A question in the same message ("how long is it?") does not change this.
condition: it agrees only if something is true or happens first, and the conversation has not settled it: "if the job is fully remote", "if you pay for the move", "if I find a replacement", "only if it's a video call".
no: it turns this time down, or says that the candidate cannot come then ("I can't do Thursday at 9").
other: the day or the hour it names is not this time, or its date does not exist ("December 32", "February 30", "25:00").

<dates>
{dates}
</dates>

<conversation>
{conversation}
</conversation>"""

# The last message writes an hour: "9:05", "3 PM", "at 9", "a quarter to two", "noon", "ב-9", "בשעה". An hour in
# Hebrew words ("בתשע") is not found, and gets AGREEMENT_PICK_QUESTION, as before
NAMES_AN_HOUR = re.compile(
    r"\d{1,2}:\d{2}|\b\d{1,2}\s*[ap]\.?m\b|\b(?:at|around|by|from)\s+\d{1,2}\b"
    r"|\b(?:at|around|quarter to|quarter past|half past)\s+"
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b"
    r"|\b(?:noon|midday)\b|ב-?\s?\d{1,2}\b|בשעה|בצהריים", re.IGNORECASE)

# What the Main Agent hears when the check says no: the time is still on offer, and nothing is booked
UNSETTLED_CONDITION = (
    "The candidate agreed to {time} only on a condition that is not settled yet. Do not book or confirm the time: "
    "answer the condition if you can (the Info Advisor knows the job), or say that the recruiter will check it, and ask "
    "whether the time works then.")
NOT_THIS_TIME = (
    "The day or the hour that the candidate wrote is not {time}, or their date does not exist. Do not book or confirm "
    "any time: say what is not clear, and ask which day and hour they meant. You may offer {time}.")
# A last message with no hour that does not agree may name no time at all: the first SMS asked for "tomorrow at 9", and
# the last one answered the question about experience ("a little"). NOT_THIS_TIME's "say what is not clear" became
# "it is not clear which date you meant by tomorrow" (Roey's report of 10.12)
NOT_AGREED_YET = (
    "The candidate's last message does not agree to {time}, so nothing is booked. If it names another day, or a date "
    "that does not exist, say what is not clear and ask which day and hour they meant. Otherwise offer {time} and ask "
    "whether to book it.")
TURNED_DOWN = (
    "The candidate cannot come at {time}. Do not book or confirm it: ask which other day and hour suit them.")


@dataclass(frozen=True)
class Call:
    """What propose_slots knows and the model must not change, read by sched and dont_sched: the time of the
    conversation, the candidate's booked slot, whether a bare number can choose a time, whether the candidate said
    that they worked with the job's skill or technologies, whether times were offered, and the conversation's job."""
    now: Optional[datetime] = None
    booked: Optional[str] = None
    allow_agreement: bool = True
    allow_sched: bool = True
    times_were_offered: bool = False
    job: Job = DEFAULT_JOB


class SchedulingAdvisor(AdvisorAgent):
    """Proposes and validates interview slots based on the conversation so far."""

    def __init__(self, llm=None, db=None, memory=None):
        self.db = db or SqlServerCalendar()
        llm = llm or chat_model(max_tokens=400)
        # set by propose_slots, read by the tools. A ContextVar: two candidates' turns can run at the same time
        # (app/main.py), and one must not read the other's time or booked slot
        self._call = ContextVar(f"scheduling_call_{id(self)}", default=Call())
        self._talked_about_the_job = set()   # the sessions whose candidate described their experience for the job
        self._offered = set()                # the sessions that were offered interview times
        super().__init__(tools=self._build_tools(), system_prompt=PROMPT, llm=llm, tool_choice="required",
                         memory=memory)
        self.executor.max_iterations = 5

    def ask(self, question, session_id="default"):
        """The Main Agent's tool call (as_tool): the whole conversation of the session, the slot it booked, its job."""
        conversation = self.conversation(session_id, question)
        booked = self.memory.booked.get(session_id) if self.memory is not None else None
        job = self.job(session_id)
        return self.consult(session_id, lambda: self.advise(session_id, conversation, booked, job))

    def forget(self, session_id):
        """The candidate chose another job: their experience is asked about again, for its skill."""
        self._talked_about_the_job.discard(session_id)
        self._offered.discard(session_id)

    def advise(self, session_id, conversation, booked=None, job=DEFAULT_JOB):
        """Times only after the candidate described their own work with the main skill. Rule 2 of PROMPT ("asks for an
        interview time: sched") comes before the experience rules, so "fuk u", then "let's schedule tomorrow", was
        booked without a word about Python. A first SMS without it gets "too early" at once; later PROMPT still
        decides (a question, "not qualified", "wants to stop"), but its sched becomes "too early". A separate
        question, because the same rule in PROMPT changed other answers."""
        if not (booked or session_id in self._talked_about_the_job):
            first = not any(turn["speaker"] == "recruiter" for turn in conversation)
            answer = self.experience_answer(conversation, job)
            if answer == "impossible":   # asked again on the next turn, so a corrected number is checked again
                return SchedulingAdvisorResult(decision="Don't Sched", status="implausible",
                                               reason=fill(IMPLAUSIBLE, job))
            if answer != "yes":
                if first:
                    return SchedulingAdvisorResult(decision="Don't Sched", status="too early",
                                                   reason=fill(TOO_EARLY, job))
                result = self.propose_slots(conversation, booked, talked_about_the_job=False, job=job)
                if result.status == "too early":
                    result = result.model_copy(update={"reason": fill(TOO_EARLY_AGAIN, job)})
                return result
            self._talked_about_the_job.add(session_id)   # asked until it is yes, then never again in this conversation
        result = self.propose_slots(conversation, booked, offered=bool(booked) or session_id in self._offered, job=job)
        if result.status == "too early" and any(turn["speaker"] == "recruiter" for turn in conversation):
            # PROMPT may ask once more after the yes ("barely" in answer to "Have you worked with Python?" got the
            # same question again, a report of 10.12): a different question
            result = result.model_copy(update={"reason": fill(TOO_EARLY_AGAIN, job)})
        if result.confirmed and result.proposed_slots[0] != booked:   # a new booking ("thanks!" after one is not)
            result = self.check_agreement(conversation, result)
        if result.proposed_slots:
            self._offered.add(session_id)
        return result

    def check_agreement(self, conversation, result):
        """An agreed time is booked only if the candidate's last message agrees to exactly it, with no condition left
        open. Otherwise it stays an offer, and the Main Agent asks. A message that writes an hour (NAMES_AN_HOUR): the
        day and hour the model found for it must be the slot (AGREEMENT_QUESTION); one that picks without an hour gets
        the model's word (AGREEMENT_PICK_QUESTION)."""
        slot = datetime.strptime(result.proposed_slots[0], "%Y-%m-%d %H:%M")
        now = conversation_time(conversation)
        said = next((turn["text"] for turn in reversed(conversation) if turn["speaker"] != "recruiter"), "")
        question = {"slot": f"{slot:%A %Y-%m-%d %H:%M}", "now": f"{now:%A %Y-%m-%d %H:%M}",
                    "conversation": format_history(conversation)}
        if not NAMES_AN_HOUR.search(said):   # "the second option please", "you pick", "on Friday"
            word = self.llm.invoke(AGREEMENT_PICK_QUESTION.format(**question)).content.strip().lower()
        else:
            answer = self.llm.invoke(AGREEMENT_QUESTION.format(dates=list_dates(now), **question)).content.strip().lower()
            word = answer.splitlines()[-1].strip(" .*\"'`") if answer else ""
            named = re.search(r"named:[^\n\d]*(\d{4}-\d{1,2}-\d{1,2})[ t]+(\d{1,2}):(\d{2})", answer)
            # the code compares the time, not the model's word. Not after "no": the model names the time that the
            # candidate turned down ("I can't do Thursday at 9"), and it must not become a booking
            if named and not word.startswith(("condition", "no")):
                try:
                    named_at = datetime.strptime(f"{named[1]} {int(named[2]):02}:{named[3]}", "%Y-%m-%d %H:%M")
                except ValueError:   # a date that does not exist ("December 32")
                    named_at = None
                word = "yes" if named_at == slot else "other"
        if word.startswith("yes"):
            return result
        reason = UNSETTLED_CONDITION if word.startswith("condition") else TURNED_DOWN if word.startswith("no") \
            else NOT_THIS_TIME if NAMES_AN_HOUR.search(said) else NOT_AGREED_YET
        return result.model_copy(update={"status": "offer", "confirmed": False, "confirmed_date": None,
                                         "confirmed_time": None, "reason": reason.format(time=result.reply_text)})

    def experience_answer(self, conversation, job=DEFAULT_JOB):
        """yes, no or impossible (more years with a technology than it has existed): has the candidate said that they
        worked with the job's main skill or technologies (EXPERIENCE_QUESTION)? "impossible" only if the candidate
        wrote a number of years of 30 or more (MANY_YEARS); otherwise the model saw a claim of experience: yes."""
        question = fill(EXPERIENCE_QUESTION, job).format(conversation=format_history(conversation))
        answer = self.llm.invoke(question).content.strip().lower()
        if answer.startswith("impossible"):
            said = " ".join(turn["text"] for turn in conversation if turn["speaker"] != "recruiter")
            return "impossible" if MANY_YEARS.search(said) else "yes"
        return "yes" if answer.startswith("yes") else "no"

    def _build_tools(self):
        """The time of the conversation and the booked slot come from the code: the model cannot change them"""

        @tool(return_direct=True)
        def sched(reason: str, agreed: bool, days: list[str] = [], hours: list[str] = [], refused: list[str] = [],
                  question: bool = False, latest: bool = False, free_days: bool = False) -> SchedulingAdvisorResult:
            """This is the right time for an interview: search the calendar. Leave out what the candidate did not mention.
            reason - what the candidate wants, one short sentence.
            agreed - true only if the candidate accepted or suggested one exact day and one exact hour.
            days - one day that suits the candidate [YYYY-MM-DD], or a range [first day, last day].
            hours - one hour that suits the candidate [HH:MM], or a range [first hour, last hour].
            refused - the days (YYYY-MM-DD) and the times (YYYY-MM-DD HH:MM) that the candidate turned down.
            question - true if the last message also asks something about the position, the company or the interview (not its time).
            latest - true if the candidate wants the latest hour of the day: "as late as possible", "the latest you have".
            free_days - true if the candidate asks which days are free, or why a day or a time is not."""
            call = self._call.get()
            if not call.allow_sched:   # no word yet about their work with the job's skill or technologies (advise)
                return SchedulingAdvisorResult(decision="Don't Sched", status="too early",
                                               reason=fill(TOO_EARLY, call.job))
            result = self.find_slots(call.now, days, hours, refused, agreed and call.allow_agreement,
                                     reason, call.booked, latest, free_days, job=call.job)
            result.question = question
            return result

        @tool(return_direct=True)
        def dont_sched(reason: Literal["too early", "not qualified", "open question", "wants to stop"]
                       ) -> SchedulingAdvisorResult:
            """This is not the right time for an interview."""
            call = self._call.get()
            if (reason == "not qualified" and call.allow_sched) or (reason == "too early" and call.times_were_offered):
                # advise already found that they worked with the job's skill or technologies, and that decides: PROMPT
                # said "not qualified" to "a course, and I coded some myself" and to "2 years" every time (bug report,
                # conversation 1). And after times were offered, a question about experience again ("too early") goes
                # back on a decision
                return self.find_slots(call.now, booked=call.booked, job=call.job,
                                       reason=f"The candidate has worked with {call.job.skill} or the job's technologies.")
            return SchedulingAdvisorResult(decision="Don't Sched", status=reason,
                                           reason={"too early": fill(TOO_EARLY, call.job),
                                                   "not qualified": fill(NOT_QUALIFIED, call.job)}.get(reason))

        for t in (sched, dont_sched):
            t.handle_validation_error = True   # a wrong argument returns an error text, instead of stopping the program
        return [sched, dont_sched]

    def propose_slots(self, conversation, booked=None, talked_about_the_job=True, offered=False, job=DEFAULT_JOB):
        """The whole conversation -> the 3 nearest free slots of the job, or the agreed one. booked: this candidate's slot.
        talked_about_the_job=False: the candidate has not described their experience for the job, so sched gives "too early".
        offered: times were already offered in this conversation, so "too early" offers them again."""
        now = conversation_time(conversation)
        # a bare number that is not a clock hour ("42") cannot choose a time, even if the model says agreed
        number = conversation[-1]["text"].strip().lstrip("0")
        outside_clock_range = number.isdecimal() and (len(number) > 2 or int(number) > 23)   # also "٤٢" and "４２"
        token = self._call.set(Call(now, booked, not outside_clock_range, talked_about_the_job, offered, job))
        try:
            result = self.runnable.invoke({"input": format_history(conversation), "now": f"{now:%A %Y-%m-%d %H:%M}",
                                           "dates": list_dates(now), "position": job.title, "skill": job.skill,
                                           "stack": job.stack})["output"]
        finally:
            self._call.reset(token)
        # the called function ends the run (return_direct); a text (a wrong argument, too many steps) is not an answer
        return result if isinstance(result, SchedulingAdvisorResult) else SchedulingAdvisorResult()

    def find_slots(self, now, days=(), hours=(), refused=(), agreed=False, reason=None, booked=None, latest=False,
                   free_days=False, job=DEFAULT_JOB):
        """The job's slots. free_days: also the days that have a free slot (SchedulingAdvisorResult.free_days)"""
        # no wish = any day from tomorrow to the end of the search, at any hour. sorted: in "Tuesday or Thursday" the
        # Thursday may come first
        days = sorted(days) or [f"{now + timedelta(days=1):%Y-%m-%d}", f"{now + timedelta(days=DAYS_AHEAD - 1):%Y-%m-%d}"]
        hours = sorted([hour.zfill(5) for hour in hours]) or ["09:00", "17:00"]   # 9:00 -> 09:00
        refused = [" ".join([part.zfill(5) for part in r.split()]) for r in refused]   # 2024-04-04 9:00 -> ... 09:00
        now_text = f"{now:%Y-%m-%d %H:%M}"
        df = self.db.get_next_three_dates(now_text, days, hours, refused, agreed, booked, latest, position=job.code)
        status = df["status"][0] if len(df) else "no free slots"
        confirmed = status == "agreed"
        slots = df["slot"].tolist()
        if confirmed:
            slots = slots[:1]   # an agreed time is one slot; every other status has up to three options
        agreed_on = datetime.strptime(slots[0], "%Y-%m-%d %H:%M") if confirmed else None
        return SchedulingAdvisorResult(decision="Sched", status=status, reason=reason, proposed_slots=slots,
                                       reply_text=slots_text(slots, now), confirmed=confirmed,
                                       confirmed_date=agreed_on and agreed_on.date(),
                                       confirmed_time=agreed_on and agreed_on.time(),
                                       free_days=[day_text(day, now) for day in
                                                  self.db.free_days(now_text, days, refused, booked, position=job.code)]
                                       if free_days else [])

"""Interview Scheduling Advisor.

Assists the Main Agent in determining whether it's the right time to schedule
an interview: checks conversation context, validates proposed times, and
interacts with recruiter calendars (the SQL `db_Tech.sql` availability table)
via function calling.

The model READS the conversation, the code KNOWS the date, and SQL DECIDES what is free:
1. The two options of the advisor (Sched / Don't Sched) are two functions, and the model must call one of them.
2. The model only translates what the candidate wants into the arguments. It never sees the calendar:
   the slots in the answer come only from SQL.
3. One SQL query both searches and validates: a free slot is the nearest slot to itself.
4. return_direct=True: the answer of SQL is the answer of the advisor, so one call to the model is enough.
"""
import os
from datetime import datetime, timedelta
from typing import Literal

import numpy as np
import pandas as pd
from langchain_core.tools import tool
from sqlalchemy import bindparam, create_engine, inspect, text
from sqlalchemy.pool import StaticPool

from app.advisors_common import (AdvisorAgent, SchedulingAdvisorResult, chat_model, check_api_key,
                                 conversation_time, format_history)

POSITION = "Python Dev"   # the position whose slots are searched (the same one app/tools/calendar_tools.py books)

PROMPT = """# Identity
You are the Scheduling Advisor of an SMS recruiting chatbot for a Python Developer position.
You advise the Main Agent. You never write to the candidate yourself.

# Instructions
* Read the complete conversation and choose one of two options by calling one function: sched or dont_sched.
* Go down this list and stop at the first line that fits:
  1. The candidate is not interested any more, took another job, or asked to stop the messages: dont_sched, "wants to stop". Being busy at the offered times is not a reason to stop, even with "I will contact you".
  2. The last message accepts, suggests, turns down or asks for an interview time, asks or agrees to meet, or says yes, thanks or goodbye after a time was agreed: sched, even if it also asks a question (then question=true).
  3. The last message asks something about the position, the company or the interview (not its time or the next step): dont_sched, "open question".
  4. The candidate described work with Python (a job, projects or more than one year, but not one year or less; more than 35 years cannot be true, Python exists since 1991, so it is not experience), or already answered two questions about experience: sched.
  5. Anything else: dont_sched, "too early".
* With sched you only translate what the candidate wants into the arguments. Never decide if a time is free, closed or in the past, the code checks it.
* Use the complete conversation, and leave out what was never mentioned. If the candidate changed their mind, the last message counts.
* agreed: true only if the candidate accepted or suggested one exact day and one exact hour.
  * True also for a day on which only one hour was offered, and for "any of them", "you pick" or "just choose for me", which is the first time that was offered.
  * True also for words that point to one of the offered times: "the last one", "the earliest", "the later one", "early morning" (the earliest offered morning time). Take that time from the last offer.
  * False for "maybe", for any other day without an hour, for a "yes" that does not say which of several times, and for a second choice ("only if not, then Thursday at 2"): search for the first choice.
  * A time that was agreed stays agreed until the candidate changes it.
* days: find every date in <dates>, never calculate it. A date after the end of the list is copied from the message, as YYYY-MM-DD. The search starts from this day, so for "I am away until Thursday" it is that Thursday.
  * An answer to an offer: the day that was offered, unless the candidate turned it down.
  * A week day, alone or with "this": the first such day after today. "In three days": the third line after today.
  * "next" with a week day: that day in the lines of next week.
  * "next week": [the first line of next week, the last line of next week].
  * Two separate days, "Tuesday or Thursday": [the earlier date, the later date], and the days between them are refused.
* hours: "morning" is ["09:00", "11:00"], "afternoon" is ["12:00", "17:00"]. "After 3 PM" starts at this hour, ["15:00", "17:00"], and "until noon" ends at it, ["09:00", "12:00"]. An hour without AM or PM is between 9 AM and 5 PM, so "at 3" is ["15:00"].
* refused: what the candidate turned down in the whole conversation. A time that was offered and not answered is not refused.

# Examples
In all the examples now is Monday 2024-05-06 10:00.

<conversation id="example-1">
Recruiter: How many years have you worked with Python?
Candidate: Five, mostly backend.
</conversation>
<assistant_response id="example-1">
sched(reason="Relevant experience, no time was mentioned", agreed=false)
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
Recruiter: How many years have you worked with Python?
Candidate: Four. Is the job remote?
</conversation>
<assistant_response id="example-6">
dont_sched(reason="open question")
</assistant_response>

<conversation id="example-7">
Recruiter: What have you built with Python so far?
Candidate: Nothing yet, I started to learn it last month.
</conversation>
<assistant_response id="example-7">
dont_sched(reason="too early")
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

# WHERE = what must be true, ORDER BY = what the candidate wants, LIMIT = the three nearest slots
# agreed has two witnesses: the model (the candidate chose one exact time) and the calendar (exactly this slot is free)
# SQLite: || joins texts, unixepoch turns '10:30' into seconds, MAX(a, b) is the larger value (GREATEST in SQL Server)
SEARCH = text("""
    WITH free AS (
        SELECT date, date || ' ' || time AS slot,
               MAX(0, unixepoch(:first_hour) - unixepoch(time), unixepoch(time) - unixepoch(:last_hour)) AS seconds_away
        FROM   Schedule
        WHERE  position = :position AND date >= :first_day
        AND    (available = 1 OR date || ' ' || time = :booked)   -- a slot that this candidate already booked is still theirs
    )
    SELECT   slot,
             CASE WHEN :agreed AND slot = :wish                THEN 'agreed'
                  WHEN date <= :last_day AND seconds_away = 0  THEN 'offer'
                  ELSE 'not available' END AS status
    FROM     free
    WHERE    slot > :now AND slot NOT IN :refused AND date NOT IN :refused
    ORDER BY seconds_away > 0 AND :first_hour < :last_hour,   -- a range of hours is a limit ("only after 3 PM")
             MAX(date, :last_day),                            -- all the days of the wish are equally near
             seconds_away,                                    -- one hour is a wish, so the hours near it come first
             slot
    LIMIT    3
""").bindparams(bindparam("refused", expanding=True))   # expanding: NOT IN gets all the values of the list

# takes the slot only if it is still free, so two candidates can never get the same slot
BOOK = text("""
    UPDATE Schedule SET available = 0
    WHERE  position = :position AND available = 1 AND date || ' ' || time = :slot
""")


# the slot that a candidate gave up (they moved the interview) is free again
RELEASE = text("""
    UPDATE Schedule SET available = 1
    WHERE  position = :position AND date || ' ' || time = :slot
""")


class ScheduleDB:
    """The search of the Scheduling Advisor, on a SQLite copy of the Schedule table of db_Tech.sql.
    The tests and the evaluation build their own calendar here; the app searches SqlServerCalendar."""

    def __init__(self, db_file=None, frame=None):
        """db_file=None: in memory. frame: the rows to search (date, time, position, available)."""
        self.engine = (create_engine(f"sqlite:///{db_file}") if db_file else
                       create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}))
        if frame is not None:
            frame.to_sql("Schedule", con=self.engine, if_exists="replace", index_label="ScheduleID")
        elif not inspect(self.engine).has_table("Schedule"):
            self.create()

    def create(self, closed_days=("Saturday", "Monday"), all_free=False, ranges=(COURSE_YEAR,)):
        """The steps of db_Tech.sql: the valid dates of 2024 x the hours 09:00-17:00 x four positions.
        ranges = (first day, last day) pairs; the demo adds a year from today to 2024"""
        df = pd.concat([self.slots(first, last, closed_days, all_free) for first, last in ranges])
        df = df.drop_duplicates(["date", "time", "position"]).reset_index(drop=True)
        df.to_sql("Schedule", con=self.engine, if_exists="replace", index_label="ScheduleID")
        return len(df)

    @staticmethod
    def slots(first_day, last_day, closed_days, all_free):
        """The slots of one range of dates. Every range has its own seed, so the 2024 slots never change"""
        dates = pd.DataFrame({"date": pd.date_range(first_day, last_day)})
        dates = dates[~dates["date"].dt.day_name().isin(closed_days)]
        times = pd.DataFrame({"time": [f"{hour:02}:00" for hour in range(9, 18)]})
        positions = pd.DataFrame({"position": ["Python Dev", "Sql Dev", "Analyst", "ML"]})

        # CROSS JOIN
        df = dates.merge(times, how="cross").merge(positions, how="cross")
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")

        # about half of the slots are free, by the rule of db_Tech.sql. The seed gives the same calendar on every computer
        rng = np.random.default_rng(42)
        random_numbers = rng.integers(0, 100, len(df)) + rng.integers(0, 100, len(df))
        df["available"] = 1 if all_free else (random_numbers / 200 >= 0.5).astype(int)
        return df

    def get_next_three_dates(self, now, days, hours, refused=(), agreed=False, booked=None):
        """The three free slots nearest to the wish. days and hours: [one value] or [first, last]"""
        # one day + one hour = '2024-04-05 10:00', exactly like a slot. A range is a longer text, so it is never agreed
        wish = " ".join([*days, *hours])

        # the day and the time that the candidate agreed to are no longer refused
        if agreed:
            refused = [r for r in refused if r not in [days[0], wish]]

        params = {
            "position": POSITION, "now": now, "agreed": agreed, "wish": wish, "refused": list(refused), "booked": booked,
            # one value is a range with the same two ends
            "first_day": days[0], "last_day": days[-1], "first_hour": hours[0], "last_hour": hours[-1],
        }
        return pd.read_sql(SEARCH, con=self.engine, params=params)

    def book(self, slot):
        """True = the slot was free, and now it is ours"""
        with self.engine.begin() as connection:
            return connection.execute(BOOK, {"position": POSITION, "slot": slot}).rowcount == 1

    def release(self, slot):
        """The slot is free again"""
        with self.engine.begin() as connection:
            connection.execute(RELEASE, {"position": POSITION, "slot": slot})



class SqlServerCalendar:
    """The calendar the Main Agent books in: dbo.Schedule of db_Tech.sql on SQL Server, through the connection of
    app/tools/calendar_tools.py (TECH_DB_CONNECTION_STRING). Every search reads the slots of POSITION from the day
    of the conversation on, as they are at that moment, and runs the same SEARCH on a copy in memory."""

    def __init__(self, days_ahead=365):
        self.extend(days_ahead)

    @staticmethod
    def extend(days_ahead=365):
        """db_Tech.sql holds the days of 2024 only, so a conversation of today would find no slot. When the calendar
        ends less than 30 days from today, the days after its end (from today at the earliest) up to days_ahead days
        from today are added by the rules of db_Tech.sql (ScheduleDB.slots: no Saturday and Monday, 09:00-17:00,
        four positions, about half free). Existing rows, and their bookings, are never changed. Returns the rows added."""
        from app.tools import calendar_tools
        today = datetime.now().date()
        with calendar_tools._get_connection() as connection:
            cursor = connection.cursor()
            last = cursor.execute("SELECT MAX([date]) FROM dbo.Schedule").fetchone()[0]
            if last is not None and last >= today + timedelta(days=30):
                return 0
            first = max(today, last + timedelta(days=1)) if last is not None else today
            df = ScheduleDB.slots(f"{first}", f"{today + timedelta(days=days_ahead)}", ("Saturday", "Monday"), False)
            rows = [(datetime.strptime(d, "%Y-%m-%d").date(), datetime.strptime(t, "%H:%M").time(), p, int(a))
                    for d, t, p, a in df[["date", "time", "position", "available"]].itertuples(index=False)]
            cursor.fast_executemany = True
            cursor.executemany("INSERT INTO dbo.Schedule ([date], [time], position, available) VALUES (?, ?, ?, ?)", rows)
            connection.commit()
        return len(rows)

    def rows(self, first_day):
        from app.tools import calendar_tools   # pyodbc: only the app needs it, the tests do not
        query = "SELECT [date], [time], position, available FROM dbo.Schedule WHERE position = ? AND [date] >= ?"
        with calendar_tools._get_connection() as connection:
            rows = connection.cursor().execute(query, POSITION, first_day).fetchall()
        return pd.DataFrame([(f"{d:%Y-%m-%d}", f"{t:%H:%M}", p, int(a)) for d, t, p, a in rows],
                            columns=["date", "time", "position", "available"])

    def get_next_three_dates(self, now, days, hours, refused=(), agreed=False, booked=None):
        copy = ScheduleDB(frame=self.rows(now[:10]))
        try:
            return copy.get_next_three_dates(now, days, hours, refused, agreed, booked)
        finally:
            copy.engine.dispose()


def list_dates(now, days=35):
    """The next five weeks as text, so the model looks a date up instead of calculating it"""
    sunday = now - timedelta(days=(now.weekday() + 1) % 7)   # the first day of this week
    lines = []

    for i in range(days):
        day = now + timedelta(days=i)
        week = (day - sunday).days // 7
        note = ["this week", "next week"][week] if week < 2 else f"in {week} weeks"
        if i < 2:
            note = ["today", "tomorrow"][i] + ", " + note
        lines.append(f"{day:%A %Y-%m-%d} ({note})")

    return "\n".join(lines)


def slots_text(slots):
    """['2024-04-04 10:00', '2024-04-04 14:00'] -> 'Thursday, April 4 at 10 AM or 2 PM'"""
    days = {}
    for slot in sorted(slots):
        d = datetime.strptime(slot, "%Y-%m-%d %H:%M")
        days.setdefault(f"{d:%A, %B} {d.day}", []).append(f"{d:%I %p}".lstrip("0"))

    parts = []
    for day, hours in days.items():
        if len(hours) > 2:
            hours = [", ".join(hours[:-1]), hours[-1]]   # 9 AM, 10 AM or 2 PM
        parts.append(f'{day} at {" or ".join(hours)}')

    return ", or ".join(parts)


def get_llm(max_tokens=400):
    """API parameters: max_tokens - the arguments of one function call are short (temperature=0: chat_model).
    Without a key the advisor still works for find_slots (tests, notebooks); propose_slots then stops with a clear message."""
    return chat_model(max_tokens=max_tokens, api_key=os.getenv("OPENAI_API_KEY") or "missing")


# the first message of a conversation (first_message): instruction, criteria with examples, then the input
EXPERIENCE_QUESTION = """Does the SMS below describe the candidate's own work with Python? Answer with one word: yes or no.
yes: more than one year with Python (35 or less), a job, or projects they built. "4 yrs Python dev", "I build Django APIs at work".
no: no Python work, one year or less, a time or an interview request alone, a claim with no facts, or more than 35 years.
"let's have an interview tomorrow at 9", "I am pro, give me the job", "I know everything about Python", "hi, about the job".

SMS: {text}"""


class SchedulingAdvisor(AdvisorAgent):
    """Proposes and validates interview slots based on the conversation so far."""

    def __init__(self, llm=None, db=None, memory=None):
        self.db = db or SqlServerCalendar()   # the calendar the Main Agent books in
        self._needs_key = llm is None
        self._now, self._booked = None, None   # set by propose_slots before every call: the tools read them
        self._allow_agreement = True
        super().__init__(tools=self._build_tools(), system_prompt=PROMPT, use_memory=False, llm=llm or get_llm(),
                         tool_choice="required", memory=memory)
        self.executor.max_iterations = 5

    def ask(self, question, session_id="default"):
        """The Main Agent's tool call (as_tool): the complete conversation of the session, and the slot it booked.
        The time of the conversation comes from the conversation itself (the timestamp in the question is the same)."""
        conversation = self.conversation(session_id, question)
        booked = self.memory.booked.get(session_id) if self.memory is not None else None
        return self.consult(session_id, lambda: self.first_message(conversation)
                            or self.propose_slots(conversation, booked))

    def first_message(self, conversation):
        """The candidate's first message gets times only if it describes their work with Python: in every
        train conversation of sms_conversations.json the recruiter heard about the experience before offering times.
        The code asks the model this one narrow yes/no question (the same rule in the long prompt changed the
        answers of other cases). None = go on to propose_slots"""
        if any(turn["speaker"] == "recruiter" for turn in conversation):
            return None
        if self._needs_key:
            check_api_key()
        text = " ".join(turn["text"] for turn in conversation)
        answer = self.llm.invoke(EXPERIENCE_QUESTION.format(text=text)).content.strip().lower()
        if answer.startswith("yes"):
            return None
        return SchedulingAdvisorResult(decision="Don't Sched", status="too early",
                                       reason="first message: no Python experience yet, ask about it before times")

    def make_tools(self, now, booked=None, *, allow_agreement=True):
        """The tools for a conversation at `now` (the notebooks show their schema)."""
        self._now, self._booked = now, booked
        self._allow_agreement = allow_agreement
        return self.tools

    def _build_tools(self):
        """The time of the conversation and the booked slot come from the code, the model cannot change them"""

        @tool(return_direct=True)
        def sched(reason: str, agreed: bool, days: list[str] = [], hours: list[str] = [], refused: list[str] = [],
                  question: bool = False) -> SchedulingAdvisorResult:
            """This is the right time for an interview: search the calendar. Leave out what the candidate did not mention.
            reason - what the candidate wants, one short sentence.
            agreed - true only if the candidate accepted or suggested one exact day and one exact hour.
            days - one day that suits the candidate [YYYY-MM-DD], or a range [first day, last day].
            hours - one hour that suits the candidate [HH:MM], or a range [first hour, last hour].
            refused - the days (YYYY-MM-DD) and the times (YYYY-MM-DD HH:MM) that the candidate turned down.
            question - true if the last message also asks something about the position, the company or the interview (not its time)."""
            result = self.find_slots(self._now, days, hours, refused, agreed and self._allow_agreement,
                                     reason, self._booked)
            result.question = question
            return result

        @tool(return_direct=True)
        def dont_sched(reason: Literal["too early", "open question", "wants to stop"]) -> SchedulingAdvisorResult:
            """This is not the right time for an interview."""
            return SchedulingAdvisorResult(decision="Don't Sched", status=reason)

        tools = [sched, dont_sched]
        for t in tools:
            t.handle_validation_error = True   # a wrong argument returns an error text, instead of stopping the program
        return tools

    def propose_slots(self, conversation, booked=None):
        """The complete chat history -> the 3 nearest available interview slots, or the slot that was agreed.
        booked - the slot that this candidate already booked, if there is one"""
        if self._needs_key:
            check_api_key()
        now = conversation_time(conversation)
        # A bare integer outside the clock-hour range cannot select a time, even if the model supplied one.
        number = conversation[-1]["text"].strip().lstrip("0")
        outside_clock_range = number.isascii() and number.isdecimal() and (len(number) > 2 or int(number) > 23)
        self.make_tools(now, booked, allow_agreement=not outside_clock_range)
        # return_direct=True: the function the model called ends the run, and its result is the answer.
        # A text (a wrong argument, too many steps) is not an answer
        result = self.runnable.invoke({"input": format_history(conversation), "now": f"{now:%A %Y-%m-%d %H:%M}",
                                       "dates": list_dates(now)})["output"]
        return result if isinstance(result, SchedulingAdvisorResult) else SchedulingAdvisorResult()

    def find_slots(self, now, days=(), hours=(), refused=(), agreed=False, reason=None, booked=None):
        # no wish = any day from tomorrow, at any hour. sorted: in "Tuesday or Thursday" the Thursday may come first
        days = sorted(days) or [f"{now + timedelta(days=1):%Y-%m-%d}", "9999-12-31"]
        hours = sorted([hour.zfill(5) for hour in hours]) or ["09:00", "17:00"]   # 9:00 -> 09:00
        refused = [" ".join([part.zfill(5) for part in r.split()]) for r in refused]   # 2024-04-04 9:00 -> 2024-04-04 09:00

        df = self.db.get_next_three_dates(f"{now:%Y-%m-%d %H:%M}", days, hours, refused, agreed, booked)
        status = df["status"][0] if len(df) else "no free slots"

        # an agreed time is one slot, in every other status there are up to three options
        slots = df["slot"].tolist()
        if status == "agreed":
            slots = slots[:1]

        confirmed = status == "agreed"
        agreed_on = datetime.strptime(slots[0], "%Y-%m-%d %H:%M") if confirmed else None
        return SchedulingAdvisorResult(decision="Sched", status=status, reason=reason, proposed_slots=slots,
                                       reply_text=slots_text(slots), confirmed=confirmed,
                                       confirmed_date=agreed_on and agreed_on.date(),
                                       confirmed_time=agreed_on and agreed_on.time())

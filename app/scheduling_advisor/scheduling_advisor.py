"""Scheduling Advisor: is it time to offer an interview, and which slots of dbo.Schedule (db_Tech.sql) are free.
The model only translates the conversation into the arguments of sched or dont_sched; it never sees the calendar.
One SQL query searches and validates (a free slot is the nearest slot to itself), and its result is the answer
(return_direct=True), so one call to the model is enough.
Until the candidate described their own work with the position's main skill (MAIN_SKILL of app/consts.py), one more
call comes before it: a yes/no question (advise).
Its yes decides whether the candidate qualifies: after it, "not qualified" becomes an offer of times."""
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
from app.consts import MAIN_SKILL, for_the_position

POSITION = "Python Dev"   # the position app/tools/calendar_tools.py books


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


PROMPT = for_the_position("""# Identity
You are the Scheduling Advisor of an SMS recruiting chatbot for a {position} position.
You advise the Main Agent. You never write to the candidate yourself.

# Instructions
* Read the complete conversation and choose one of two options by calling one function: sched or dont_sched.
* Go down this list and stop at the first line that fits:
  1. The candidate is not interested any more, took another job, or asked to stop the messages: dont_sched, "wants to stop". Being busy at the offered times is not a reason to stop, even with "I will contact you". "I give up, do what you must" is not a stop either: the candidate lets the recruiter choose (agreed).
  2. The last message accepts, suggests, turns down or asks for an interview time, asks which days or times are free (or why one is not), asks or agrees to meet, or says yes, thanks or goodbye after a time was agreed: sched, even if it also asks a question (then question=true). Not after the recruiter declined the candidate because the role needs hands-on {skill}: then dont_sched, "not qualified", unless the candidate has since described {skill} code they wrote themselves (then go on to rule 4: the newest facts count, not the earlier no).
  3. The last message asks something about the position, the company or the interview (not its time or the next step): dont_sched, "open question".
  4. The candidate described work with {skill} (a job, projects or more than one year, but not one year or less; more years than {skill} has existed cannot be true, so it is not experience), or already answered two questions about experience and wrote {skill} code themselves, even for a few months: sched. Apps that AI tools wrote or ran for the candidate are not work with {skill}, even if the candidate checks or fixes what the AI wrote.
  5. The recruiter already asked two or more questions about experience, and the candidate's answers describe no {skill} code they wrote themselves: only a course (a course and code they wrote themselves is code of their own), only apps that AI tools wrote or ran for them (checking, testing or correcting what the AI wrote is not writing code), or no {skill} at all: dont_sched, "not qualified". "A long time" or "a lot" without code of their own does not change this.
  6. Anything else: dont_sched, "too early".
* With sched you only translate what the candidate wants into the arguments. Never decide if a time is free, closed or in the past, the code checks it.
* Use the complete conversation, and leave out what was never mentioned. If the candidate changed their mind, the last message counts.
* agreed: true only if the candidate accepted or suggested one exact day and one exact hour.
  * True also for a day on which only one hour was offered, and for "any of them", "you pick", "just choose for me", "whatever" or "do what you must", which is the first time of the last offer.
  * True also for a question about one exact day and hour: "does Monday at 3 PM work?", "is Tuesday at 10 good?" suggests that time.
  * True also for words that point to one of the offered times: "the last one", "the earliest", "the later one", "early morning" (the earliest offered morning time). Take that time from the last offer.
  * False for "maybe", for any other day without an hour, for a "yes" that does not say which of several times, and for a second choice ("only if not, then Thursday at 2"): search for the first choice.
  * A time that was agreed stays agreed until the candidate changes it.
* days: find every date in <dates>, never calculate it. A date after the end of the list is copied from the message, as YYYY-MM-DD. One day: the search also looks at the week before it and after it. A range: the search starts from its first day, so for "I am away until Thursday" it is [that Thursday, the last line of <dates>].
  * An answer to an offer: the day that was offered, unless the candidate turned it down.
  * A week day, alone or with "this": the first such day after today. "In three days": the third line after today.
  * "next" with a week day: that day in the lines of next week.
  * "next week": [the first line of next week, the last line of next week].
  * Two separate days, "Tuesday or Thursday": [the earlier date, the later date], and the days between them are refused.
* hours: "morning" is ["09:00", "11:00"], "afternoon" is ["12:00", "17:00"]. "After 3 PM" starts at this hour, ["15:00", "17:00"], and "until noon" ends at it, ["09:00", "12:00"]. An hour without AM or PM is between 9 AM and 5 PM, so "at 3" is ["15:00"].
* refused: what the candidate turned down in the whole conversation. A time that was offered and not answered is not refused.
* latest: true for "as late as possible" or "the latest you have", with the day that was offered (the calendar finds the latest free hour). Never guess the latest hour yourself.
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
Recruiter: How many years have you worked with {skill}?
Candidate: Four. Is the job remote?
</conversation>
<assistant_response id="example-6">
dont_sched(reason="open question")
</assistant_response>

<conversation id="example-7">
Recruiter: What have you built with {skill} so far?
Candidate: Nothing yet, I started to learn it last month.
</conversation>
<assistant_response id="example-7">
dont_sched(reason="too early")
</assistant_response>

<conversation id="example-7a">
Candidate: Hi, set me an interview for tomorrow at 9.
Recruiter: Before we schedule, what have you built with {skill}, and for how long?
Candidate: A few cool apps. I use {skill} through AI tools that run it for me, I work with it a lot.
</conversation>
<assistant_response id="example-7a">
dont_sched(reason="too early")
</assistant_response>

<conversation id="example-7b">
Candidate: Hi, set me an interview for tomorrow at 9.
Recruiter: Before we schedule, what have you built with {skill}, and for how long?
Candidate: A few cool apps. I use {skill} through AI tools that run it for me, I work with it a lot.
Recruiter: How long have you worked with {skill}, and which parts did you write yourself?
Candidate: A long time. Claude writes the code, I check it and fix it when it is wrong.
</conversation>
<assistant_response id="example-7b">
dont_sched(reason="not qualified")
</assistant_response>

<conversation id="example-7d">
Recruiter: What have you built with {skill} so far?
Candidate: I did a course.
Recruiter: What did you build in the course, and for how long?
Candidate: A tic-tac-toe game, the course was 3 months. I have not written code outside it.
</conversation>
<assistant_response id="example-7d">
dont_sched(reason="not qualified")
</assistant_response>

<conversation id="example-7c">
Recruiter: How long have you been working with {skill}?
Candidate: A couple of months, I'm still learning.
Recruiter: Could you tell me about your experience with cloud platforms like AWS?
Candidate: I've worked a bit with AWS.
</conversation>
<assistant_response id="example-7c">
sched(reason="Answered two questions, wrote {skill} code for a few months", agreed=false)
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
""")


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
    def slots(first_day, last_day):
        """The rule of db_Tech.sql: every open day x 09:00-17:00 x four positions, about half of them free.
        The same seed for every range: the same calendar on every computer, and the 2024 slots never change."""
        dates = pd.DataFrame({"date": pd.date_range(first_day, last_day)})
        dates = dates[~dates["date"].dt.day_name().isin(CLOSED_DAYS)]
        times = pd.DataFrame({"time": [f"{hour:02}:00" for hour in range(9, 18)]})
        positions = pd.DataFrame({"position": ["Python Dev", "Sql Dev", "Analyst", "ML"]})
        df = dates.merge(times, how="cross").merge(positions, how="cross")
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")
        rng = np.random.default_rng(42)
        random_numbers = rng.integers(0, 100, len(df)) + rng.integers(0, 100, len(df))
        df["available"] = (random_numbers / 200 >= 0.5).astype(int)
        return df

    def get_next_three_dates(self, now, days, hours, refused=(), agreed=False, booked=None, latest=False):
        """The three free slots nearest to the wish. days and hours: [one value] or [first, last].
        latest: the latest free hours first ("as late as possible")."""
        # one day + one hour = '2024-04-05 10:00', exactly like a slot; a range is longer, so it is never agreed
        wish = " ".join([*days, *hours])
        if agreed and len(days) == 1:   # the day and the time the candidate agreed to are no longer refused
            refused = [r for r in refused if r not in [days[0], wish]]
        params = {**search_window(now, days), "agreed": agreed, "wish": wish, "refused": list(refused),
                  "booked": booked, "first_hour": hours[0], "last_hour": hours[-1], "latest": latest}
        return pd.read_sql(SEARCH, con=self.engine, params=params)

    def free_days(self, now, days, refused=(), booked=None):
        """The days (YYYY-MM-DD) with a free slot in the window of the wish, at any hour."""
        params = {**search_window(now, days), "refused": list(refused), "booked": booked,
                  "first_hour": "09:00", "last_hour": "17:00"}
        return pd.read_sql(FREE_DAYS, con=self.engine, params=params)["date"].tolist()


class SqlServerCalendar:
    """The calendar the Main Agent books in: dbo.Schedule on SQL Server, through the connection of
    app/tools/calendar_tools.py (TECH_DB_CONNECTION_STRING). app.main.warm_up() calls extend() once when the app
    starts."""

    @staticmethod
    def extend(days_ahead=DAYS_AHEAD):
        """db_Tech.sql holds 2024 only, so a conversation of today would find no slot. When the calendar ends before
        days_ahead days from today, ScheduleDB.slots adds the days after its end (from today at the earliest) up to
        that day. Existing rows and their bookings stay as they are. Returns the rows added. The default covers every
        day the search looks at (DAYS_AHEAD from the conversation)."""
        from app.tools import calendar_tools   # pyodbc: only the app needs it, the tests do not
        today = datetime.now().date()
        last = calendar_tools.last_date()
        if last is not None and last >= today + timedelta(days=days_ahead):
            return 0
        first = max(today, last + timedelta(days=1)) if last is not None else today
        df = ScheduleDB.slots(f"{first}", f"{today + timedelta(days=days_ahead)}")
        rows = [(datetime.strptime(d, "%Y-%m-%d").date(), datetime.strptime(t, "%H:%M").time(), p, int(a))
                for d, t, p, a in df.itertuples(index=False)]
        return calendar_tools.add_slots(rows)

    def get_next_three_dates(self, now, days, hours, refused=(), agreed=False, booked=None, latest=False):
        """Reads the slots of POSITION from the day of the conversation on, and runs SEARCH on a copy in memory."""
        return self._on_a_copy(now, lambda copy: copy.get_next_three_dates(now, days, hours, refused, agreed, booked,
                                                                           latest))

    def free_days(self, now, days, refused=(), booked=None):
        return self._on_a_copy(now, lambda copy: copy.free_days(now, days, refused, booked))

    @staticmethod
    def _on_a_copy(now, query):
        from app.tools import calendar_tools
        rows = calendar_tools.get_slots(now[:10])
        copy = ScheduleDB(frame=pd.DataFrame([(f"{d:%Y-%m-%d}", f"{t:%H:%M}", p, int(a)) for d, t, p, a in rows],
                                             columns=["date", "time", "position", "available"]))
        try:
            return query(copy)
        finally:
            copy.engine.dispose()


def search_window(now, days):
    """The parameters of the days for FREE: the wish (one value is a range with the same two ends), and the days the
    search covers: DAYS_AHEAD from the conversation, and a wish after them. A range of days is a limit ("next week",
    "from Thursday on"); one day that is full also gets the days up to DAYS_AROUND before and after it."""
    def shift(day, n):
        try:
            return f"{datetime.strptime(day, '%Y-%m-%d') + timedelta(days=n):%Y-%m-%d}"
        except ValueError:   # not a date ("next Friday"): nothing is found
            return day
    first, last = days[0], days[-1]
    around = DAYS_AROUND if first == last else 0
    return {"position": POSITION, "now": now, "first_day": first, "last_day": last,
            "lowest": shift(first, -around), "highest": max(shift(last, around), shift(now[:10], DAYS_AHEAD - 1))}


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
    """['2024-04-04 10:00', '2024-04-04 14:00'] -> 'Thursday, April 4 at 10 AM or 2 PM'. now: the time of the
    conversation; a slot of another year gets its year ("Tuesday, January 2, 2024" was read as this January)."""
    days = {}
    for slot in sorted(slots):
        d = datetime.strptime(slot, "%Y-%m-%d %H:%M")
        days.setdefault(day_text(slot, now), []).append(f"{d:%I %p}".lstrip("0"))
    parts = []
    for day, hours in days.items():
        if len(hours) > 2:
            hours = [", ".join(hours[:-1]), hours[-1]]   # 9 AM, 10 AM or 2 PM
        parts.append(f'{day} at {" or ".join(hours)}')
    return ", or ".join(parts)


# Without it, the Main Agent read "Don't Sched" as "the time is taken" and told the candidate that no time is free
TOO_EARLY = for_the_position(
    "Not the time to offer interview times yet: the candidate has not described work with {skill}. Ask one more "
    "question about their experience: what they built with {skill} and for how long, or a skill the job asks for. The "
    "calendar was not checked, so never say that a time is taken or that no time is free.")

# No code of their own with the main skill after two questions about experience: the Main Agent declines and ends the
# conversation. The real reason only: with "the job asks for 3+ years" here, a candidate with 2 years of their own code
# was told "3 years", and one who claimed 60 years was told "you need 3" (bug report, conversations 1 and 3)
NOT_QUALIFIED = for_the_position(
    "The candidate has not described {skill} code they wrote themselves: only a course, apps that AI tools wrote or ran "
    "for them, or no {skill} at all. Thank them politely, say that the role needs hands-on {skill} development, writing "
    "the code yourself, and end the conversation. Never give a number of years as the reason: years are not the reason. "
    "Do not offer interview times.")

# More years with the main skill than it has existed: a question, not a no ("60 years", conversation 3 of the bug report)
IMPLAUSIBLE = for_the_position(
    "The candidate claims more years with {skill} than is possible: more years than {skill} has existed. This is the "
    "only problem: say so politely and ask how many years they have really written {skill} code themselves. Do not "
    "decline them, and do not offer interview times until they answer.")

EXPERIENCE_QUESTION = for_the_position("""Does the SMS below describe the candidate's own work with {skill}? Answer with one word: yes, no or impossible.
yes: more than one year with {skill}, a job, or projects they built. "4 yrs {skill} dev", "I build APIs with {skill} at work".
no: no {skill} work, one year or less, a time or an interview request alone, or a claim with no facts.
"let's have an interview tomorrow at 9", "I am pro, give me the job", "I know everything about {skill}",
"I have experience in everything for 20 years", "hi, about the job".
impossible: more years with {skill} than {skill} has existed, which cannot be true. "60 years of {skill}".

SMS: {text}""")

# After the first SMS: own work of any length with the main skill counts here, and PROMPT decides whether it is enough
TALKED_ABOUT_THE_JOB_QUESTION = for_the_position("""Has the candidate in the conversation below described their own work with {skill}? Answer with one word: yes, no or impossible.
yes: a job, projects they built, or how long they have written {skill} code themselves, even a few months.
"Five, mostly backend" (an answer about {skill}), "I build APIs with {skill} at work", "a couple of months, I'm still learning",
"I did a course and coded some myself too" and then "2 years".
no: nothing about their own {skill} work: a time or an interview request alone, a greeting, an insult, a claim with no
facts ("I am pro", "I know everything about {skill}", "I have experience in everything for 20 years"), or apps that AI
tools wrote or ran for them.
impossible: their latest claim is more years with {skill} than {skill} has existed, which cannot be true.
A correction to a possible number ("ok, I have only 10 years") is yes.

<conversation>
{conversation}
</conversation>""")


@dataclass(frozen=True)
class Call:
    """What propose_slots knows and the model must not change, read by sched and dont_sched: the time of the
    conversation, the candidate's booked slot, whether a bare number can choose a time, whether the candidate
    described their own work with the main skill, and whether times were offered."""
    now: Optional[datetime] = None
    booked: Optional[str] = None
    allow_agreement: bool = True
    allow_sched: bool = True
    times_were_offered: bool = False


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
        """The Main Agent's tool call (as_tool): the whole conversation of the session, and the slot it booked."""
        conversation = self.conversation(session_id, question)
        booked = self.memory.booked.get(session_id) if self.memory is not None else None
        return self.consult(session_id, lambda: self.advise(session_id, conversation, booked))

    def advise(self, session_id, conversation, booked=None):
        """Times only after the candidate described their own work with the main skill. Rule 2 of PROMPT ("asks for an
        interview time: sched") comes before the experience rules, so "fuk u", then "let's schedule tomorrow", was
        booked without a word about Python. A first SMS without it gets "too early" at once; later PROMPT still
        decides (a question, "not qualified", "wants to stop"), but its sched becomes "too early". A separate
        question, because the same rule in PROMPT changed other answers."""
        if not (booked or session_id in self._talked_about_the_job):
            first = not any(turn["speaker"] == "recruiter" for turn in conversation)
            answer = self.experience_answer(conversation, first)
            if answer == "impossible":   # asked again on the next turn, so a corrected number is checked again
                return SchedulingAdvisorResult(decision="Don't Sched", status="implausible", reason=IMPLAUSIBLE)
            if answer != "yes":
                if first:
                    return SchedulingAdvisorResult(decision="Don't Sched", status="too early", reason=TOO_EARLY)
                return self.propose_slots(conversation, booked, talked_about_the_job=False)
            self._talked_about_the_job.add(session_id)   # asked until it is yes, then never again in this conversation
        result = self.propose_slots(conversation, booked, offered=bool(booked) or session_id in self._offered)
        if result.proposed_slots:
            self._offered.add(session_id)
        return result

    def experience_answer(self, conversation, first=False):
        """yes, no or impossible (more years with the main skill than it has existed). The first SMS needs more than a year, a job or
        projects (EXPERIENCE_QUESTION); later any work of their own counts (TALKED_ABOUT_THE_JOB_QUESTION), as in
        conversation 10 of sms_conversations.json."""
        if first:
            question = EXPERIENCE_QUESTION.format(text=" ".join(turn["text"] for turn in conversation))
        else:
            question = TALKED_ABOUT_THE_JOB_QUESTION.format(conversation=format_history(conversation))
        answer = self.llm.invoke(question).content.strip().lower()
        return next((word for word in ("yes", "impossible") if answer.startswith(word)), "no")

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
            if not call.allow_sched:   # no word yet about their own work with the main skill (advise)
                return SchedulingAdvisorResult(decision="Don't Sched", status="too early", reason=TOO_EARLY)
            result = self.find_slots(call.now, days, hours, refused, agreed and call.allow_agreement,
                                     reason, call.booked, latest, free_days)
            result.question = question
            return result

        @tool(return_direct=True)
        def dont_sched(reason: Literal["too early", "not qualified", "open question", "wants to stop"]
                       ) -> SchedulingAdvisorResult:
            """This is not the right time for an interview."""
            call = self._call.get()
            if (reason == "not qualified" and call.allow_sched) or (reason == "too early" and call.times_were_offered):
                # advise already found code of their own with the main skill, and that decides: PROMPT said "not qualified" to "a
                # course, and I coded some myself" and to "2 years" every time (bug report, conversation 1). And after
                # times were offered, a question about experience again ("too early") goes back on a decision
                return self.find_slots(call.now, booked=call.booked,
                                       reason=f"The candidate described {MAIN_SKILL} code they wrote themselves.")
            return SchedulingAdvisorResult(decision="Don't Sched", status=reason,
                                           reason={"too early": TOO_EARLY, "not qualified": NOT_QUALIFIED}.get(reason))

        for t in (sched, dont_sched):
            t.handle_validation_error = True   # a wrong argument returns an error text, instead of stopping the program
        return [sched, dont_sched]

    def propose_slots(self, conversation, booked=None, talked_about_the_job=True, offered=False):
        """The whole conversation -> the 3 nearest free slots, or the agreed one. booked: this candidate's slot.
        talked_about_the_job=False: the candidate has not described their experience for the job, so sched gives "too early".
        offered: times were already offered in this conversation, so "too early" offers them again."""
        now = conversation_time(conversation)
        # a bare number that is not a clock hour ("42") cannot choose a time, even if the model says agreed
        number = conversation[-1]["text"].strip().lstrip("0")
        outside_clock_range = number.isdecimal() and (len(number) > 2 or int(number) > 23)   # also "٤٢" and "４２"
        token = self._call.set(Call(now, booked, not outside_clock_range, talked_about_the_job, offered))
        try:
            result = self.runnable.invoke({"input": format_history(conversation), "now": f"{now:%A %Y-%m-%d %H:%M}",
                                           "dates": list_dates(now)})["output"]
        finally:
            self._call.reset(token)
        # the called function ends the run (return_direct); a text (a wrong argument, too many steps) is not an answer
        return result if isinstance(result, SchedulingAdvisorResult) else SchedulingAdvisorResult()

    def find_slots(self, now, days=(), hours=(), refused=(), agreed=False, reason=None, booked=None, latest=False,
                   free_days=False):
        """free_days: also the days that have a free slot (SchedulingAdvisorResult.free_days)"""
        # no wish = any day from tomorrow to the end of the search, at any hour. sorted: in "Tuesday or Thursday" the
        # Thursday may come first
        days = sorted(days) or [f"{now + timedelta(days=1):%Y-%m-%d}", f"{now + timedelta(days=DAYS_AHEAD - 1):%Y-%m-%d}"]
        hours = sorted([hour.zfill(5) for hour in hours]) or ["09:00", "17:00"]   # 9:00 -> 09:00
        refused = [" ".join([part.zfill(5) for part in r.split()]) for r in refused]   # 2024-04-04 9:00 -> ... 09:00
        now_text = f"{now:%Y-%m-%d %H:%M}"
        df = self.db.get_next_three_dates(now_text, days, hours, refused, agreed, booked, latest)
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
                                                  self.db.free_days(now_text, days, refused, booked)] if free_days else [])

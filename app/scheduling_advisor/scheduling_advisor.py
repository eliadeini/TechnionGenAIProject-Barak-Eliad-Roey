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
from pathlib import Path
from typing import Literal

from langchain_core.tools import tool

from app.base_agent.base_agent import BaseAgent, chat_model
from app.memory import conversation_time, format_history
from app.schemas import SchedulingAdvisorResult
from app.tools.calendar_tools import ScheduleDB

PROMPT_FILE = Path(__file__).with_name("scheduling_advisor.txt")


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


def check_api_key():
    """A clear message instead of a long error"""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing. Put it in the .env file of the project.")


# the first message of a conversation (first_message): instruction, criteria with examples, then the input
EXPERIENCE_QUESTION = """Does the SMS below describe the candidate's own work with Python? Answer with one word: yes or no.
yes: more than one year with Python (35 or less), a job, or projects they built. "4 yrs Python dev", "I build Django APIs at work".
no: no Python work, one year or less, a time or an interview request alone, a claim with no facts, or more than 35 years.
"let's have an interview tomorrow at 9", "I am pro, give me the job", "I know everything about Python", "hi, about the job".

SMS: {text}"""


class SchedulingAdvisor(BaseAgent):
    """Proposes and validates interview slots based on the conversation so far."""

    def __init__(self, llm=None, db=None, memory=None):
        self.db = db or ScheduleDB(days_ahead=365)   # the demo: 2024 and a year from today
        self.memory = memory   # the ConversationStore of the system (app.memory); the Main Agent shares its own
        self._needs_key = llm is None
        self._now, self._booked = None, None   # set by propose_slots before every call: the tools read them
        self._allow_agreement = True
        super().__init__(tools=self._build_tools(), system_prompt=PROMPT_FILE.read_text(encoding="utf-8"),
                         use_memory=False, llm=llm or get_llm(), tool_choice="required")
        self.executor.max_iterations = 5

    def ask(self, question, session_id="default"):
        """The Main Agent's tool call (as_tool): the complete conversation of the session, and the slot it booked."""
        return self.consult(session_id, lambda: self.first_message(self.memory.turns(session_id))
                            or self.propose_slots(self.memory.turns(session_id), self.memory.booked.get(session_id)))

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

        return SchedulingAdvisorResult(decision="Sched", status=status, reason=reason, proposed_slots=slots,
                                       reply_text=slots_text(slots), confirmed=status == "agreed")

    def book(self, slot):
        return self.db.book(slot)

    def release(self, slot):
        self.db.release(slot)

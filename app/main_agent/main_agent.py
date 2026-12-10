"""Main Agent.

The Main Agent is a single LLM bound to three tools -- one per Advisor
(Exit, Scheduling, Info). On each turn, the model itself decides whether to
answer directly (for small/basic questions) or call the relevant Advisor
tool, which routes to that Advisor to do the real work.
"""
import json
import re
from contextvars import ContextVar
from datetime import datetime
from typing import Literal

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.base_agent.base_agent import BaseAgent
from app.jobs import DEFAULT_JOB, JOBS
from app.schemas import Action, AgentDecision
from app.tools.calendar_tools import book_slot, release_slot

SCHEDULING_TOOL = "schedule_appointment"
EXIT_TOOL = "decide_whether_to_finish_conversation"
JOB_TOOL = "choose_job"


class ChooseJob(BaseModel):
    job_code: Literal[tuple(JOBS)] = Field(description="The code of the job, from the list of open jobs")

# What AgentExecutor returns when the model keeps calling tools until max_iterations. It must never reach the candidate.
STOPPED = "Agent stopped"

# The model writes the SMS before anything is booked, so the calendar follows the SMS: an agreed slot is booked only if
# the SMS confirms it, and a booked slot is released if the SMS says there will be no interview. Without it a candidate
# who threatened to attack someone got "I can't confirm this interview" and the slot was booked all the same.
BOOKING_QUESTION = """The SMS below is a recruiter's reply to a job candidate. What does it tell the candidate about their interview? Answer with one word: booked, cancelled or other.
booked: the interview is booked or confirmed for a time. "You're confirmed for Thursday at 12 PM", "See you on Tuesday at 10".
cancelled: there will be no interview with this candidate at all: it is cancelled or refused, or the candidate should not come. "There will be no interview", "I can't confirm this interview given your threat".
other: anything else: a question, an offer of times, an answer about the job, a time that is taken, or a day or an hour that is not clear yet.

SMS: {sms}"""

# "Stop texting me", "wrong number" got "we won't write again", and the conversation stayed open: the Exit Advisor's
# model said Stay, and it is not trained on such messages (Codex review, bug 4). Asked when the Exit Advisor said Stay
# or no Advisor was consulted. The last thing the message asks for counts, as in the labels of the Codex conversations
STOP_QUESTION = """The SMS below is a job candidate's last message to a recruiter. Does it ask to stop the messages or to leave the hiring process, or say that this is the wrong number or the wrong person? Answer with one word: yes or no.
yes: "stop texting me", "remove me from your list", "unsubscribe", "wrong number", "I'm not the person you're looking for", "I'm not interested any more", "take me out of the process".
no: anything else: an insult, a question, being busy at the offered times, needing time to think, or a request to stop that ends with a question about the job ("remove me. Actually, what is the salary?").

SMS: {sms}"""

# A candidate who asked to stop gets a goodbye that asks nothing (an SMS that asks keeps a conversation open, below)
GOODBYE = ("The candidate asked to stop the messages, or this is the wrong number. Write a short, polite goodbye: say "
           "that you will not write again. Ask nothing.")

# A booking ends the conversation, so its SMS asks nothing: "You're confirmed for Friday at 2 PM. Have you worked with
# Python?" was sent (bug report of 10.12, section 30)
BOOKED = ("The interview is booked for {time}. Write a short SMS that confirms this time, and answer the candidate's "
          "question if their last message asked one. Ask nothing.")


def asks_a_question(sms):
    """True if the SMS ends with a question to the candidate ("?" at its end, also before an emoji or a quote)."""
    return re.search(r"\?\W*$", sms.strip()) is not None


def slot_of(result):
    """The agreed slot of a confirmed Scheduling result, as "YYYY-MM-DD HH:MM" (the format of `booked`)."""
    return f"{result.confirmed_date} {result.confirmed_time:%H:%M}"


SYSTEM_PROMPT = """You are the main agent of a company's chatbot system, built to manage recruiting for open jobs at the company.
People who would like to apply start a conversation with you by SMS. Your goal is to give them the information they ask for, and to schedule an interview.
A candidate can apply for any open job; the list is in the description of choose_job. The job of this conversation: {job}. A candidate who names no job applies for it.
When the candidate names the job they apply for, or another job, call choose_job first, before any advisor: the advisors answer about the job of the conversation. Every job in the list is open: answer "which jobs are open?" or "is this job open?" from the list yourself, without an advisor (the Info Advisor knows only the job of the conversation and the company).
You have 3 advisors:
1. Info Advisor: answers the candidate's questions that need data about the company or the job.
2. Scheduling Advisor: gives scheduling information: the free interview times, and whether a time the candidate wants is free.
3. Exit Advisor: helps you decide whether to end the conversation.
Consult each advisor at most once per message, then write one short SMS to the candidate.
Offer only interview times that the Scheduling Advisor returned, and write their days as its reply_text does: with a year only when reply_text has one. Say that a time is free, or that it is the earliest or the latest free time, only if the Scheduling Advisor returned it.
Say that a time is taken, or that no time is free, only when the Scheduling Advisor's status is "not available" or "no free slots".
Questions about the calendar (which days are free, why a day or a time is not) are answered from the Scheduling Advisor's answer, its free_days and proposed_slots: consult it, and never say that you have no information about the calendar.
When the Scheduling Advisor's status is "agreed", the SMS confirms that interview time, unless the candidate wrote hate speech or a threat (see below).
Only the Scheduling Advisor decides whether the candidate's experience is enough for an interview: when the candidate tells you something new about their experience, consult it, also after a no. Never turn a candidate down yourself, and never give a number of years as the reason: the years in the job description are not a condition for an interview.
Do not invite a candidate to an interview before they said that they worked with the main skill of the job or its technologies, unless the Scheduling Advisor returned times: a general claim such as "experience in everything" is not enough, so ask whether they worked with that skill, by its name. Never ask what they built or for how long: the interview covers that.
If the candidate writes hate speech or threatens to hurt anyone, there will be no interview. If an interview was already booked (a "[Calendar: ... booked ...]" note in the conversation), it is cancelled: cancel it by saying so clearly in the SMS ("your interview is cancelled"). The calendar releases the slot when the SMS says that it is cancelled, so an SMS that does not say it leaves the slot booked. If nothing was booked, say only that there will be no interview. Do not go back to scheduling later in the conversation, even if they say it was a joke.
Always write the SMS in the language the candidate writes in, with the days, months and hours in that language too: the advisors write them in English ("Friday, December 11 at 10 AM" is "יום שישי, 11 בדצמבר, ב־10:00" in Hebrew).
The candidate's gender is unknown: in Hebrew, address them in the plural ("תרצו", "לכם"), never in the masculine or feminine singular."""


class MainAgent(BaseAgent):
    """Single LLM + tool-calling agent that consults the Advisors as tools."""

    def __init__(self, exit_advisor, scheduling_advisor, info_advisor, booked=None, jobs=None):
        """`booked`: session_id -> the slot that candidate booked ("YYYY-MM-DD HH:MM"). app/main.py passes the dict
        of its conversation store, which the Scheduling Advisor also reads, so a booked slot stays the candidate's.
        `jobs`: session_id -> the code of the job the candidate chose (choose_job), also from the store: the
        Advisors read it there."""
        self.exit_advisor = exit_advisor
        self.scheduling_advisor = scheduling_advisor
        self.info_advisor = info_advisor
        self.booked = booked if booked is not None else {}
        self.jobs = jobs if jobs is not None else {}

        # Set per turn in handle_turn and read by the tool closures below, so each Advisor call is scoped to the
        # current candidate's session; the timestamp lets the Scheduling Advisor read "next Friday". A ContextVar,
        # not an attribute: two candidates' turns can run at the same time (app/main.py), each in its own thread
        self._turn = ContextVar(f"main_agent_turn_{id(self)}", default=(None, None))

        tools = [
            info_advisor.as_tool(
                name="ask_knowledge_base",
                description="Use for any question about the company or the job of this conversation. Pass the "
                            "candidate's question and its context. Not for which jobs are open: they are listed in "
                            f"{JOB_TOOL}.",
                get_session_id=lambda: self.current_session_id,
            ),
            scheduling_advisor.as_tool(
                name=SCHEDULING_TOOL,
                description="Use to get scheduling information: the free interview times, which days are free, or "
                            "whether a time the candidate asked for, suggested or accepted is free. Also when the "
                            "candidate lets you choose a time after an offer (\"you pick\", \"I give up, do what you "
                            "must\"): it chooses and checks the time.",
                get_session_id=lambda: self.current_session_id,
                get_timestamp=lambda: self.current_timestamp,
            ),
            exit_advisor.as_tool(
                name=EXIT_TOOL,
                description="Use to decide whether the conversation with the candidate should end. Always use it "
                            "when the candidate says they are not interested, took another job, asks to stop, or says "
                            "it is the wrong number.",
                get_session_id=lambda: self.current_session_id,
            ),
            StructuredTool.from_function(
                func=lambda job_code: self._choose_job(self.current_session_id, job_code), name=JOB_TOOL,
                args_schema=ChooseJob,
                description="Use when the candidate names the job they apply for, or another job, before any other "
                            "tool. The open jobs (code: title):\n"
                            + "\n".join(job.line() for job in JOBS.values())),
        ]
        super().__init__(tools=tools, system_prompt=SYSTEM_PROMPT)

    @property
    def current_session_id(self):
        """The session of the turn that runs in this thread (handle_turn)."""
        return self._turn.get()[0]

    @property
    def current_timestamp(self):
        """When the SMS of the turn that runs in this thread was sent."""
        return self._turn.get()[1]

    def handle_turn(self, session_id, text, timestamp):
        """One turn for `session_id`: the model answers, consulting the Advisors it needs; the action is decided from
        every Advisor it consulted (not only the first). The calendar follows the SMS: an agreed slot is booked here,
        by the Main Agent, only if the SMS confirms it, and a booked slot is released if the SMS says there will be
        no interview. `timestamp` is when `text` was sent (a datetime)."""
        self._turn.set((session_id, timestamp))   # this thread's turn; LangChain copies the context into the tools
        response = self.runnable.invoke({"input": text, "job": self._job_text(session_id)},
                                        config={"configurable": {"session_id": session_id}})

        consulted = [action.tool for action, _ in response.get("intermediate_steps", [])]
        reply_text = response["output"]
        # each Advisor stashes its structured verdict for this session (None if it failed)
        scheduling = self.scheduling_advisor.get_last_result(session_id) if SCHEDULING_TOOL in consulted else None
        exit_verdict = self.exit_advisor.get_last_result(session_id) if EXIT_TOOL in consulted else None

        # no SMS: the model kept calling tools, or wrote nothing (an empty bubble in the app). It writes it from the
        # Advisors' answers, before the calendar reads it
        if reply_text.startswith(STOPPED) or not reply_text.strip():
            reply_text = self._rewrite(session_id, text, self._advice(scheduling=scheduling, exit=exit_verdict))

        agreed = slot_of(scheduling) if scheduling is not None and scheduling.confirmed else None
        held = self.booked.get(session_id)   # the slot this candidate booked before
        # with nothing agreed or booked, an SMS that neither offers times nor asks may still say that there will be no
        # interview: hate speech before any booking got "There will be no interview", and the conversation went on
        # (bug report of 10.12, section 8)
        offers = scheduling is not None and bool(scheduling.proposed_slots)
        says = self._what_the_sms_says(reply_text) \
            if agreed or held or not (offers or asks_a_question(reply_text)) else None

        action, note = Action.CONTINUE, None
        by_the_calendar = stopped = booked_now = False   # it ends with a booking or a cancellation / a stop / booked
        if says == "cancelled":   # e.g. "I can't confirm this interview given your threat": nothing stays booked
            action, note, by_the_calendar = Action.END, self._cancel(session_id), True
        elif agreed and (says == "booked" or agreed == held):
            booked, note = self._book(session_id, scheduling)
            if booked:
                action, by_the_calendar, booked_now = Action.END, True, True
            else:   # taken by someone else since the Advisor checked it: offer the nearest free times instead
                scheduling = self._ask_scheduling_again(session_id)
                action = Action.SCHEDULE if scheduling is not None and scheduling.proposed_slots else Action.CONTINUE
                reply_text = self._rewrite(session_id, text, "The time the candidate chose was just taken by someone "
                                           "else. " + self._advice(scheduling=scheduling))
        elif agreed:   # the SMS asks first ("shall I book it?"): the time is still on offer
            action, note = Action.SCHEDULE, f"{agreed} not booked: the SMS did not confirm it"
        elif scheduling is not None and scheduling.proposed_slots:
            action = Action.SCHEDULE   # times were offered (sms_conversations.json labels this turn "schedule")
        elif scheduling is not None and scheduling.status in ("not qualified", "wants to stop"):
            # no work of their own with the position's main skill after two questions: the SMS declines politely. "wants to stop": not
            # interested any more, took another job, or asked to stop (bug 18: it stayed open without the Exit Advisor)
            action, stopped = Action.END, scheduling.status == "wants to stop"
        elif exit_verdict is not None and exit_verdict.should_end:
            action = Action.END
        elif (exit_verdict is not None or not consulted) and self._asks_to_stop(text):
            action, stopped, note = Action.END, True, "the candidate asked to stop, or it is the wrong number"

        # An SMS that ends the conversation asks the candidate nothing (Codex review, bug 7). One that asks shows that
        # the conversation goes on ("I have no calls on Thursday" got an End from the Exit Advisor), so it stays open.
        # A candidate who asked to stop is not asked anything, and neither is one who has just booked: the SMS is
        # written again. A cancellation ends it as it is
        if action == Action.END and asks_a_question(reply_text) and (booked_now or not by_the_calendar):
            if stopped:
                reply_text = self._rewrite(session_id, text, GOODBYE)
            elif booked_now:
                reply_text = self._rewrite(session_id, text, BOOKED.format(time=scheduling.reply_text))
            else:
                action, note = Action.CONTINUE, "the SMS asks the candidate something, so the conversation goes on"

        self._note_the_calendar(session_id, held)

        reasoning = "; ".join(filter(None, [
            f"job: {self._job(session_id).code}",
            f"advisors consulted: {', '.join(consulted) or 'none'}",
            scheduling and f"scheduling: {scheduling.status or scheduling.decision}",
            exit_verdict and f"exit: {exit_verdict.reply_text}",
            note,
        ]))
        return AgentDecision(action=action, reply_text=reply_text, reasoning=reasoning)

    def _job(self, session_id):
        """The job of the conversation: the one the candidate chose, or DEFAULT_JOB."""
        return JOBS.get(self.jobs.get(session_id), DEFAULT_JOB)

    def _job_text(self, session_id):
        """The conversation's job for the prompt: 'Python Developer (code Python Dev, main skill Python, ...)'"""
        job = self._job(session_id)
        return f"{job.title} (code {job.code}, main skill {job.skill}, technologies {job.stack})"

    def _choose_job(self, session_id, job_code):
        """choose_job: the conversation is about this job from now on. A candidate with a booked interview keeps its
        job: the interview is in that job's calendar, and a conversation has one interview."""
        job, current, held = JOBS[job_code], self._job(session_id), self.booked.get(session_id)
        if job != current and held:
            return (f"Not changed: the candidate has an interview for the {current.title} job, booked for {held}. "
                    "A conversation has one interview.")
        if job != current:
            self.jobs[session_id] = job.code
            self.scheduling_advisor.forget(session_id)   # experience is asked about again, for this job's skill
        return json.dumps({"job": job.title, "main_skill": job.skill, "technologies": job.stack,
                           "note": "The advisors now answer about this job."})

    def _book(self, session_id, result):
        """Books the agreed slot, in the calendar of the conversation's job. Returns (True if the candidate holds it
        now, a note for the reasoning). If the candidate moved the interview, the slot they booked before is released."""
        slot = slot_of(result)
        previous = self.booked.get(session_id)
        position = self._job(session_id).code
        if slot == previous:
            return True, f"{slot} was already booked by this candidate"   # e.g. "thanks!" after the booking
        if not book_slot(result.confirmed_date, result.confirmed_time, position=position):
            return False, f"{slot} was taken meanwhile"
        if previous:
            old = datetime.strptime(previous, "%Y-%m-%d %H:%M")
            release_slot(old.date(), old.time(), position=position)
        self.booked[session_id] = slot
        return True, f"booked {slot}" + (f", released {previous}" if previous else "")

    def _note_the_calendar(self, session_id, held):
        """What this turn did in the calendar, as a system message in the Main Agent's own history (the candidate
        never sees it), so the next turns know the booked slot itself and not only the SMS's words about it."""
        now = self.booked.get(session_id)
        if now == held:
            return
        notes = [f"released {held}"] if held else []
        notes += [f"booked {now}"] if now else []
        self._get_history(session_id).add_message(
            SystemMessage(content=f"[Calendar: the interview of this candidate was {' and '.join(notes)}.]"))

    def _cancel(self, session_id):
        """The SMS says there will be no interview: the slot the candidate booked goes back to the calendar."""
        previous = self.booked.pop(session_id, None)
        if previous is None:
            return "the SMS says there is no interview; nothing was booked"
        old = datetime.strptime(previous, "%Y-%m-%d %H:%M")
        release_slot(old.date(), old.time(), position=self._job(session_id).code)
        return f"the SMS cancels the interview: released {previous}"

    def _what_the_sms_says(self, sms):
        """booked, cancelled or other: what the SMS tells the candidate about the interview (BOOKING_QUESTION)."""
        answer = self.llm.invoke(BOOKING_QUESTION.format(sms=sms)).content.strip().lower()
        return "booked" if answer.startswith("book") else "cancelled" if answer.startswith("cancel") else "other"

    def _asks_to_stop(self, text):
        """True if the candidate's message asks to stop the messages or leave, or says it is the wrong number."""
        return self.llm.invoke(STOP_QUESTION.format(sms=text)).content.strip().lower().startswith("yes")

    def _ask_scheduling_again(self, session_id):
        """The slot is no longer free, so the Scheduling Advisor now offers the nearest free ones."""
        self.scheduling_advisor.new_turn(session_id)
        self.scheduling_advisor.ask("", session_id=session_id)
        return self.scheduling_advisor.get_last_result(session_id)

    @staticmethod
    def _advice(**results):
        """The Advisors' answers as text for the model."""
        answers = {name: r.model_dump(mode="json") for name, r in results.items() if r is not None}
        if not answers:   # no Advisor was consulted
            return "Write a short SMS that answers the candidate's last message."
        return "Write the SMS to the candidate from these advisors' answers: " + json.dumps(answers)

    def _rewrite(self, session_id, text, facts):
        """The model (without tools) writes this turn's SMS again from `facts`, in the candidate's language, and the
        new SMS replaces the old reply in the conversation history."""
        history = self._get_history(session_id).messages
        earlier = history[:-2] if history and history[-1].type == "ai" else history   # without this turn
        messages = self.prompt.format_messages(history=earlier, input=f"{text}\n\n[{facts}]", agent_scratchpad=[],
                                               job=self._job_text(session_id))
        reply = self.llm.invoke(messages).content
        if history and history[-1].type == "ai":
            history[-1] = AIMessage(content=reply)
        return reply

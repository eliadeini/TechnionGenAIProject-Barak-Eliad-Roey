"""Entry point of the SMS recruiting chatbot: the conversation store, the three Advisors and the MainAgent.
The Streamlit UI calls `warm_up` once and `handle_message` for every SMS; `python -m app.main` chats in the terminal."""
import threading
from datetime import datetime

from app.exit_advisor.exit_advisor import ExitAdvisor   # imports app.advisors_common, which loads .env first
from app.embedding.embedding import build_store
from app.info_advisor.info_advisor import InfoAdvisor
from app.jobs import DEFAULT_JOB, JOBS
from app.main_agent.main_agent import MainAgent
from app.scheduling_advisor.scheduling_advisor import SchedulingAdvisor, SqlServerCalendar


class ConversationStore:
    """session_id -> the turns of the conversation (the format of sms_conversations.json), the booked slot and the
    job. The Main Agent passes an Advisor only its own question, so every Advisor reads the conversation from here."""

    def __init__(self):
        self.conversations = {}   # session_id -> [{"speaker", "text", "timestamp_utc"}, ...]
        self.booked = {}          # session_id -> "YYYY-MM-DD HH:MM", in the calendar of the conversation's job
        self.jobs = {}            # session_id -> the code of the job the candidate chose (the Main Agent's choose_job)

    def turns(self, session_id):
        return self.conversations.setdefault(session_id, [])

    def job(self, session_id):
        """The job of the conversation: the one the candidate chose, or DEFAULT_JOB."""
        return JOBS.get(self.jobs.get(session_id), DEFAULT_JOB)

    def add(self, session_id, speaker, text, time):
        # the time as sent (local in the app); the Z only keeps the format of sms_conversations.json
        self.turns(session_id).append({"speaker": speaker, "text": text, "timestamp_utc": f"{time:%Y-%m-%dT%H:%M:%S}Z"})


store = ConversationStore()
_agent = None
_build_lock = threading.Lock()   # warm_up and the first turn can reach build() together
# one turn at a time per conversation, and conversations side by side: the agents keep what belongs to a turn in a
# ContextVar, so two candidates do not mix (bug report, bug 20: one lock for everyone, so each waited for OpenAI's
# answer to the others)
_session_locks = {}
_session_locks_lock = threading.Lock()


def session_lock(session_id):
    """The lock of one conversation: its turns follow each other, as SMS do."""
    with _session_locks_lock:
        return _session_locks.setdefault(session_id, threading.Lock())


def build():
    """The Advisors and the MainAgent, built once per process."""
    global _agent
    with _build_lock:
        if _agent is None:
            # booked: the Main Agent books and releases, the Scheduling Advisor reads the candidate's slot
            _agent = MainAgent(ExitAdvisor(memory=store), SchedulingAdvisor(memory=store), InfoAdvisor(memory=store),
                               booked=store.booked, jobs=store.jobs)
    return _agent


def warm_up():
    """Once, before the first SMS: builds the agents, makes sure the calendar (SQL Server, or the SQLite file of
    app/tools/calendar_tools.py where there is none) has the days the search covers (DAYS_AHEAD from today;
    db_Tech.sql holds 2024 only), brings the job description's chunks in Chroma up to date (a new server, such as
    Streamlit Community Cloud, embeds them here; elsewhere only what changed) and loads the local Exit Advisor model,
    so the first candidate does not wait."""
    agent = build()
    if isinstance(agent.scheduling_advisor.db, SqlServerCalendar):
        SqlServerCalendar.extend()
    build_store()
    agent.exit_advisor.load_model()


def handle_message(session_id: str, text: str, timestamp):
    """One turn of the conversation; returns the AgentDecision (action and reply). `timestamp` is when `text` was sent:
    it is saved with the message, so the Scheduling Advisor reads "next Friday" from the time of the conversation."""
    with session_lock(session_id):
        agent = build()
        for advisor in (agent.exit_advisor, agent.scheduling_advisor, agent.info_advisor):
            advisor.new_turn(session_id)   # an answer of the previous turn is not an answer of this one
        store.add(session_id, "candidate", text, timestamp)
        history = agent._get_history(session_id).messages   # the MainAgent's own copy of the conversation
        saved = len(history)
        try:
            decision = agent.handle_turn(session_id, text, timestamp)
        except Exception:
            store.turns(session_id).pop()   # the turn failed: the candidate can send the message again
            del history[saved:]   # its executor may have finished and saved the SMS and a reply never sent
            raise
        store.add(session_id, "recruiter", decision.reply_text, timestamp)
        return decision


def main():
    """A terminal chat for manual testing; every message is sent now."""
    warm_up()
    print("Write an SMS as the candidate (an empty line ends).")
    while text := input("> ").strip():
        decision = handle_message("terminal", text, datetime.now())
        print(f"[{decision.action.value}] {decision.reply_text}")


if __name__ == "__main__":
    main()

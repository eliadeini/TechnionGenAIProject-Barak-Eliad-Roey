"""Entry point of the SMS recruiting chatbot: the conversation store, the three Advisors and the MainAgent.
The Streamlit UI calls `warm_up` once and `handle_message` for every SMS; `python -m app.main` chats in the terminal."""
import threading
from datetime import datetime

from app.exit_advisor.exit_advisor import ExitAdvisor   # imports app.advisors_common (prepare_skeleton_imports)
from app.info_advisor.info_advisor import InfoAdvisor
from app.main_agent.main_agent import MainAgent   # importable only after app.advisors_common
from app.scheduling_advisor.scheduling_advisor import SchedulingAdvisor


class ConversationStore:
    """session_id -> the turns of the conversation (the format of sms_conversations.json), and the booked slot.
    The Main Agent passes an Advisor only its own question, so every Advisor reads the conversation from here."""

    def __init__(self):
        self.conversations = {}   # session_id -> [{"speaker", "text", "timestamp_utc"}, ...]
        self.booked = {}          # session_id -> "YYYY-MM-DD HH:MM"

    def turns(self, session_id):
        return self.conversations.setdefault(session_id, [])

    def add(self, session_id, speaker, text, time):
        self.turns(session_id).append({"speaker": speaker, "text": text, "timestamp_utc": f"{time:%Y-%m-%dT%H:%M:%S}Z"})


store = ConversationStore()   # every Advisor reads the whole conversation of its session from here
_agent = None
_lock = threading.Lock()      # one turn at a time: the Main Agent keeps the session of the current turn in itself


def build():
    """The Advisors and the MainAgent, built once per process."""
    global _agent
    if _agent is None:
        _agent = MainAgent(ExitAdvisor(memory=store), SchedulingAdvisor(memory=store), InfoAdvisor(memory=store))
    return _agent


def warm_up():
    """Builds the agents and loads the local Exit Advisor model before the first SMS, so the first candidate does not
    wait for the loading."""
    build().exit_advisor.load_model()


def handle_message(session_id: str, text: str, timestamp):
    """One turn of the conversation; returns the AgentDecision (action and reply). `timestamp` is when `text` was sent:
    it is saved with the message, so the Scheduling Advisor reads "next Friday" from the time of the conversation."""
    with _lock:
        agent = build()
        for advisor in (agent.exit_advisor, agent.scheduling_advisor, agent.info_advisor):
            advisor.new_turn(session_id)   # an answer of the previous turn is not an answer of this one
        store.add(session_id, "candidate", text, timestamp)
        try:
            decision = agent.handle_turn(session_id, text, timestamp)
        except Exception:
            store.turns(session_id).pop()   # the turn failed: the candidate can send the message again
            raise
        store.add(session_id, "recruiter", decision.reply_text, timestamp)

        # the slot the Main Agent booked in this turn stays this candidate's, also if they write again
        result = agent.scheduling_advisor.get_last_result(session_id)
        if decision.action.value == "end" and result is not None and result.confirmed:
            store.booked[session_id] = f"{result.confirmed_date} {result.confirmed_time:%H:%M}"
        return decision


def main():
    """A terminal chat for manual testing; every message is sent now."""
    print("Write an SMS as the candidate (an empty line ends).")
    while text := input("> ").strip():
        decision = handle_message("terminal", text, datetime.now())
        print(f"[{decision.action.value}] {decision.reply_text}")


if __name__ == "__main__":
    main()

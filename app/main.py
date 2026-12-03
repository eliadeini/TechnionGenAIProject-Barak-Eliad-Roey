"""Composition root for the SMS recruiting chatbot.

Wires together the per-session memory store, the three Advisors, and the MainAgent, and exposes a single entry
point -- `handle_message` -- that both the Streamlit UI and tests call into (and `warm_up`, which the UI calls
once). This file stays thin: no prompts and no routing logic -- that lives in app.main_agent and the Advisors.
"""
import threading
from datetime import datetime

from app.advisors_common import ConversationStore
from app.exit_advisor.exit_advisor import ExitAdvisor
from app.info_advisor.info_advisor import InfoAdvisor
from app.main_agent.main_agent import MainAgent   # importable after app.advisors_common (prepare_skeleton_imports)
from app.scheduling_advisor.scheduling_advisor import SchedulingAdvisor

memory = ConversationStore()   # every Advisor reads the whole conversation of its session from here
_agent = None
_lock = threading.Lock()       # one turn at a time: the Main Agent keeps the session of the current turn in itself


def build():
    """The Advisors and the MainAgent, built once per process."""
    global _agent
    if _agent is None:
        _agent = MainAgent(ExitAdvisor(memory=memory), SchedulingAdvisor(memory=memory), InfoAdvisor(memory=memory))
    return _agent


def warm_up():
    """Builds the agents and loads the local Exit Advisor model, so the first SMS does not wait for it."""
    build().exit_advisor.predict_text("Candidate: hi")


def handle_message(session_id: str, text: str, timestamp):
    """Handle one turn of the conversation for `session_id`.

    `timestamp` is when `text` was sent -- Streamlit's "now" for live use, or a turn's timestamp_utc when
    replaying sms_conversations.json for evaluation. Passed straight through to MainAgent.handle_turn, and saved
    with the message, so the Scheduling Advisor finds "next Friday" from the time of the conversation.

    Returns an AgentDecision (see app.schemas) with the chosen action (continue / end / schedule) and the reply.
    """
    with _lock:
        agent = build()
        for advisor in (agent.exit_advisor, agent.scheduling_advisor, agent.info_advisor):
            advisor.new_turn(session_id)   # an answer of the previous turn is not an answer of this one
        memory.add(session_id, "candidate", text, timestamp)
        try:
            decision = agent.handle_turn(session_id, text, timestamp)
        except Exception:
            memory.turns(session_id).pop()   # the turn failed: the candidate can send the message again
            raise
        memory.add(session_id, "recruiter", decision.reply_text, timestamp)

        # the slot the Main Agent booked in this turn stays this candidate's, also if they write again
        result = agent.scheduling_advisor.get_last_result(session_id)
        if decision.action.value == "end" and result is not None and result.confirmed:
            memory.booked[session_id] = f"{result.confirmed_date} {result.confirmed_time:%H:%M}"
        return decision


def main():
    """Simple terminal loop for manual testing: the time of every message is now."""
    session_id = "terminal"
    print("Write an SMS as the candidate (an empty line ends).")
    while text := input("> ").strip():
        decision = handle_message(session_id, text, datetime.now())
        print(f"[{decision.action.value}] {decision.reply_text}")


if __name__ == "__main__":
    main()

"""Composition root for the SMS recruiting chatbot.

Wires together the per-session memory store, the three Advisors and the MainAgent, and exposes the entry
point -- `handle_message` -- that both the Streamlit UI and tests call into (and `warm_up`, which the UI
calls once when it starts). This file stays thin: no prompts and no routing logic -- that all lives
in app.main_agent and the advisor folders.
"""
import threading
from functools import lru_cache

# Streamlit runs every browser session in its own thread, and all of them share the one MainAgent below,
# which keeps the session of the current turn in its fields: one turn at a time.
TURN_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def get_main_agent():
    """Built once per process: the Exit Advisor loads its local model on its first call."""
    from app.exit_advisor.exit_advisor import ExitAdvisor
    from app.info_advisor.info_advisor import InfoAdvisor
    from app.main_agent.main_agent import MainAgent
    from app.memory import ConversationStore
    from app.scheduling_advisor.scheduling_advisor import SchedulingAdvisor

    memory = ConversationStore()   # one store: the Main Agent and every Advisor read the same conversations
    return MainAgent(ExitAdvisor(memory=memory), SchedulingAdvisor(memory=memory), InfoAdvisor(memory=memory), memory=memory)


def warm_up():
    """Builds the agents, the job description's vector store and the local Exit Advisor model now (the UI calls it
    once when it starts), so the first message does not wait for them."""
    from app.embedding.embedding import build_collection, embed

    with TURN_LOCK:
        build_collection()
        embed(["Hi"])   # one tiny request: an empty or wrong key stops the start also when the vector store exists
        get_main_agent().exit_advisor.predict_text("Candidate: Hi")


def handle_message(session_id: str, text: str, now=None):
    """Handle one turn of the conversation for `session_id`.

    Returns an AgentDecision (see app.schemas) with the chosen action
    (continue / end / schedule) and the reply text to send back.
    """
    with TURN_LOCK:
        return get_main_agent().handle_turn(session_id, text, now)


def main():
    """Simple terminal loop for manual testing.  Run:  python -m app.main"""
    print("Type a message as the candidate. An empty line quits.")
    while text := input("Candidate: ").strip():
        decision = handle_message("terminal", text)
        print(f"Recruiter: {decision.reply_text}   [{decision.action.value}]")
        if decision.needs_human:
            print("A recruiter took over this conversation.")
        if decision.action.value == "end" or decision.needs_human:
            break


if __name__ == "__main__":
    main()

"""Composition root for the SMS recruiting chatbot.

Wires together config, the per-session memory store, the three Advisors,
and the MainAgent, and exposes a single entry point -- `handle_message` --
that both the Streamlit UI and tests call into. This file should stay thin:
no prompts, no LLM client construction, no routing logic -- that all lives
in app.main_agent / app.advisors.
"""

# TODO: from app.config import ...
# TODO: from app.exit_advisor.exit_advisor import ExitAdvisor
# TODO: from app.scheduling_advisor.scheduling_advisor import SchedulingAdvisor
# TODO: from app.info_advisor.info_advisor import InfoAdvisor
# TODO: from app.main_agent.main_agent import MainAgent


def handle_message(session_id: str, text: str, timestamp):
    """Handle one turn of the conversation for `session_id`.

    `timestamp` is when `text` was sent -- Streamlit's "now" for live use,
    or a turn's timestamp_utc when replaying sms_conversations.json for
    evaluation. Passed straight through to MainAgent.handle_turn, which
    needs it for the Scheduling Advisor's relative-date inference.

    Returns an AgentDecision (see app.schemas) with the chosen action
    (continue / end / schedule) and the reply text to send back.
    """
    # TODO: construct the advisors + MainAgent (or receive them via
    # dependency injection) and delegate to MainAgent.handle_turn(session_id,
    # text, timestamp).
    raise NotImplementedError


def main():
    """Simple terminal loop for manual testing before Streamlit exists."""
    # TODO: read input() in a loop, call handle_message(), print the reply.
    pass


if __name__ == "__main__":
    main()

"""app.main, the entry point of the UI and the terminal. A fake Main Agent: no API key, no local model."""
import threading
import time

import app.main


class SlowAgent:
    """Records which turns run at the same moment."""

    def __init__(self):
        self.running, self.overlaps, self.turns = 0, 0, []

    def handle_turn(self, session_id, text, now=None):
        self.running += 1
        self.overlaps += self.running > 1
        time.sleep(0.05)   # a turn waits for the model, so another thread could start meanwhile
        self.turns.append((session_id, text, now))
        self.running -= 1
        return f"reply to {session_id}"


def test_handle_message_passes_the_turn_to_the_main_agent(monkeypatch):
    agent = SlowAgent()
    monkeypatch.setattr(app.main, "get_main_agent", lambda: agent)
    assert app.main.handle_message("candidate-1", "Hi", now="2024-04-03 15:12") == "reply to candidate-1"
    assert agent.turns == [("candidate-1", "Hi", "2024-04-03 15:12")]


def test_one_turn_at_a_time(monkeypatch):
    """Streamlit runs every browser session in its own thread, and they share one MainAgent."""
    agent = SlowAgent()
    monkeypatch.setattr(app.main, "get_main_agent", lambda: agent)
    threads = [threading.Thread(target=app.main.handle_message, args=(f"candidate-{i}", "Hi")) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert len(agent.turns) == 4 and agent.overlaps == 0

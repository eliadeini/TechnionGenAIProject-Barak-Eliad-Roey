"""The per-session memory store of the system, and the one text format of a conversation.

The Main Agent and the three Advisors share one store: every Advisor reads the complete
conversation of the session it was consulted for, in the format of sms_conversations.json,
not a summary written by the Main Agent's LLM.
"""
from datetime import datetime


def format_history(conversation):
    """sms_conversations.json turns -> 'Recruiter: ...' lines, the input of every Advisor. A string passes as is."""
    if isinstance(conversation, str):
        return conversation
    return "\n".join(f'{t["speaker"].capitalize()}: {t["text"]}' for t in conversation)


def conversation_time(conversation):
    """The time of the last message. The Scheduling Advisor finds "next Friday" from it."""
    return datetime.fromisoformat(conversation[-1]["timestamp_utc"].rstrip("Z"))


class ConversationStore:
    """session_id -> the turns of the conversation, and the slot the candidate booked."""

    def __init__(self):
        self.conversations = {}   # session_id -> [{"speaker", "text", "timestamp_utc"}, ...]
        self.booked = {}          # session_id -> "YYYY-MM-DD HH:MM"
        self.handed_off = set()   # sessions a recruiter took over: the bot no longer answers them

    def turns(self, session_id):
        return self.conversations.setdefault(session_id, [])

    def add(self, session_id, speaker, text, time):
        self.turns(session_id).append({"speaker": speaker, "text": text, "timestamp_utc": f"{time:%Y-%m-%dT%H:%M:%S}Z"})

    def load(self, session_id, turns):
        """Puts an existing conversation into the store (used by the evaluation)."""
        self.conversations[session_id] = [dict(t) for t in turns]
        self.handed_off.discard(session_id)

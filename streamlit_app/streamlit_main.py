"""Streamlit UI for the SMS recruiting chatbot PoC.

Substitutes for the SMS channel. The candidate starts the conversation: with an SMS, or with the registration
form (the "Fill Registration Form" start of the workflow diagram), which writes their first SMS.
Every message goes to app.main.handle_message.
Run:  streamlit run streamlit_app/streamlit_main.py
"""
import os
import sqlite3
import sys
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # streamlit runs this file as a script

# Streamlit Community Cloud runs Debian 11, whose SQLite is 3.34: Chroma needs 3.35 and the calendar's unixepoch()
# needs 3.38. pysqlite3-binary (in both requirements files, Linux only) brings a newer one; Windows and macOS have one.
if sqlite3.sqlite_version_info < (3, 38):
    import pysqlite3
    sys.modules["sqlite3"] = pysqlite3

# Streamlit Community Cloud keeps the key in the app's Secrets, locally it is in .env (read by app.consts)
try:
    for key in ("OPENAI_API_KEY", "EXIT_DTYPE"):
        if key not in os.environ and key in st.secrets:
            os.environ[key] = st.secrets[key]
except FileNotFoundError:   # no secrets.toml: running locally
    pass

from app.main import handle_message, memory, warm_up  # noqa: E402

MAX_MESSAGES = 30   # a public demo spends the API budget: 15 turns per conversation

st.set_page_config(page_title="Recruiting Chatbot", page_icon="💬")
st.title("Recruiting Chatbot")
st.caption("Python Developer position at Tech. You are the candidate: write the first SMS, or fill the registration form.")
st.caption("A demo: the messages go to the OpenAI API. Do not write personal details.")


@st.cache_resource(show_spinner="Loading the agents and the local Exit Advisor model (once per server)...")
def load_agents():
    warm_up()


try:
    load_agents()
except Exception:   # e.g. a missing or wrong OPENAI_API_KEY, or the local Exit Advisor model did not load
    traceback.print_exc()   # the details go to the server log (they are not shown: an OpenAI error quotes part of the key)
    st.error("The chatbot could not start (the error is in the server log). Usually it is OPENAI_API_KEY: the .env "
             "file locally, the app's Secrets on the cloud. It can also be the local Exit Advisor model.")
    st.stop()

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())   # one conversation per browser session
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role": "user" | "assistant", "content": str, "decision": dict}, ...]


def israel_now():
    """Israel time, also on a cloud server whose clock is UTC."""
    return datetime.now(ZoneInfo("Asia/Jerusalem")).replace(tzinfo=None, second=0, microsecond=0)


# ---------- sidebar: the time of the conversation, and a new conversation ----------
with st.sidebar:
    st.header("Conversation settings")
    st.write("The Scheduling Advisor counts the free slots from this time: now by default, "
             "or a day in 2024 for the time of the course's conversations.")
    # a fixed default: one that changes on every rerun would reset the widgets. The first SMS of a conversation
    # moves it to its own time (below)
    start = st.session_state.setdefault("start", israel_now())
    day = st.date_input("Date", value=start.date())
    hour = st.time_input("Time", value=start.time())
    if st.button("New conversation"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()
    # a candidate sees only the SMS; the demo can show which advisors decided every turn
    show_details = st.toggle("Show the agents' work", value=False)
    st.metric("Messages", f"{len(st.session_state.messages)} / {MAX_MESSAGES}")


def show_text(text):
    """Markdown reads $...$ as math: "$100 or $120" would lose its dollar signs."""
    st.markdown(text.replace("$", "\\$"))


def show_decision(decision):
    """The action of the turn and the advisors behind it."""
    if decision.get("booked_slot"):
        st.success(f"Interview booked: {decision['booked_slot']}")
    if decision.get("needs_human"):
        st.warning("A recruiter will take over this conversation.")
    if not show_details:
        return
    with st.expander(f"Action: {decision['action']}"):
        show_text(f"Reasoning: {decision.get('reasoning') or ''}")


def registration_sms():
    """The registration form writes the candidate's first SMS; the agents read it like any other SMS."""
    with st.expander("Or fill the registration form"):
        with st.form("registration"):
            name = st.text_input("First name or nickname", max_chars=40)
            years = st.number_input("Years of Python experience (optional)", min_value=0, max_value=50, value=None)
            built = st.text_input("What have you built with Python? (optional)", max_chars=200)
            if st.form_submit_button("Send"):
                if name.strip():   # an empty field adds nothing: the agents ask about the experience
                    experience = (f"I have {years} year{'' if years == 1 else 's'} of Python experience."
                                  if years is not None else "")
                    return " ".join(part for part in (f"Hi, I'm {name.strip()}.", experience, built.strip()) if part)
                st.warning("Please write a first name or a nickname.")
    return None


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        show_text(message["content"])
        if message.get("decision"):
            show_decision(message["decision"])

# after a hand-off the recruiter writes, not the bot: the conversation is closed here
handed_off = any(m.get("decision", {}).get("needs_human") for m in st.session_state.messages)
at_limit = len(st.session_state.messages) >= MAX_MESSAGES
if handed_off:
    st.info("A recruiter took over this conversation. Press New conversation to start again.")
elif at_limit:
    st.info(f"The demo stops at {MAX_MESSAGES} messages. Press New conversation to start again.")
form_text = registration_sms() if not st.session_state.messages else None
typed_text = st.chat_input("Type an SMS...", max_chars=500, disabled=handed_off or at_limit)

if user_text := typed_text or form_text:
    st.session_state.messages.append({"role": "user", "content": user_text})
    when = datetime.combine(day, hour)
    if when == start and len(st.session_state.messages) == 1:   # the default kept at the first SMS: now
        when = st.session_state.start = israel_now()
    with st.chat_message("user"):
        show_text(user_text)
    with st.chat_message("assistant"):
        with st.spinner("Consulting the advisors..."):
            try:
                booked_before = memory.booked.get(st.session_state.session_id)
                decision = handle_message(st.session_state.session_id, user_text, when)
                details = decision.model_dump(mode="json")
                booked_now = memory.booked.get(st.session_state.session_id)
                details["booked_slot"] = booked_now if booked_now != booked_before else None   # booked in this turn
                # saved before anything is drawn: a click during the turn reruns the page, and the reply must stay
                st.session_state.messages.append({"role": "assistant", "content": decision.reply_text,
                                                  "decision": details})
            except Exception:   # e.g. a timeout of the OpenAI API
                traceback.print_exc()   # the details go to the server log
                st.session_state.messages.pop()   # the agents dropped it too: the candidate can send it again
                st.error("Something went wrong, and the message was not sent. Please send it again.")
                st.stop()
    st.rerun()   # draw the conversation from the saved messages, with the counter and the input state

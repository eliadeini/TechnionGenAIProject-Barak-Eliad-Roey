"""Streamlit UI of the SMS recruiting chatbot, in place of the SMS channel. The candidate writes the first SMS, and
every message goes to app.main.handle_message.
Run:  streamlit run streamlit_app/streamlit_main.py"""
import sys
import traceback
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:   # streamlit runs this file as a script, and again on every rerun
    sys.path.insert(0, ROOT)

from app.main import handle_message, store, warm_up  # noqa: E402

MAX_MESSAGES = 30   # a public demo spends the API budget: 15 turns per conversation

st.set_page_config(page_title="Recruiting Chatbot", page_icon="💬")

# A WhatsApp look. light-dark(light, dark) takes WhatsApp's color for the page's light or dark theme. The candidate's
# bubbles go to the right, and a paragraph's direction follows its first letter, Hebrew or English
st.markdown("""<style>
.stApp, [data-testid="stHeader"], [data-testid="stBottom"] > div {background: light-dark(#ECE5DD, #0B141A)}
.stApp h1 {background: light-dark(#075E54, #202C33); color: #FFFFFF; padding: 12px 16px; border-radius: 8px}
[data-testid="stChatMessage"] {background: light-dark(#FFFFFF, #202C33); width: fit-content; max-width: 80%;
    padding: 6px 12px; border-radius: 8px; box-shadow: 0 1px 1px rgba(0, 0, 0, 0.15)}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {background: light-dark(#DCF8C6, #005C4B);
    margin-left: auto}
[data-testid^="stChatMessageAvatar"] {display: none}
[data-testid="stChatMessageContent"] p {unicode-bidi: plaintext; text-align: start}
</style>""", unsafe_allow_html=True)

st.title("Recruiting Chatbot")
st.caption("Python Developer position at Tech. You are the candidate: write the first SMS.")
st.caption("A demo: the messages go to the OpenAI API. Do not write personal details.")


@st.cache_resource(show_spinner="Loading the agents and the local Exit Advisor model (once per server)...")
def load_agents():
    warm_up()


try:
    load_agents()
except Exception:   # e.g. no OPENAI_API_KEY, SQL Server is off, or the local Exit Advisor model did not load
    # the details go to the server log only: an OpenAI error quotes part of the key, and the candidate is not the one
    # who can fix it (bug report, bug 17: the page named OPENAI_API_KEY and the .env file)
    traceback.print_exc()
    print("The chatbot could not start. Usually it is OPENAI_API_KEY in the .env file; it can also be SQL Server "
          "(the calendar) or the local Exit Advisor model.", file=sys.stderr)
    st.error("The chatbot is not available right now. Please try again later.")
    st.stop()

st.session_state.setdefault("session_id", str(uuid.uuid4()))   # one conversation per browser session
st.session_state.setdefault("messages", [])   # [{"role": "user" | "assistant", "content": str, "decision": dict}, ...]


def now():
    """The local time without seconds: st.time_input drops them, and the first SMS checks whether the widgets still
    hold this time."""
    return datetime.now().replace(second=0, microsecond=0)


with st.sidebar:
    st.header("Conversation settings")
    st.write("The Scheduling Advisor counts the free slots from this time: now by default, "
             "or a day in 2024 for the time of the course's conversations.")
    # a fixed default: one that changes on every rerun would reset the widgets. The first SMS of a conversation
    # moves it to its own time (below)
    start = st.session_state.setdefault("start", now())
    day = st.date_input("Date", value=start.date())
    hour = st.time_input("Time", value=start.time())
    if st.button("New conversation"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()
    # a candidate sees only the SMS; the demo can show the action of every turn
    show_details = st.toggle("Show the agents' work", value=False)
    st.metric("Messages", f"{len(st.session_state.messages)} / {MAX_MESSAGES}")


def show_text(text):
    """Markdown reads $...$ as math: "$100 or $120" would lose its dollar signs."""
    st.markdown(text.replace("$", "\\$"))


def show_decision(decision):
    """The slot booked or cancelled in the turn, and with "Show the agents' work" the action and its reasoning."""
    if decision.get("booked_slot"):
        # a day before today is the course's data: book_slot does not write it (app/tools/calendar_tools.py)
        test = " (a test date: the calendar in SQL Server was not changed)" \
            if decision["booked_slot"][:10] < f"{datetime.now():%Y-%m-%d}" else ""
        st.success(f"Interview booked: {decision['booked_slot']}{test}")
    if decision.get("cancelled_slot"):
        st.info(f"Interview cancelled: {decision['cancelled_slot']}")
    if show_details:
        with st.expander(f"Action: {decision['action']}"):
            show_text(f"Reasoning: {decision.get('reasoning') or ''}")


for message in st.session_state.messages:
    if not message["content"].strip():   # an empty reply is not drawn as an empty bubble
        continue
    with st.chat_message(message["role"]):
        show_text(message["content"])
        if message.get("decision"):
            show_decision(message["decision"])

at_limit = len(st.session_state.messages) >= MAX_MESSAGES
if at_limit:
    st.info(f"The demo stops at {MAX_MESSAGES} messages. Press New conversation to start again.")
if user_text := st.chat_input("Type an SMS...", max_chars=500, disabled=at_limit):
    st.session_state.messages.append({"role": "user", "content": user_text})
    if len(st.session_state.messages) == 1:   # the first SMS: the time in the sidebar
        when = datetime.combine(day, hour)
        if when == start:   # the default kept: now
            when = st.session_state.start = now()
        st.session_state.first_sms = (when, datetime.now())   # its time in the conversation, and on the real clock
    else:   # a later SMS: the first one's time plus the real time that passed since it was sent
        first_time, first_sent = st.session_state.first_sms
        when = first_time + (datetime.now() - first_sent)
    with st.chat_message("user"):
        show_text(user_text)
    with st.chat_message("assistant"):
        with st.spinner("Consulting the advisors..."):
            # read before the turn: after a click, Streamlit stops the script at its next st.* call or access to
            # st.session_state, and the result of the turn must be saved before that
            session_id, messages = st.session_state.session_id, st.session_state.messages
            try:
                booked_before = store.booked.get(session_id)
                decision = handle_message(session_id, user_text, when)
                details = decision.model_dump(mode="json")
                booked_now = store.booked.get(session_id)
                details["booked_slot"] = booked_now if booked_now != booked_before else None   # booked in this turn
                details["cancelled_slot"] = booked_before if booked_before and not booked_now else None
                # saved before anything is drawn: a click during the turn reruns the page, and the reply must stay
                messages.append({"role": "assistant", "content": decision.reply_text, "decision": details})
            except Exception:   # e.g. a timeout of the OpenAI API
                traceback.print_exc()   # the details go to the server log
                messages.pop()   # the agents dropped it too: the candidate can send it again
                st.error("Something went wrong, and the message was not sent. Please send it again.")
                st.stop()
    st.rerun()   # draw the conversation from the saved messages, with the counter and the input state

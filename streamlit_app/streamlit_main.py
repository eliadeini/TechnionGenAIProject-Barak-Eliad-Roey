"""Streamlit UI of the SMS recruiting chatbot, in place of the SMS channel. The candidate writes the first SMS, and
every message goes to app.main.handle_message.
Run:  streamlit run streamlit_app/streamlit_main.py
The recruiters' view (a sidebar with the conversation's time, and the action of every turn):
      streamlit run streamlit_app/streamlit_main.py -- --recruiter"""
import sys
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import streamlit as st

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:   # streamlit runs this file as a script, and again on every rerun
    sys.path.insert(0, ROOT)

from app.main import handle_message, store, warm_up  # noqa: E402

MAX_MESSAGES = 30   # every message spends the OpenAI API budget: 15 turns per conversation
# The candidate sees only the SMS (bug report, section א: no demo notes, no sidebar, no view of the agents' work). The
# recruiters' view adds a sidebar (the time of the conversation, a new conversation, the message count) and, under
# every reply, its action and reasoning. Streamlit gives the script the arguments after "--"
RECRUITER_VIEW = "--recruiter" in sys.argv[1:]

st.set_page_config(page_title="Recruiting Chatbot", page_icon="💬")

# Doodles in thin gray lines over the chat's background, as in a WhatsApp chat (drawn here: not WhatsApp's own image).
# Gray at a low opacity is a little lighter than the dark background and a little darker than the light one
DOODLES = quote("""<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" fill="none" stroke="#8A8A8A"
 stroke-opacity="0.16" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
<path d="M20 25h30a6 6 0 0 1 6 6v16a6 6 0 0 1-6 6H34l-8 7v-7h-6a6 6 0 0 1-6-6V31a6 6 0 0 1 6-6z"/>
<path d="M130 40c-4-6-14-4-14 4 0 7 14 15 14 15s14-8 14-15c0-8-10-10-14-4z"/>
<path d="M65 100l4 9 10 1-7 7 2 10-9-5-9 5 2-10-7-7 10-1z"/>
<circle cx="165" cy="120" r="9"/><circle cx="115" cy="165" r="11"/><path d="M115 158v7l5 3"/>
<path d="M15 160l40-15-15 40-6-17zM34 168l21-23"/><path d="M170 62v14M163 69h14"/>
<rect x="148" y="172" width="26" height="18" rx="2"/><path d="M148 174l13 9 13-9"/>
<path d="M95 85V65l14-3v20"/><circle cx="91" cy="85" r="4"/><circle cx="105" cy="82" r="4"/>
</svg>""")

# A WhatsApp look. light-dark(light, dark) takes WhatsApp's color for the page's light or dark theme. The candidate's
# bubbles go to the right, and a paragraph's direction follows its first letter, Hebrew or English. The doodles stay
# in place (fixed) behind the chat and the input, so the two look like one background. The title is a bar at the top
# of the page that stays there when the chat scrolls (sticky), as wide as the screen (out of the page's column by
# 50vw - 50% on each side), its text in line with the chat; 100vw counts the scrollbar too, so the scrolling <main>
# hides what passes the screen's edge. Streamlit's own header lies over the top of the page: it is transparent, and
# the page has no top margin for it
st.markdown("""<style>
.stApp, [data-testid="stBottom"] > div {
    background: url("data:image/svg+xml,DOODLES") fixed light-dark(#ECE5DD, #0B141A)}
[data-testid="stHeader"] {background: transparent}
[data-testid="stMainBlockContainer"] {padding-top: 0}
[data-testid="stElementContainer"]:has(style) {display: none}   /* this <style>: no gap above the title */
[data-testid="stElementContainer"]:has(> [data-testid="stHeading"] h1) {position: sticky; top: 0; z-index: 2}
.stApp h1 {background: light-dark(#075E54, #008069); color: #FFFFFF; margin-bottom: 24px;
    width: 100vw; margin-left: calc(50% - 50vw); padding: 20px calc(50vw - 50% + 16px)}
.stApp main {overflow-x: hidden}
/* The input as in WhatsApp: a white rounded field over the chat's background, and a round green send button */
/* (a long text gets more lines in the field, and the button stays beside it: Streamlit would move the button to a
   line of its own, with a character counter; max_chars still stops the text at 500) */
[data-testid="stChatInput"] > div {background: transparent; border: none; padding: 0}
[data-testid="stChatInput"] > div > div {flex-direction: row !important; flex-wrap: nowrap !important;
    align-items: flex-end; gap: 8px}
[data-testid="stChatInput"] > div > div > div:empty, [data-testid="InputInstructions"] {display: none}
[data-testid="stChatInput"] > div > div > div:has([data-testid="stChatInputSubmitButton"]) {
    flex: 0 0 auto !important; width: auto !important}
[data-testid="stChatInput"] div:has(> [data-testid="stChatInputTextArea"]) {background: light-dark(#FFFFFF, #2A3942);
    border-radius: 24px; padding: 10px 16px; box-shadow: 0 1px 1px rgba(0, 0, 0, 0.15);
    flex: 1 1 0% !important; min-width: 0; margin: 0}
[data-testid="stChatInputSubmitButton"] {width: 48px; height: 48px; border-radius: 50%;
    background: #00A884 !important; color: #FFFFFF !important}
[data-testid="stBottomBlockContainer"] {padding-bottom: 24px}
[data-testid="stChatMessage"] {background: light-dark(#FFFFFF, #202C33); width: fit-content; max-width: 80%;
    padding: 6px 12px; border-radius: 8px; box-shadow: 0 1px 1px rgba(0, 0, 0, 0.15)}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {background: light-dark(#DCF8C6, #005C4B);
    margin-left: auto}
[data-testid^="stChatMessageAvatar"] {display: none}
[data-testid="stChatMessageContent"] p {unicode-bidi: plaintext; text-align: start}
</style>""".replace("DOODLES", DOODLES), unsafe_allow_html=True)

st.title("Recruiting Chatbot")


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


# a fixed default: one that changes on every rerun would reset the widgets. The first SMS of a conversation moves it
# to its own time (below)
start = st.session_state.setdefault("start", now())
if RECRUITER_VIEW:
    with st.sidebar:
        st.header("Conversation settings")
        st.write("The Scheduling Advisor counts the free slots from this time: now by default, "
                 "or a day in 2024 for the time of the course's conversations.")
        day = st.date_input("Date", value=start.date())
        hour = st.time_input("Time", value=start.time())
        if st.button("New conversation"):
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.rerun()
        st.metric("Messages", f"{len(st.session_state.messages)} / {MAX_MESSAGES}")


def show_text(text):
    """Markdown reads $...$ as math: "$100 or $120" would lose its dollar signs."""
    st.markdown(text.replace("$", "\\$"))


def show_decision(decision):
    """The slot booked or cancelled in the turn, and in the recruiters' view the action and its reasoning."""
    if decision.get("booked_slot"):
        # a day before today is the course's data: book_slot does not write it (app/tools/calendar_tools.py)
        test = " (a test date: the calendar in SQL Server was not changed)" \
            if decision["booked_slot"][:10] < f"{datetime.now():%Y-%m-%d}" else ""
        st.success(f"Interview booked: {decision['booked_slot']}{test}")
    if decision.get("cancelled_slot"):
        st.info(f"Interview cancelled: {decision['cancelled_slot']}")
    if RECRUITER_VIEW:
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
# The last reply ended the conversation (end), and the candidate has no booked interview: the input closes (bug report
# of 10.12, section 5). With a booked interview it stays open, so the candidate can move or cancel it
ended = bool(st.session_state.messages) and not store.booked.get(st.session_state.session_id) and \
    (st.session_state.messages[-1].get("decision") or {}).get("action") == "end"
if at_limit:
    st.info(f"This conversation has reached its limit of {MAX_MESSAGES} messages."
            + (" Press New conversation to start again." if RECRUITER_VIEW else ""))
elif ended:
    st.info("This conversation has ended." + (" Press New conversation to start again." if RECRUITER_VIEW else ""))
if user_text := st.chat_input("Type an SMS...", max_chars=500, disabled=at_limit or ended):
    st.session_state.messages.append({"role": "user", "content": user_text})
    if len(st.session_state.messages) == 1:   # the first SMS: now, or in the recruiters' view the time in the sidebar
        when = datetime.combine(day, hour) if RECRUITER_VIEW else start
        if when == start:   # the default kept: now
            when = st.session_state.start = now()
        st.session_state.first_sms = (when, datetime.now())   # its time in the conversation, and on the real clock
    else:   # a later SMS: the first one's time plus the real time that passed since it was sent
        first_time, first_sent = st.session_state.first_sms
        when = first_time + (datetime.now() - first_sent)
    with st.chat_message("user"):
        show_text(user_text)
    with st.chat_message("assistant"):
        with st.spinner(""):   # only the spinner: the candidate does not see the agents' work (section א)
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

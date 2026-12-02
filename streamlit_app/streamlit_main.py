"""Streamlit UI for the SMS recruiting chatbot PoC.

Substitutes for the SMS channel: the candidate always starts the
conversation (no bot-initiated opening message), so this just renders a
chat box and calls app.main.handle_message on each submitted message.
"""

import streamlit as st

# TODO: from app.main import handle_message

st.set_page_config(page_title="Recruiting Chatbot")
st.title("Recruiting Chatbot")

# TODO: decide how session_id is derived -- e.g. a random id generated once
# per browser session (str(uuid.uuid4())) and kept in st.session_state.
if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role": "user" | "assistant", "content": str}, ...]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if user_text := st.chat_input("Type a message..."):
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.write(user_text)

    # TODO: decision = handle_message(st.session_state.session_id, user_text)
    # TODO: reply_text = decision.reply_text
    reply_text = "(placeholder reply -- wire up app.main.handle_message here)"

    st.session_state.messages.append({"role": "assistant", "content": reply_text})
    with st.chat_message("assistant"):
        st.write(reply_text)

"""Streamlit runner for manually testing the response engine.

Clinic picker + lead_id, a "start conversation" action that triggers the proactive greeting before
any user input, then normal chat. Sidebar shows tool-driven state (opening_reason_to_query,
live_concern, handed_off/handoff_reason, ended/end_reason) so tool-calling behaviour is visible.
"""
import streamlit as st

import config
import engine
import store

st.set_page_config(page_title="Iris -- Clinic Counsellor (Phase 1)")

st.title("Iris -- Clinic Counsellor (Phase 1)")

clinic_ids = config.list_clinics()
if not clinic_ids:
    st.error("No clinic configs found in clinics/. Add at least one JSON file there.")
    st.stop()

with st.sidebar:
    st.header("Conversation setup")
    clinic_id = st.selectbox("Clinic", clinic_ids, key="clinic_id")
    lead_id = st.text_input("Lead ID (phone number)", value="+91-9999900000", key="lead_id")
    start_clicked = st.button("Start conversation")

    st.divider()
    st.header("Conversation state")
    state_placeholder = st.empty()


def _render_state(conversation):
    with state_placeholder.container():
        if conversation is None:
            st.caption("No conversation yet.")
            return
        st.markdown(f"**opening_reason_to_query:** {conversation['opening_reason_to_query'] or '_(not captured)_'}")
        st.markdown(f"**live_concern:** {conversation['live_concern'] or '_(none)_'}")
        st.markdown(f"**handed_off:** {conversation['handed_off']}")
        st.markdown(f"**handoff_reason:** {conversation['handoff_reason'] or '_(n/a)_'}")
        st.markdown(f"**ended:** {conversation['ended']}")
        st.markdown(f"**end_reason:** {conversation['end_reason'] or '_(n/a)_'}")


session_key = "active_conversation"

if start_clicked:
    result = engine.send_turn(lead_id, clinic_id, user_text=None)
    st.session_state[session_key] = (lead_id, clinic_id)

# Load current conversation from the DB (source of truth) if one is active for this lead+clinic.
conn = store.get_connection()
conversation = store.get_conversation(conn, lead_id)
conn.close()

_render_state(conversation)

if conversation is None:
    st.info("Pick a clinic and lead ID, then click **Start conversation**.")
    st.stop()

for message in conversation["messages"]:
    role = "assistant" if message["role"] == "assistant" else "user"
    with st.chat_message(role):
        st.write(message["text"])

if conversation["ended"]:
    st.caption(f"Conversation ended ({conversation['end_reason']}). Start a new lead_id to continue testing.")
else:
    user_input = st.chat_input("Type as the lead...")
    if user_input:
        engine.send_turn(lead_id, clinic_id, user_text=user_input)
        st.rerun()

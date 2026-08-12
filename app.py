"""Streamlit runner for manually testing the response engine.

Clinic picker + lead_id, a "start conversation" action that triggers the proactive greeting before
any user input, then normal chat -- routing (OPEN / REENGAGE_OPEN / REENGAGE_NEW) happens
automatically on every message, same as it would for a real inbound message. Sidebar shows
tool-driven state plus Phase 2's routing/session state. A test-only "time travel" control lets you
simulate elapsed time without waiting, so the reengage gap threshold, REENGAGE_NEW, and staleness
are all testable in one sitting.

Phase 3: a "run follow-up sweep now" button calls scheduler.run_sweep_once() directly -- the same
function a cron job would call, not a parallel implementation -- since that's the only practical
way to test a scheduled job synchronously. Follow-up messages appear in the chat like any other
assistant message (marked with a small badge) because that IS the delivery mechanism in this
project: there's no WhatsApp/SMS integration, so "send" means written to session history and
visible here. See README for that limitation.

Phase 4 adds a second top-level tab, Dashboard (see dashboard.py) -- List/Detail/Aggregate views
over real sessions, kept in the same Streamlit process/app rather than a separate script so both
tabs share one store.py connection pattern.
"""
import streamlit as st

import config
import dashboard
import engine
import scheduler
import store

st.set_page_config(page_title="Iris -- Clinic Counsellor (Phase 4)", layout="wide")

st.title("Iris -- Clinic Counsellor (Phase 4)")

chat_tab, dashboard_tab = st.tabs(["Chat Runner", "Dashboard"])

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
    st.header("Routing & session state")
    state_placeholder = st.empty()

    st.divider()
    st.header("⚠️ Test only: time travel")
    st.caption(
        "Shifts the current session's last_activity_at backward so you can exercise the "
        "REENGAGE_OPEN gap threshold, REENGAGE_NEW, and the 30-day staleness cutoff without "
        "waiting in real time. Not a product feature -- nothing in engine.py/routing.py calls this."
    )
    shift_hours = st.number_input("Hours to shift back", min_value=0.0, value=20.0, step=1.0)
    shift_clicked = st.button("Shift last_activity_at back")
    st.caption("Presets: 20h clears the 18h reengage-gap threshold · 24h = tier2 followup #1 due · 72h = 3 days · 744h = 31 days (past staleness cutoff)")

    st.divider()
    st.header("Scheduler")
    sweep_clicked = st.button("▶ Run follow-up sweep now")
    st.caption("Runs scheduler.run_sweep_once() -- the exact same code a cron job would call.")


def _load(lead_id):
    conn = store.get_connection()
    lead = store.get_lead(conn, lead_id)
    session = store.get_latest_session(conn, lead_id) if lead else None
    session_count = store.get_session_count(conn, lead_id) if lead else 0
    conn.close()
    return lead, session, session_count


def _render_state(lead, session, session_count):
    with state_placeholder.container():
        if lead is None or session is None:
            st.caption("No conversation yet.")
            return
        st.markdown(f"**last routing state:** {st.session_state.get('last_routing_state', '_(none yet)_')}")
        st.markdown(f"**session_id:** `{session['session_id'][:12]}...`")
        st.markdown(f"**lead's session count:** {session_count}")
        st.markdown(f"**first_reason_to_query (lead):** {lead['first_reason_to_query'] or '_(not captured)_'}")
        st.markdown(f"**reason_to_query (this session):** {session['reason_to_query'] or '_(not captured)_'}")
        st.markdown(f"**live_concern:** {session['live_concern'] or '_(none)_'}")
        st.markdown(f"**handed_off:** {session['handed_off']}")
        st.markdown(f"**handoff_reason:** {session['handoff_reason'] or '_(n/a)_'}")
        st.markdown(f"**ended:** {session['ended']}")
        st.markdown(f"**end_reason:** {session['end_reason'] or '_(n/a)_'}")
        st.markdown(f"**stored summary:** {session['summary'] or '_(none yet -- session still recent/live)_'}")
        st.markdown("---")
        st.markdown(f"**followup_pending:** {session['followup_pending']}")
        st.markdown(f"**followup_count:** {session['followup_count']}")
        st.markdown(f"**last_followup_at:** {session['last_followup_at'] or '_(none sent yet)_'}")
        st.markdown(f"**last_followup_tier:** {session['last_followup_tier'] or '_(n/a)_'}")
        st.markdown(f"**stated_followup_at:** {session['stated_followup_at'] or '_(not stated)_'}")
        st.markdown(f"**stated_followup_reason:** {session['stated_followup_reason'] or '_(n/a)_'}")


def _render_chat_tab():
    # A plain `return` for the empty-state case, not st.stop() -- st.stop() halts the ENTIRE
    # script run, which would also prevent the Dashboard tab below from rendering anything until
    # a conversation exists. This function-scoped return only skips the rest of THIS tab.
    if start_clicked:
        result = engine.send_turn(lead_id, clinic_id, user_text=None)
        st.session_state["last_routing_state"] = result["routing_state"]

    if shift_clicked:
        conn = store.get_connection()
        session = store.get_latest_session(conn, lead_id)
        if session is not None:
            store.shift_session_activity(conn, session["session_id"], hours=shift_hours)
            st.sidebar.success(f"Shifted session {session['session_id'][:8]}... back {shift_hours}h.")
        conn.close()

    if sweep_clicked:
        result = scheduler.run_sweep_once()
        st.sidebar.success(
            f"Swept: closed {len(result['closed_stale_sessions'])} stale session(s), "
            f"sent {len(result['followups_sent'])} follow-up(s)."
        )

    lead, session, session_count = _load(lead_id)
    _render_state(lead, session, session_count)

    if session is None:
        st.info("Pick a clinic and lead ID, then click **Start conversation**.")
        return

    for message in session["messages"]:
        if message.get("kind") == "tool_result":
            continue  # internal appointment-lookup bookkeeping -- a real lead never saw this
        role = "assistant" if message["role"] == "assistant" else "user"
        with st.chat_message(role):
            if message.get("kind") == "followup":
                st.caption("🔔 automated follow-up (sent by the scheduler, not a reply)")
            st.write(message["text"])

    if session["ended"]:
        st.caption(
            f"This session ended ({session['end_reason']}). Sending another message will start a NEW "
            f"session for this lead (REENGAGE_NEW)."
        )

    user_input = st.chat_input("Type as the lead...")
    if user_input:
        result = engine.send_turn(lead_id, clinic_id, user_text=user_input)
        st.session_state["last_routing_state"] = result["routing_state"]
        st.rerun()


with chat_tab:
    _render_chat_tab()

with dashboard_tab:
    _dashboard_conn = store.get_connection()
    dashboard.render(_dashboard_conn)
    _dashboard_conn.close()

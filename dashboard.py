"""Observability dashboard: List / Detail / Aggregate views over real sessions, rendered as a
separate tab in app.py (not a separate script) so the same Streamlit process serves both the
chat runner and the dashboard against the same store.py connection pattern.

All data access goes through store.py -- this module reads logs/turns.jsonl directly for the
Detail view's per-turn raw system prompt / response / tool calls, since that log is already the
authoritative per-turn record (see engine.py's _log_turn); duplicating that into another table
would be two sources of truth for the same information.
"""
import json
import os

import streamlit as st

import batch_judge
import config
import engine
import judge
import store


def _load_logs_for_session(session_id):
    entries = []
    if not os.path.exists(engine.LOG_PATH):
        return entries
    with open(engine.LOG_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("session_id") == session_id:
                entries.append(entry)
    return entries


def render(conn):
    st.header("Observability Dashboard")
    view = st.radio("View", ["List", "Detail", "Aggregate"], horizontal=True, key="dash_view")
    if view == "List":
        _render_list(conn)
    elif view == "Detail":
        _render_detail(conn)
    else:
        _render_aggregate(conn)


# --- List ----------------------------------------------------------------------------------

def _render_list(conn):
    st.subheader("Sessions")
    sessions = store.list_sessions(conn)
    if not sessions:
        st.info("No sessions yet -- run some conversations in the Chat Runner tab first.")
        return

    leads_by_id = {}

    def _lead(lead_id):
        if lead_id not in leads_by_id:
            leads_by_id[lead_id] = store.get_lead(conn, lead_id)
        return leads_by_id[lead_id]

    clinic_ids = sorted({_lead(s["lead_id"])["clinic_id"] for s in sessions})
    resolution_values = sorted({s["resolution"] for s in sessions if s["resolution"]})
    prompt_versions = sorted({s["prompt_version"] for s in sessions if s["prompt_version"]})
    review_values = ["unreviewed", "ok", "needs_fix"]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        clinic_filter = st.multiselect("Clinic", clinic_ids, default=clinic_ids, key="dash_list_clinic")
    with col2:
        resolution_filter = st.multiselect("Resolution", resolution_values, default=resolution_values, key="dash_list_resolution")
    with col3:
        review_filter = st.multiselect("Review status", review_values, default=review_values, key="dash_list_review")
    with col4:
        pv_filter = st.multiselect("Prompt version", prompt_versions, default=prompt_versions, key="dash_list_pv") if prompt_versions else []

    rows = []
    for s in sessions:
        lead = _lead(s["lead_id"])
        if lead["clinic_id"] not in clinic_filter:
            continue
        if s["resolution"] not in resolution_filter:
            continue
        if s["review_status"] not in review_filter:
            continue
        if prompt_versions and s["prompt_version"] not in pv_filter:
            continue

        judgements = store.get_judgements_for_session(conn, s["session_id"])
        judge_fail_count = 0
        if judgements:
            judge_fail_count = sum(1 for v in judgements[0]["results"].values() if v.get("verdict") == "FAIL")
        heuristic_flags = judge.compute_flags(s)

        rows.append({
            "lead_id": s["lead_id"],
            "clinic": lead["clinic_id"],
            "started": s["created_at"][:16].replace("T", " "),
            "turns": s["turn_count"],
            "resolution": s["resolution"],
            "handoff_reason": s["handoff_reason"] or "",
            "follow_ups": s["follow_ups_sent"],
            "prompt_version": s["prompt_version"] or "",
            "judge_fails": judge_fail_count,
            "judged": "yes" if judgements else "no",
            "review_status": s["review_status"],
            "flags": ", ".join(heuristic_flags) if heuristic_flags else "",
            "session_id": s["session_id"],
        })

    st.caption(f"{len(rows)} of {len(sessions)} session(s) match the current filters.")
    if not rows:
        return

    st.dataframe(rows, hide_index=True, use_container_width=True)

    st.markdown("---")
    st.markdown("**Send sessions to the judge**")
    labels = [f"{r['lead_id']} | {r['resolution']} | flags: {r['flags'] or 'none'} | {r['session_id'][:8]}" for r in rows]
    label_to_id = {lab: r["session_id"] for lab, r in zip(labels, rows)}
    selected = st.multiselect("Select session(s)", labels, key="dash_list_judge_select")
    if st.button("Send selected to judge now", disabled=not selected, key="dash_list_judge_button"):
        ids = [label_to_id[l] for l in selected]
        results = batch_judge.run_batch_judge(conn, session_ids=ids)
        st.success(f"Judged {len(results)} session(s). Switch to Detail to see verdicts.")


# --- Detail ----------------------------------------------------------------------------------

def _render_detail(conn):
    st.subheader("Session Detail")
    sessions = store.list_sessions(conn)
    if not sessions:
        st.info("No sessions yet.")
        return

    labels = [f"{s['lead_id']} | {s['created_at'][:16].replace('T', ' ')} | {s['session_id'][:8]}" for s in sessions]
    label_to_session = dict(zip(labels, sessions))
    chosen = st.selectbox("Session", labels, key="dash_detail_select")
    session = label_to_session[chosen]
    lead = store.get_lead(conn, session["lead_id"])

    st.markdown(
        f"**Lead:** {session['lead_id']}  |  **Clinic:** {lead['clinic_id']}  |  "
        f"**Resolution:** {session['resolution']}  |  **Prompt version:** {session['prompt_version']}  |  "
        f"**Turns:** {session['turn_count']}  |  **Follow-ups sent:** {session['follow_ups_sent']}"
    )

    col1, col2 = st.columns([1, 2])
    with col1:
        review_options = ["unreviewed", "ok", "needs_fix"]
        new_status = st.selectbox(
            "Review status", review_options,
            index=review_options.index(session["review_status"]) if session["review_status"] in review_options else 0,
            key="dash_detail_review_status",
        )
    with col2:
        new_note = st.text_input("Review note", value=session["review_note"] or "", key="dash_detail_review_note")
    if st.button("Save review", key="dash_detail_save_review"):
        store.set_review(conn, session["session_id"], new_status, new_note)
        st.success("Saved.")
        st.rerun()

    st.markdown("---")
    judgements = store.get_judgements_for_session(conn, session["session_id"])
    if judgements:
        latest = judgements[0]
        st.markdown(f"**Latest judgement** -- {latest['judged_at'][:16].replace('T', ' ')}, prompt_version={latest['prompt_version']}, model={latest['judge_model']}")
        for rid, v in latest["results"].items():
            icon = {"PASS": "✅", "FAIL": "❌", "N/A": "➖"}.get(v.get("verdict"), "❓")
            st.markdown(f"{icon} **{rid}**: {v.get('verdict')} -- {v.get('note')}")
        if len(judgements) > 1:
            st.caption(f"({len(judgements) - 1} earlier judgement(s) also on record for this session.)")
    else:
        st.caption("Not judged yet -- use the List view to send it to the judge.")

    st.markdown("---")
    st.markdown("**Transcript**")
    for m in session["messages"]:
        ts = m["timestamp"][:16].replace("T", " ")
        if m.get("kind") == "tool_result":
            st.caption(f"🔧 [{ts}] tool result -- {m['text'][:200]}{'...' if len(m['text']) > 200 else ''}")
            continue
        if m["role"] == "user":
            speaker = "**Lead**"
        elif m.get("kind") == "followup":
            speaker = "🔔 **Follow-up**"
        else:
            speaker = "**Agent**"
        st.markdown(f"{speaker} _{ts}_: {m['text']}")

    st.markdown("---")
    st.markdown("**Raw turn logs** (system prompt, response, tool calls per model call)")
    log_entries = _load_logs_for_session(session["session_id"])
    if not log_entries:
        st.caption("No logs found for this session (logs/turns.jsonl may have been cleared).")
    for i, entry in enumerate(log_entries, 1):
        with st.expander(f"Call {i} [{entry.get('routing_state')}] -- {entry.get('timestamp', '')[:16].replace('T', ' ')}"):
            st.markdown("**System prompt sent:**")
            st.code(entry.get("system_prompt", ""), language=None)
            st.markdown("**Reply:**")
            st.write(entry.get("reply_text", ""))
            st.markdown("**Tool calls:**")
            st.json(entry.get("tool_calls", []))


# --- Aggregate ----------------------------------------------------------------------------------

def _render_aggregate(conn):
    st.subheader("Aggregate")
    sessions = store.list_sessions(conn)
    if not sessions:
        st.info("No sessions yet.")
        return

    total = len(sessions)
    by_resolution = {}
    for s in sessions:
        by_resolution[s["resolution"]] = by_resolution.get(s["resolution"], 0) + 1

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total sessions", total)
    col2.metric("Booking rate", f"{100 * by_resolution.get('booked', 0) / total:.1f}%")
    col3.metric("Handoff rate", f"{100 * by_resolution.get('handed_off', 0) / total:.1f}%")
    col4.metric("Not-interested rate", f"{100 * by_resolution.get('not_interested', 0) / total:.1f}%")
    col5.metric("Abandonment rate", f"{100 * by_resolution.get('abandoned', 0) / total:.1f}%")

    st.markdown("**Handoff rate by reason**")
    handoff_reasons = {}
    for s in sessions:
        if s["handed_off"] and s["handoff_reason"]:
            handoff_reasons[s["handoff_reason"]] = handoff_reasons.get(s["handoff_reason"], 0) + 1
    if handoff_reasons:
        st.table([{"reason": k, "count": v, "share_of_handoffs": f"{100 * v / sum(handoff_reasons.values()):.0f}%"} for k, v in sorted(handoff_reasons.items())])
    else:
        st.caption("No handoffs recorded yet.")

    booked_sessions = [s for s in sessions if s["resolution"] == "booked"]
    if booked_sessions:
        avg_turns = sum(s["turn_count"] for s in booked_sessions) / len(booked_sessions)
        st.metric("Avg turns to booking", f"{avg_turns:.1f}")

    st.markdown("---")
    st.markdown("**Follow-up reply rate by attempt number** (the signal for whether 1/3/5-day spacing is right)")
    attempt_stats = {}
    for s in sessions:
        followup_indices = [i for i, m in enumerate(s["messages"]) if m.get("kind") == "followup"]
        for attempt_num, idx in enumerate(followup_indices, 1):
            sent, replied = attempt_stats.get(attempt_num, (0, 0))
            next_boundary = followup_indices[attempt_num] if attempt_num < len(followup_indices) else len(s["messages"])
            got_reply = any(s["messages"][j]["role"] == "user" for j in range(idx + 1, next_boundary))
            attempt_stats[attempt_num] = (sent + 1, replied + (1 if got_reply else 0))
    if attempt_stats:
        st.table([
            {"attempt": n, "sent": sent, "replied": replied, "reply_rate": f"{100 * replied / sent:.0f}%" if sent else "-"}
            for n, (sent, replied) in sorted(attempt_stats.items())
        ])
    else:
        st.caption("No follow-ups sent yet.")

    st.markdown("---")
    lead_ids = {s["lead_id"] for s in sessions}
    multi_session_leads = sum(1 for lid in lead_ids if store.get_session_count(conn, lid) > 1)
    if lead_ids:
        st.metric("Re-engagement rate (leads with more than one session)", f"{100 * multi_session_leads / len(lead_ids):.1f}%")

    st.markdown("---")
    st.markdown("**Judge results grouped by prompt version** -- the before/after signal for any prompt change")
    all_judgements = store.get_all_judgements(conn)
    if not all_judgements:
        st.caption("No judged sessions yet -- use the List view to send some to the judge, or run batch_judge.py.")
        return
    by_version = {}
    for j in all_judgements:
        by_version.setdefault(j["prompt_version"] or "(unknown)", []).append(j)
    for version in sorted(by_version):
        js = by_version[version]
        st.markdown(f"**{version}** -- {len(js)} judged session(s)")
        item_counts = {}
        for j in js:
            for rid, v in j["results"].items():
                counts = item_counts.setdefault(rid, {"PASS": 0, "FAIL": 0, "N/A": 0})
                counts[v.get("verdict", "N/A")] = counts.get(v.get("verdict", "N/A"), 0) + 1
        st.table([{"item": rid, **counts} for rid, counts in item_counts.items()])

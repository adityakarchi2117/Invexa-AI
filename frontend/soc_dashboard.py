"""
SOC Operations Dashboard View for Invexa-AI (reuses existing Streamlit + Plotly theme).

Provides:
  - Optional Auth Login (Bearer token via /api/auth/login or X-API-Key)
  - KPI cards & synthetic-telemetry disclosure
  - On-demand Threat Detection & Correlation runner (4 modes)
  - Incident severity, threat category, and auth/access anomaly trend charts
  - Searchable/filterable Security Events table with CSV & JSON export
  - Active Alerts + Restricted AI Security Analyst runner + Human-Approval gate
  - Incident Lifecycle management (create, transition, assign, note, redacted JSON/CSV export)
  - User/Vendor Entity Risk, Sigma Rules viewer, Vendor-GST Graph, Audit Trail
  - Synthetic Model & Security Benchmark snapshot
"""

from __future__ import annotations

import hashlib
import json
from urllib.parse import urlencode

import pandas as pd
import plotly.express as px
import streamlit as st


def _soc_auth_scope() -> str:
    raw = st.session_state.get("invexa_auth_token", "") or st.session_state.get("invexa_api_key", "")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12] if raw else "anon"


@st.cache_data(ttl=5)
def _cached_soc_get(endpoint: str, auth_scope: str, _api_fn_id: str, _caller=None):
    return _caller(endpoint)


def _soc_get(api_call, endpoint: str, ttl_long: bool = False):
    """Short-TTL auth-scoped cache to avoid hammering API on every Streamlit rerun."""
    scope = _soc_auth_scope()
    if ttl_long:
        return _cached_soc_get_long(endpoint, scope, _caller=api_call)
    return _cached_soc_get(endpoint, scope, "short", _caller=api_call)


@st.cache_data(ttl=30)
def _cached_soc_get_long(endpoint: str, auth_scope: str, _caller=None):
    return _caller(endpoint)


def _clear_soc_cache() -> None:
    _cached_soc_get.clear()
    _cached_soc_get_long.clear()


def _render_auth_panel(api_call) -> None:
    """Optional collapsible authentication bar for AUTH_ENABLED=true deployments."""
    with st.expander("🔑 API Authentication (optional when AUTH_ENABLED=false)", expanded=False):
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            username = st.text_input("Username", key="soc_auth_user")
        with c2:
            password = st.text_input("Password", type="password", key="soc_auth_pass")
        with c3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Sign In", key="soc_login_btn"):
                res = api_call("/api/auth/login", method="POST", json={"username": username, "password": password})
                if res and res.get("access_token"):
                    st.session_state["invexa_auth_token"] = res["access_token"]
                    st.success(f"Signed in as `{username}` (`{res.get('role')}`, tenant=`{res.get('tenant_id')}`).")

        api_key = st.text_input(
            "Or paste X-API-Key",
            value=st.session_state.get("invexa_api_key", ""),
            type="password",
            key="soc_api_key_input",
        )
        if api_key != st.session_state.get("invexa_api_key", ""):
            st.session_state["invexa_api_key"] = api_key

        if st.session_state.get("invexa_auth_token") or st.session_state.get("invexa_api_key"):
            if st.button("Sign Out / Clear Credentials", key="soc_logout_btn"):
                st.session_state.pop("invexa_auth_token", None)
                st.session_state.pop("invexa_api_key", None)
                st.info("Credentials cleared.")


def render_soc_dashboard(api_call) -> None:
    st.markdown("## 🔐 Security Operations Center (SOC)")
    st.caption(
        "Unified view of application threat detection, financial fraud alerts, "
        "incident lifecycle, and restricted AI investigation reports. "
        "Simulated/synthetic events are explicitly tagged `is_synthetic=true`."
    )

    _render_auth_panel(api_call)

    dash = _soc_get(api_call, "/api/security/dashboard")
    if not dash:
        st.warning(
            "SOC API is unavailable or authentication is required. "
            "Start the FastAPI backend on port 8000 (or sign in above if `AUTH_ENABLED=true`)."
        )
        return

    if dash.get("synthetic_events", 0) > 0:
        st.info(
            f"Note: {dash['synthetic_events']} of {dash['total_events']} security event(s) "
            "are labelled **SYNTHETIC** test/benchmark telemetry."
        )

    # Top KPI cards
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Security Events", dash.get("total_events", 0))
    c2.metric("Active Alerts", dash.get("active_alerts", 0))
    c3.metric("Critical Incidents", dash.get("critical_incidents", 0))
    c4.metric("Auth Failures", dash.get("auth_failures", 0))
    c5.metric("Prompt Injections", dash.get("prompt_injection_events", 0))

    st.caption(
        f"Mode: Gateway=`{dash.get('gateway_mode')}` · SIEM=`{dash.get('siem_mode')}` · "
        f"Agent=`{dash.get('agent_mode')}` · Sigma rules=`{dash.get('sigma_rules_loaded')}` · "
        f"AuthZ denied=`{dash.get('authz_denied', 0)}`"
    )

    # Sub-tabs inside SOC view
    t_overview, t_events, t_alerts, t_incidents, t_intel, t_bench = st.tabs([
        "Overview",
        "Events & Timeline",
        "Alerts & AI Analyst",
        "Incidents",
        "Sigma, Graph & Audit",
        "Benchmarks",
    ])

    # --- Overview ---
    with t_overview:
        col_run, col_mode = st.columns([2, 1])
        with col_mode:
            det_mode = st.selectbox(
                "Detection mode",
                ["hybrid_correlated", "hybrid", "rule_only", "ml_only"],
                key="soc_det_mode",
            )
        with col_run:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Run Threat Detection & Correlation", key="soc_run_det"):
                res = api_call("/api/security/detect", method="POST", json={"mode": det_mode, "persist_alerts": True})
                if res:
                    _clear_soc_cache()
                    st.success(
                        f"Analyzed {res['events_analyzed']} events → {res['alerts_found']} alert(s), "
                        f"{len(res.get('incidents_created', []))} new incident(s)."
                    )

        left, right = st.columns(2)
        with left:
            sev = dash.get("incident_severity") or {}
            df_sev = pd.DataFrame([{"Severity": k.title(), "Count": v} for k, v in sev.items()])
            fig_sev = px.bar(df_sev, x="Severity", y="Count", title="Incident Severity Distribution", color="Severity")
            fig_sev.update_layout(template="plotly_dark", height=320)
            st.plotly_chart(fig_sev, use_container_width=True)
        with right:
            cats = dash.get("alerts_by_category") or {}
            if cats:
                df_cat = pd.DataFrame([{"Category": k, "Count": v} for k, v in cats.items()])
                fig_cat = px.pie(df_cat, names="Category", values="Count", title="Threat Category Distribution")
                fig_cat.update_layout(template="plotly_dark", height=320)
                st.plotly_chart(fig_cat, use_container_width=True)
            else:
                st.info("No alerts categorized yet. Ingest events and run detection.")

        st.markdown("#### User & Entity Risk Summary")
        risk_resp = api_call("/api/security/risk/entities")
        entities = (risk_resp or {}).get("entities", [])
        if entities:
            st.dataframe(pd.DataFrame(entities), use_container_width=True)
        else:
            st.info("No entity risk scores yet.")

    # --- Events & Timeline ---
    with t_events:
        f1, f2, f3 = st.columns(3)
        with f1:
            ev_sev = st.selectbox("Filter severity", ["all", "info", "low", "medium", "high", "critical"], key="soc_ev_sev")
        with f2:
            ev_search = st.text_input("Search events", key="soc_ev_search")
        with f3:
            ev_limit = st.number_input("Limit", min_value=10, max_value=500, value=100, key="soc_ev_limit")

        query_params = {"limit": int(ev_limit)}
        if ev_sev != "all":
            query_params["severity"] = ev_sev
        if ev_search.strip():
            query_params["search"] = ev_search.strip()
        ev_resp = api_call(f"/api/security/events?{urlencode(query_params)}")
        events = (ev_resp or {}).get("events", [])
        if events:
            df_ev = pd.DataFrame(events)
            # Auth / AuthZ / Injection trend chart
            trend_types = {"auth.failure", "authz.denied", "ai.prompt_injection", "document.upload_rejected"}
            df_tr = df_ev[df_ev["event_type"].isin(trend_types)].copy()
            if not df_tr.empty:
                df_tr["bucket"] = pd.to_datetime(df_tr["timestamp"], errors="coerce", utc=True).dt.floor("min")
                counts = df_tr.groupby(["bucket", "event_type"]).size().reset_index(name="count")
                fig_tr = px.bar(counts, x="bucket", y="count", color="event_type", title="Auth, Access & Injection Event Timeline")
                fig_tr.update_layout(template="plotly_dark", height=280)
                st.plotly_chart(fig_tr, use_container_width=True)

            st.dataframe(
                df_ev[["timestamp", "event_type", "severity", "actor_id", "resource_id", "outcome", "is_synthetic"]],
                use_container_width=True,
            )
            e1, e2 = st.columns(2)
            e1.download_button("Export Events CSV", df_ev.to_csv(index=False), "security_events.csv", "text/csv")
            e2.download_button("Export Events JSON", json.dumps(events, indent=2), "security_events.json", "application/json")
        else:
            st.info("No matching security events.")

    # --- Alerts & AI Analyst ---
    with t_alerts:
        al_resp = api_call("/api/security/alerts?limit=100")
        alerts = (al_resp or {}).get("alerts", [])
        if alerts:
            df_al = pd.DataFrame(alerts)
            st.dataframe(
                df_al[["alert_id", "classification", "category", "severity", "risk_score", "confidence", "actor_id", "occurrence_count", "status"]],
                use_container_width=True,
            )
            selected_alert = st.selectbox("Select alert to investigate (read-only AI agent)", df_al["alert_id"].tolist(), key="soc_sel_alert")
            if st.button("Investigate Alert", key="soc_investigate"):
                inv_res = api_call(f"/api/security/investigate/{selected_alert}", method="POST")
                if inv_res:
                    st.session_state["soc_last_investigation"] = inv_res

            last_inv = st.session_state.get("soc_last_investigation")
            if last_inv:
                rpt = last_inv["report"]
                st.markdown(f"#### Investigation Report `{rpt.get('report_id')}`")
                st.write(rpt.get("summary", ""))
                st.json(rpt)
                with st.expander("Tool Audit Log"):
                    st.json(last_inv.get("tool_audit", []))
                if rpt.get("approval_required") and rpt.get("report_id"):
                    st.markdown("**Human Approval Gate** (agent never executes consequential actions autonomously):")
                    comment = st.text_input("Approval comment", key="soc_approve_comment")
                    a1, a2 = st.columns(2)
                    if a1.button("Approve Recommended Action", key="soc_approve_btn"):
                        res = api_call(
                            f"/api/security/investigations/{rpt['report_id']}/approve",
                            method="POST",
                            json={"decision": "approved", "comment": comment},
                        )
                        if res:
                            st.success(f"Approved by `{res.get('approved_by')}`.")
                    if a2.button("Reject Recommended Action", key="soc_reject_btn"):
                        res = api_call(
                            f"/api/security/investigations/{rpt['report_id']}/approve",
                            method="POST",
                            json={"decision": "rejected", "comment": comment},
                        )
                        if res:
                            st.warning(f"Rejected by `{res.get('approved_by')}`.")
        else:
            st.info("No alerts yet. Run threat detection from the Overview tab.")

    # --- Incidents ---
    with t_incidents:
        with st.expander("Create Manual Incident", expanded=False):
            i_title = st.text_input("Title", key="soc_inc_title")
            ic1, ic2, ic3 = st.columns(3)
            with ic1:
                i_cat = st.text_input("Category", value="unauthorized_access", key="soc_inc_cat")
            with ic2:
                i_sev = st.selectbox("Severity", ["low", "medium", "high", "critical"], index=2, key="soc_inc_sev")
            with ic3:
                i_cls = st.selectbox("Classification", ["cyber_incident", "financial_fraud"], key="soc_inc_cls")
            i_sum = st.text_area("Summary", key="soc_inc_sum")
            if st.button("Create Incident", key="soc_inc_create") and i_title.strip():
                created = api_call(
                    "/api/security/incidents",
                    method="POST",
                    json={"title": i_title.strip(), "category": i_cat.strip(), "severity": i_sev, "classification": i_cls, "summary": i_sum},
                )
                if created:
                    st.success(f"Created `{created['incident_id']}`.")

        inc_resp = api_call("/api/security/incidents?limit=100")
        incidents = (inc_resp or {}).get("incidents", [])
        if incidents:
            df_inc = pd.DataFrame(incidents)
            st.dataframe(
                df_inc[["incident_id", "title", "classification", "severity", "status", "assignee", "updated_at"]],
                use_container_width=True,
            )
            sel_inc = st.selectbox("Manage Incident", df_inc["incident_id"].tolist(), key="soc_sel_inc")
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                new_status = st.selectbox(
                    "Transition status",
                    ["triaged", "investigating", "resolved", "false_positive", "closed"],
                    key="soc_inc_status",
                )
                if st.button("Update Status", key="soc_inc_trans_btn"):
                    res = api_call(f"/api/security/incidents/{sel_inc}/transition", method="POST", json={"status": new_status, "reason": "Updated via SOC UI"})
                    if res:
                        st.success(f"`{sel_inc}` → `{res['status']}`")
            with mc2:
                assignee = st.text_input("Assign owner", key="soc_inc_assignee")
                if st.button("Assign", key="soc_inc_assign_btn") and assignee.strip():
                    res = api_call(f"/api/security/incidents/{sel_inc}", method="PATCH", json={"assignee": assignee.strip()})
                    if res:
                        st.success(f"Assigned to `{assignee.strip()}`.")
            with mc3:
                note_txt = st.text_input("Add investigation note", key="soc_inc_note")
                if st.button("Add Note", key="soc_inc_note_btn") and note_txt.strip():
                    res = api_call(f"/api/security/incidents/{sel_inc}", method="PATCH", json={"note": note_txt.strip()})
                    if res:
                        st.success("Note recorded.")

            inc_obj = next((x for x in incidents if x["incident_id"] == sel_inc), None)
            if inc_obj:
                st.download_button(
                    "Export Redacted Incident JSON",
                    json.dumps(inc_obj, indent=2),
                    f"{sel_inc}.json",
                    "application/json",
                )
        else:
            st.info("No incidents recorded yet.")

    # --- Sigma, Graph & Audit ---
    with t_intel:
        st.markdown("#### Sigma-Compatible Detection Rules")
        sigma = _soc_get(api_call, "/api/security/siem/rules", ttl_long=True)
        if sigma and sigma.get("rules"):
            st.caption(f"SIEM Mode: `{sigma.get('siem_mode')}` · Loaded rules: `{sigma.get('count')}`")
            rows = [
                {"File": r.get("_file"), "Title": r.get("title"), "Level": r.get("level"), "Tags": ", ".join(r.get("tags", []))}
                for r in sigma["rules"]
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

        st.markdown("#### Vendor-GST Relationship Graph")
        graph = _soc_get(api_call, "/api/security/graph/vendors", ttl_long=True)
        if graph:
            st.write(
                f"Nodes: `{graph.get('nodes', 0)}` · Edges: `{graph.get('edges', 0)}` · "
                f"Shared GSTINs: `{len(graph.get('shared_gstins', []))}` · "
                f"Multi-GST Vendors: `{len(graph.get('multi_gst_vendors', []))}`"
            )
            if graph.get("shared_gstins"):
                st.dataframe(pd.DataFrame(graph["shared_gstins"]), use_container_width=True)

        st.markdown("#### Immutable Audit Trail")
        aud = api_call("/api/security/audit?limit=100")
        if aud and aud.get("audits"):
            st.dataframe(pd.DataFrame(aud["audits"]), use_container_width=True)

    # --- Benchmarks ---
    with t_bench:
        st.caption("All metrics below come from generated reports in `results/` (**SYNTHETIC** datasets, `seed=42`).")
        bench = _soc_get(api_call, "/api/security/benchmarks", ttl_long=True) or {}
        if not bench:
            st.info("No benchmark JSON files found in `results/`.")
        else:
            if "fraud_eval" in bench:
                fe = bench["fraud_eval"].get("overall_medium", {})
                st.write(f"**Fraud Engine (`MEDIUM=0.40`, synthetic):** P=`{fe.get('precision')}` · R=`{fe.get('recall')}` · F1=`{fe.get('f1')}` · FPR=`{fe.get('fpr')}`")
            if "security_detection" in bench:
                st.markdown("**Security Threat Detection (4 modes)**")
                st.json(bench["security_detection"].get("summary", {}))
            if "agent_eval" in bench:
                st.markdown("**AI Security Analyst Agent**")
                st.json(bench["agent_eval"].get("summary", {}))
            if "retrieval" in bench:
                st.markdown("**Semantic Retrieval**")
                st.json(bench["retrieval"].get("summary", {}))

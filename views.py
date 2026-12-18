"""Simplified, clean Streamlit page views for MediTrack."""

from __future__ import annotations

from datetime import date, datetime, time as dt_time, timedelta
import hashlib
import html
import os
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from agents.appointment_guardian import AppointmentAssessment, AppointmentGuidancePlan
from agents.personal_health_memory import MemoryAnswer
from agents.prescription_agent import (
    PrescriptionAnalysisResult,
    PrescriptionVerificationError,
    VerifiedMedicationInput,
)
from config import FAISS_INDEX_DIR, HEALTH_MEMORY_UPLOADS_DIR, MediTrackConfig
from database import (
    DEFAULT_DB_PATH,
    DEMO_ACCOUNT_EMAIL,
    DEMO_ACCOUNT_NAME,
    DEMO_ACCOUNT_PASSWORD,
    authenticate_account,
    create_account,
    create_patient_profile,
)
from ollama_client import OllamaError
from services import (
    DATABASE_VIEWER_TABLES,
    DEFAULT_UPLOADS_DIR,
    DashboardSnapshot,
    DuplicateSubmissionError,
    UploadValidationError,
    analyze_prescription_upload,
    ask_personal_health_memory,
    assess_patient_upcoming_appointments,
    assess_single_appointment,
    check_ollama_service_status,
    create_appointment_record,
    delete_family_profile,
    delete_health_memory_document,
    extract_appointment_guidance_from_upload,
    fetch_readonly_table_preview,
    ingest_health_memory_document,
    load_appointment_guardian_records,
    load_home_summary,
    load_patient_appointment_improvement_plan,
    load_personal_health_memory_state,
    load_profile_notifications,
    queue_appointment_reminder,
    render_pdf_preview_png,
    review_appointment_reminder,
    save_approved_medications_safe,
    start_local_ollama_service,
    validate_prescription_upload,
)
from ui_theme import (
    render_metric_card,
    render_page_header,
    render_section_header,
    status_badge,
)
from utils.ocr_processor import OCRError
from utils.prescription_parser import PrescriptionParseError

PAGES: tuple[str, ...] = (
    "Home",
    "Prescription Intelligence",
    "Appointment Guardian",
    "Personal Health Memory",
)

PAGE_LABELS: dict[str, str] = {
    "Home": "🏠 Home",
    "Prescription Intelligence": "💊 Prescription Intelligence",
    "Appointment Guardian": "📅 Appointment Guardian",
    "Personal Health Memory": "📄 Personal Health Memory",
}


def navigate_to_page(page_name: str) -> None:
    """Switch active page cleanly across sidebar radio and top-bar state."""
    target = page_name if page_name in PAGES else "Home"
    st.session_state["current_page"] = target
    st.session_state["show_database_viewer"] = False
    st.session_state["show_profile_manager"] = False


def open_database_viewer() -> None:
    """Open the read-only Database Viewer from the top bar."""
    st.session_state["show_database_viewer"] = True
    st.session_state["show_profile_manager"] = False


def close_database_viewer() -> None:
    """Return from the Database Viewer to the active application page."""
    st.session_state["show_database_viewer"] = False


def open_profile_manager() -> None:
    """Open the Family Profiles switcher and creator view."""
    st.session_state["show_profile_manager"] = True
    st.session_state["show_database_viewer"] = False


def close_profile_manager() -> None:
    """Return from Family Profiles view to the active page."""
    st.session_state["show_profile_manager"] = False


def clear_profile_transient_state() -> None:
    """Clear per-profile temporary UI state when switching family profiles."""
    for key in (
        "rx_agent_state",
        "rx_last_error",
        "rx_last_save_msg",
        "ag_assessments",
        "ag_last_created_id",
        "ag_last_notice",
        "phm_last_answer",
        "phm_last_notice",
        "phm_last_error",
        "last_toasted_patient_id",
        "ag_guidance_plan",
        "ag_apply_prefill",
        "ag_form_title",
        "ag_form_doctor",
        "ag_form_specialty",
        "ag_form_location",
        "ag_form_appt_date",
        "ag_form_appt_time",
        "ag_form_prep",
    ):
        st.session_state.pop(key, None)


def activate_profile(patient_id: int, *, go_home: bool = True) -> None:
    """Switch the active family member profile and isolate UI session state."""
    prev_id = st.session_state.get("active_patient_id")
    if prev_id != int(patient_id):
        clear_profile_transient_state()
    st.session_state["active_patient_id"] = int(patient_id)
    st.session_state["show_profile_manager"] = False
    st.session_state["show_database_viewer"] = False
    if go_home:
        st.session_state["current_page"] = "Home"


def logout_account() -> None:
    """Sign out cleanly and reset all authenticated session keys."""
    clear_profile_transient_state()
    for key in (
        "auth_account",
        "active_patient_id",
        "show_profile_manager",
        "show_database_viewer",
        "profile_selector",
        "confirm_delete_profile_id",
        "nav_radio",
    ):
        st.session_state.pop(key, None)
    st.session_state["current_page"] = "Home"


def _style_chart(fig: Any, height: int = 260) -> Any:
    fig.update_layout(
        height=height,
        margin=dict(l=16, r=16, t=36, b=16),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#0F172A"),
        title_font=dict(size=14, color="#0F172A"),
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#F1F5F9", zeroline=False)
    return fig


def _format_confidence(value: float | None) -> str:
    if value is None:
        return "Unavailable"
    return f"{max(0.0, min(1.0, float(value))) * 100:.0f}%"


def _risk_label(level: str) -> str:
    normalized = (level or "unknown").strip().lower()
    if normalized in {"low", "medium", "high", "unknown"}:
        return normalized.title()
    return "Unknown"


def get_cached_ollama_status(
    config: MediTrackConfig,
    *,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Return cached Ollama reachability status or probe fresh on demand."""
    if not force_refresh and "ollama_status_cache" in st.session_state:
        cached = st.session_state["ollama_status_cache"]
        if isinstance(cached, dict) and cached.get("endpoint") == config.chat_endpoint:
            return cached
    status = check_ollama_service_status(config, timeout_seconds=0.8)
    st.session_state["ollama_status_cache"] = status
    return status


def render_ollama_connection_banner(
    config: MediTrackConfig,
    *,
    key_prefix: str,
    note_when_ready: str = "Local AI ready",
    right_label: str = "",
) -> dict[str, Any]:
    """Show live Ollama status and 1-click Connect / Retry controls directly inside the UI."""
    status = get_cached_ollama_status(config)
    if status["running"] and status["has_primary_model"]:
        right_html = (
            f'<span style="font-size:0.8rem;color:#64748B;">{html.escape(right_label)}</span>'
            if right_label
            else ""
        )
        c_badge, c_btn = st.columns([4.6, 1.0])
        with c_badge:
            st.markdown(
                f"""
                <div class="mt-card" style="padding:0.58rem 0.95rem;margin-bottom:0.65rem;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                    <div>
                        <span class="mt-badge mt-badge-ok">● Ollama Connected</span>
                        <span style="font-size:0.86rem;color:#334155;margin-left:0.5rem;">
                            {html.escape(note_when_ready)} · Model: <strong>{html.escape(config.default_model)}</strong>
                        </span>
                    </div>
                    {right_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_btn:
            if st.button("Recheck AI", key=f"{key_prefix}_recheck_ollama_btn", width="stretch"):
                get_cached_ollama_status(config, force_refresh=True)
                st.rerun()
        return status

    c_warn, c_conn, c_retry = st.columns([3.0, 1.2, 0.95])
    with c_warn:
        if status["running"]:
            st.warning(
                f"Ollama is connected, but `{config.default_model}` was not found at `{config.chat_endpoint}`. "
                f"Run `ollama pull {config.default_model}` if needed."
            )
        else:
            st.warning(
                f"Local Ollama (`{config.default_model}`) is not connected at `{config.chat_endpoint}`."
            )
    with c_conn:
        if st.button(
            "Connect Ollama",
            type="primary",
            key=f"{key_prefix}_connect_ollama_btn",
            width="stretch",
        ):
            with st.spinner("Starting and connecting to local Ollama..."):
                ok, msg = start_local_ollama_service(config)
            st.session_state.pop("ollama_status_cache", None)
            if ok:
                st.session_state[f"{key_prefix}_ollama_notice"] = msg
                st.session_state.pop("rx_last_error", None)
            else:
                st.session_state[f"{key_prefix}_ollama_err"] = msg
            st.rerun()
    with c_retry:
        if st.button("Retry", key=f"{key_prefix}_retry_ollama_btn", width="stretch"):
            get_cached_ollama_status(config, force_refresh=True)
            st.rerun()

    if st.session_state.get(f"{key_prefix}_ollama_notice"):
        st.success(st.session_state.pop(f"{key_prefix}_ollama_notice"))
    if st.session_state.get(f"{key_prefix}_ollama_err"):
        st.error(st.session_state.pop(f"{key_prefix}_ollama_err"))

    with st.expander("Ollama Endpoint Settings", expanded=False):
        with st.form(f"{key_prefix}_endpoint_form"):
            custom_url = st.text_input(
                "Ollama Chat Endpoint",
                value=config.chat_endpoint,
                key=f"{key_prefix}_endpoint_url_input",
            )
            if st.form_submit_button("Save & Connect"):
                clean_url = custom_url.strip()
                if clean_url:
                    os.environ["MEDITRACK_OLLAMA_CHAT_URL"] = clean_url
                    st.session_state.pop("ollama_status_cache", None)
                    st.rerun()

    return status


def render_login_page(*, db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Render the MediTrack Login & Family Account registration screen."""
    _, center_col, _ = st.columns([1.0, 1.8, 1.0])
    with center_col:
        render_page_header(
            "",
            "MediTrack",
            "Sign in to manage your family's health profiles, prescriptions, appointments, and medical documents.",
        )

        tab_login, tab_register = st.tabs(["Sign In", "Create Account"])

        with tab_login:
            with st.form("auth_login_form"):
                login_email = st.text_input(
                    "Email",
                    key="auth_login_email",
                    placeholder="you@example.com",
                )
                login_password = st.text_input(
                    "Password",
                    type="password",
                    key="auth_login_password",
                    placeholder="Enter your password",
                )
                submitted = st.form_submit_button(
                    "Sign In",
                    type="primary",
                    width="stretch",
                )
                if submitted:
                    account = authenticate_account(
                        email=login_email,
                        password=login_password,
                        db_path=db_path,
                    )
                    if account is None:
                        st.error("Invalid email or password.")
                    else:
                        clear_profile_transient_state()
                        st.session_state["auth_account"] = account
                        st.session_state["current_page"] = "Home"
                        st.session_state["nav_radio"] = "Home"
                        st.rerun()

            st.caption(
                f"Demo Household Account: `{DEMO_ACCOUNT_EMAIL}` / `{DEMO_ACCOUNT_PASSWORD}` ({DEMO_ACCOUNT_NAME})"
            )
            if st.button(
                "Open Demo Family Account",
                key="auth_demo_login_btn",
                width="stretch",
            ):
                demo_account = authenticate_account(
                    email=DEMO_ACCOUNT_EMAIL,
                    password=DEMO_ACCOUNT_PASSWORD,
                    db_path=db_path,
                )
                if demo_account is not None:
                    clear_profile_transient_state()
                    st.session_state["auth_account"] = demo_account
                    st.session_state["current_page"] = "Home"
                    st.session_state["nav_radio"] = "Home"
                    st.rerun()
                else:
                    st.error("Demo account is unavailable in this database.")

        with tab_register:
            with st.form("auth_register_form"):
                reg_name = st.text_input(
                    "Family / Account Name *",
                    key="auth_reg_name",
                    placeholder="e.g. Sharma Family",
                )
                reg_email = st.text_input(
                    "Email *",
                    key="auth_reg_email",
                    placeholder="family@example.com",
                )
                reg_pw = st.text_input(
                    "Password * (min 6 chars)",
                    type="password",
                    key="auth_reg_password",
                )
                reg_pw2 = st.text_input(
                    "Confirm Password *",
                    type="password",
                    key="auth_reg_confirm",
                )
                reg_submit = st.form_submit_button(
                    "Create Account",
                    type="primary",
                    width="stretch",
                )
                if reg_submit:
                    if reg_pw != reg_pw2:
                        st.error("Passwords do not match.")
                    else:
                        try:
                            new_account = create_account(
                                email=reg_email,
                                display_name=reg_name,
                                password=reg_pw,
                                db_path=db_path,
                            )
                        except ValueError as exc:
                            st.error(str(exc))
                        else:
                            clear_profile_transient_state()
                            st.session_state["auth_account"] = new_account
                            st.session_state["show_profile_manager"] = True
                            st.rerun()


def render_profiles_page(
    account: dict[str, Any],
    profiles: list[dict[str, Any]],
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Render family member profile switcher and profile creation screen."""
    render_page_header(
        "",
        "Family Profiles",
        f"Account: {account['display_name']} ({account['email']}). Each profile stores strictly separated medical records.",
    )

    if st.session_state.get("profile_notice"):
        st.success(st.session_state.pop("profile_notice"))

    if profiles:
        top_c1, top_c2 = st.columns([4.0, 1.2])
        with top_c1:
            render_section_header("Saved Profiles", f"{len(profiles)} family member(s)")
        with top_c2:
            st.button(
                "Back to Home",
                key="profiles_back_home_btn",
                width="stretch",
                on_click=close_profile_manager,
            )

        active_id = st.session_state.get("active_patient_id")
        confirm_del_id = st.session_state.get("confirm_delete_profile_id")
        cols = st.columns(2)
        for idx, prof in enumerate(profiles):
            pid = int(prof["id"])
            is_active = pid == active_id
            rel = str(prof.get("relationship") or "Family Member")
            with cols[idx % 2]:
                with st.container(border=True):
                    badge_html = (
                        '<span class="mt-badge mt-badge-ok">Active</span>'
                        if is_active
                        else f'<span class="mt-badge mt-badge-info">{html.escape(rel)}</span>'
                    )
                    st.markdown(
                        f"""
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">
                            <strong style="font-size:1.05rem;color:#0F172A;">{html.escape(str(prof['full_name']))}</strong>
                            {badge_html}
                        </div>
                        <div style="font-size:0.84rem;color:#475569;margin-top:0.25rem;">
                            Relationship: {html.escape(rel)} · Age: {prof['age']} · Blood Type: {html.escape(str(prof['blood_type']))}
                        </div>
                        <div style="font-size:0.82rem;color:#64748B;margin-top:0.25rem;">
                            Allergies: {html.escape(str(prof.get('allergies') or 'None known'))}<br/>
                            Doctor: {html.escape(str(prof.get('primary_physician') or 'Not specified'))}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    b_open, b_del = st.columns([2.2, 1.0])
                    with b_open:
                        st.button(
                            "Open Profile",
                            key=f"profile_open_{pid}",
                            type="primary" if not is_active else "secondary",
                            width="stretch",
                            on_click=activate_profile,
                            args=(pid,),
                        )
                    with b_del:
                        if st.button(
                            "Delete",
                            key=f"profile_delete_{pid}",
                            width="stretch",
                        ):
                            st.session_state["confirm_delete_profile_id"] = pid
                            st.rerun()

                    if confirm_del_id == pid:
                        st.warning(
                            f"Delete **{prof['full_name']}** and all their saved medications, appointments, and documents?"
                        )
                        c_yes, c_no = st.columns(2)
                        with c_yes:
                            if st.button(
                                "Confirm Delete",
                                key=f"profile_confirm_delete_{pid}",
                                type="primary",
                                width="stretch",
                            ):
                                removed = delete_family_profile(
                                    account_id=int(account["id"]),
                                    patient_id=pid,
                                    db_path=db_path,
                                )
                                st.session_state.pop("confirm_delete_profile_id", None)
                                if removed is not None:
                                    if st.session_state.get("active_patient_id") == pid:
                                        st.session_state.pop("active_patient_id", None)
                                        clear_profile_transient_state()
                                    st.session_state["profile_notice"] = (
                                        f"Deleted profile '{removed['full_name']}'."
                                    )
                                    st.rerun()
                        with c_no:
                            if st.button(
                                "Cancel",
                                key=f"profile_cancel_delete_{pid}",
                                width="stretch",
                            ):
                                st.session_state.pop("confirm_delete_profile_id", None)
                                st.rerun()
    else:
        st.info(
            "Welcome! Create your first family member profile below to start storing prescriptions, appointments, and medical reports."
        )

    render_section_header("Add Family Member Profile")
    with st.form("add_family_profile_form", clear_on_submit=True):
        r1c1, r1c2, r1c3 = st.columns([2, 1.2, 0.8])
        full_name = r1c1.text_input("Full Name *", key="prof_full_name", placeholder="e.g. Aarav Sharma")
        relationship = r1c2.selectbox(
            "Relationship",
            options=["Self", "Spouse", "Mother", "Father", "Child", "Sibling", "Other"],
            index=0,
            key="prof_relationship",
        )
        age = r1c3.number_input("Age", min_value=0, max_value=120, value=32, key="prof_age")

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        dob = r2c1.text_input("Date of Birth", key="prof_dob", placeholder="YYYY-MM-DD")
        gender = r2c2.selectbox("Gender", options=["Female", "Male", "Other", "Prefer not to say"], key="prof_gender")
        blood_type = r2c3.selectbox(
            "Blood Type",
            options=["Unknown", "O+", "O-", "A+", "A-", "B+", "B-", "AB+", "AB-"],
            key="prof_blood_type",
        )
        physician = r2c4.text_input("Primary Doctor", key="prof_physician", placeholder="Dr. Name")

        r3c1, r3c2 = st.columns(2)
        allergies = r3c1.text_input("Allergies", key="prof_allergies", value="None known")
        conditions = r3c2.text_input("Chronic Conditions", key="prof_conditions", value="None recorded")

        r4c1, r4c2, r4c3 = st.columns(3)
        phone = r4c1.text_input("Phone", key="prof_phone", placeholder="(555) 000-0000")
        prof_email = r4c2.text_input("Email", key="prof_email", placeholder="member@example.com")
        emergency = r4c3.text_input("Emergency Contact", key="prof_emergency", placeholder="Name & Phone")

        create_btn = st.form_submit_button("Create Profile", type="primary")
        if create_btn:
            if not full_name.strip():
                st.error("Full Name is required.")
            else:
                created = create_patient_profile(
                    account_id=int(account["id"]),
                    full_name=full_name.strip(),
                    relationship=relationship,
                    date_of_birth=dob,
                    age=int(age),
                    gender=gender,
                    blood_type=blood_type,
                    primary_physician=physician or "Not specified",
                    phone=phone,
                    email=prof_email,
                    allergies=allergies,
                    chronic_conditions=conditions,
                    emergency_contact=emergency,
                    db_path=db_path,
                )
                activate_profile(int(created["id"]), go_home=True)
                st.rerun()


def render_home_page(
    snapshot: DashboardSnapshot,
    config: MediTrackConfig,
    *,
    account_id: int | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Render the MediTrack Home page scoped to the active family member profile."""
    _ = config
    patient = snapshot.patient
    patient_id = int(patient["id"])
    summary = load_home_summary(
        db_path=db_path,
        account_id=account_id,
        patient_id=patient_id,
    )
    notifications = load_profile_notifications(patient_id, db_path=db_path)

    # Pop up a toast once when opening or switching to a family member's profile
    if st.session_state.get("last_toasted_patient_id") != patient_id:
        st.session_state["last_toasted_patient_id"] = patient_id
        urgent_n = sum(1 for n in notifications if n["severity"] == "high")
        if urgent_n > 0:
            st.toast(
                f"{patient['full_name']}: {urgent_n} urgent notification(s) and {len(notifications)} total alert(s).",
                icon="🔔",
            )
        elif notifications:
            st.toast(
                f"{patient['full_name']}: {len(notifications)} upcoming reminder/notification(s).",
                icon="🔔",
            )

    render_page_header(
        "",
        "MediTrack",
        "Your Personal Healthcare Coordination Assistant",
    )

    # Active Family Profile Banner (clear, unmasked for logged-in owner)
    rel = str(patient.get("relationship") or "Self")
    with st.container(border=True):
        p_left, p_right = st.columns([4.0, 1.3])
        with p_left:
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;">
                    <strong style="font-size:1.08rem;color:#0F172A;">{html.escape(str(patient['full_name']))}</strong>
                    <span class="mt-badge mt-badge-teal">{html.escape(rel)}</span>
                    <span style="font-size:0.84rem;color:#64748B;">MRN {html.escape(str(patient['mrn']))}</span>
                </div>
                <div style="font-size:0.85rem;color:#334155;margin-top:0.3rem;">
                    <strong>Age:</strong> {patient['age']} yrs ·
                    <strong>Blood Type:</strong> {html.escape(str(patient['blood_type']))} ·
                    <strong>Doctor:</strong> {html.escape(str(patient['primary_physician']))}<br/>
                    <strong>Allergies:</strong> <span style="color:#991B1B;">{html.escape(str(patient.get('allergies') or 'None known'))}</span> ·
                    <strong>Conditions:</strong> {html.escape(str(patient.get('chronic_conditions') or 'None recorded'))}
                </div>
                """,
                unsafe_allow_html=True,
            )
        with p_right:
            st.button(
                "Switch / Add Profile",
                key="home_manage_profiles_btn",
                width="stretch",
                on_click=open_profile_manager,
            )

    # Profile Notifications Panel (SQLite-backed)
    render_section_header("Notifications", f"{len(notifications)} active for {patient['full_name']}")
    if not notifications:
        st.info(f"All caught up — no pending notifications for {patient['full_name']}.")
    else:
        for idx, note in enumerate(notifications[:6]):
            sev = str(note["severity"])
            badge_cls = (
                "mt-badge-danger"
                if sev == "high"
                else ("mt-badge-warn" if sev == "medium" else "mt-badge-info")
            )
            badge_txt = "Urgent" if sev == "high" else ("Action" if sev == "medium" else "Upcoming")
            n_c1, n_c2 = st.columns([4.4, 1.1])
            with n_c1:
                st.markdown(
                    f"""
                    <div class="mt-card" style="padding:0.7rem 0.95rem;margin-bottom:0.45rem;">
                        <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;">
                            <span class="mt-badge {badge_cls}">{badge_txt}</span>
                            <strong style="font-size:0.9rem;color:#0F172A;">{html.escape(str(note['category']))}: {html.escape(str(note['title']))}</strong>
                        </div>
                        <div style="font-size:0.82rem;color:#475569;margin-top:0.18rem;">
                            {html.escape(str(note['detail']))}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with n_c2:
                target = str(note.get("target_page") or "Home")
                if target in PAGES and target != "Home":
                    st.button(
                        "Open",
                        key=f"home_note_open_{idx}",
                        width="stretch",
                        on_click=navigate_to_page,
                        args=(target,),
                    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Total Patients", str(summary.total_patients), "Family profiles in login")
    with c2:
        render_metric_card("Total Medications", str(summary.total_medications))
    with c3:
        render_metric_card("Total Appointments", str(summary.total_appointments))
    with c4:
        render_metric_card("Total Medical Documents", str(summary.total_medical_documents))

    render_section_header("AI Assistants")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            <div class="mt-agent-card">
                <div class="mt-agent-title">💊 Prescription Intelligence</div>
                <p class="mt-agent-desc">
                    Extract and review medication information from prescriptions.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Open Prescription Agent",
            key="home_open_rx",
            type="primary",
            width="stretch",
            on_click=navigate_to_page,
            args=("Prescription Intelligence",),
        )

    with col2:
        st.markdown(
            """
            <div class="mt-agent-card">
                <div class="mt-agent-title">📅 Predictive Appointment Guardian</div>
                <p class="mt-agent-desc">
                    Predict the possibility of missing scheduled appointments.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Open Appointment Agent",
            key="home_open_ag",
            type="primary",
            width="stretch",
            on_click=navigate_to_page,
            args=("Appointment Guardian",),
        )

    with col3:
        st.markdown(
            """
            <div class="mt-agent-card">
                <div class="mt-agent-title">📄 Personal Health Memory</div>
                <p class="mt-agent-desc">
                    Upload medical reports and ask questions about stored health information.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Open Health Memory",
            key="home_open_phm",
            type="primary",
            width="stretch",
            on_click=navigate_to_page,
            args=("Personal Health Memory",),
        )

    if not summary.appointments_by_status.empty:
        render_section_header("Appointments Overview")
        chart_df = summary.appointments_by_status.copy()
        chart_df["Status"] = chart_df["status"].astype(str).str.replace("_", " ").str.title()
        fig = px.bar(
            chart_df,
            x="Status",
            y="count",
            title="Appointments by Status",
            color_discrete_sequence=["#0D9488"],
            labels={"Status": "Status", "count": "Appointments"},
        )
        st.plotly_chart(_style_chart(fig, height=250), width="stretch")


def _render_rx_warnings(result: PrescriptionAnalysisResult) -> None:
    if result.warnings:
        for warn in result.warnings:
            label = "Allergy Warning" if warn.warning_type == "allergy" else "Duplicate Warning"
            if warn.severity == "high":
                st.error(f"**{label} ({warn.medication_name}):** {warn.message}")
            else:
                st.warning(f"**{label} ({warn.medication_name}):** {warn.message}")
    if result.global_ambiguities:
        st.warning("Ambiguities noted: " + "; ".join(result.global_ambiguities))
    if result.ocr_warnings:
        st.warning("OCR notes: " + "; ".join(result.ocr_warnings))


def render_prescription_intelligence_page(
    snapshot: DashboardSnapshot,
    config: MediTrackConfig,
    db_path: Path | str = DEFAULT_DB_PATH,
    uploads_dir: Path | str = DEFAULT_UPLOADS_DIR,
) -> None:
    """Render simplified Agent 1 Prescription Intelligence page."""
    render_page_header(
        "",
        "Prescription Intelligence",
        "Upload a prescription and let AI extract the medication details.",
    )

    render_ollama_connection_banner(
        config,
        key_prefix="rx",
        note_when_ready="Ready for prescription extraction",
    )

    patient_id = int(snapshot.patient["id"])

    # 1. Upload Prescription
    uploaded_file = st.file_uploader(
        "Upload Prescription (PDF, PNG, JPG, JPEG — max 10 MB)",
        type=["pdf", "png", "jpg", "jpeg"],
        key="rx_uploader",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        try:
            suffix = validate_prescription_upload(uploaded_file.name, file_bytes)
        except UploadValidationError as exc:
            st.error(f"Upload validation failed: {exc}")
        else:
            upload_hash = hashlib.sha256(file_bytes).hexdigest()
            col_prev, col_btn = st.columns([1.2, 1.0])
            with col_prev:
                if suffix == ".pdf":
                    try:
                        preview_png, page_count = render_pdf_preview_png(file_bytes)
                        st.image(
                            preview_png,
                            caption=f"{uploaded_file.name} (Page 1 of {page_count})",
                            width=360,
                        )
                    except Exception:
                        st.caption(f"Ready: {uploaded_file.name} (PDF)")
                else:
                    st.image(file_bytes, caption=uploaded_file.name, width=360)

            with col_btn:
                st.caption(f"File: {uploaded_file.name} ({len(file_bytes) / 1024:.1f} KB)")
                # 2. Analyse Prescription
                if st.button("Analyse Prescription", type="primary", key="rx_analyze_btn"):
                    # 3. Spinner while local OCR and Qwen3:4B run
                    with st.spinner(
                        "Running local OCR and Qwen3:4B extraction (local AI processing may take a minute)..."
                    ):
                        try:
                            result = analyze_prescription_upload(
                                patient_id=patient_id,
                                filename=uploaded_file.name,
                                file_bytes=file_bytes,
                                db_path=db_path,
                            )
                        except (UploadValidationError, OCRError) as exc:
                            st.session_state["rx_last_error"] = f"Document extraction failed: {exc}"
                        except OllamaError as exc:
                            st.session_state["rx_last_error"] = (
                                f"Local Ollama ({config.default_model}) error: {exc}. "
                                f"Check that Ollama is running at {config.chat_endpoint}."
                            )
                        except PrescriptionParseError as exc:
                            st.session_state["rx_last_error"] = f"Prescription parsing failed: {exc}"
                        else:
                            st.session_state.pop("rx_last_error", None)
                            st.session_state.pop("rx_last_save_msg", None)
                            st.session_state["rx_agent_state"] = {
                                "upload_hash": upload_hash,
                                "filename": uploaded_file.name,
                                "file_bytes": file_bytes,
                                "result": result,
                            }

    if st.session_state.get("rx_last_error"):
        err_col1, err_col2 = st.columns([3.8, 1.3])
        with err_col1:
            st.error(st.session_state["rx_last_error"])
        with err_col2:
            if st.button(
                "Connect / Restart Ollama",
                key="rx_error_connect_btn",
                type="primary",
                width="stretch",
            ):
                with st.spinner("Connecting to local Ollama..."):
                    ok, msg = start_local_ollama_service(config)
                st.session_state.pop("ollama_status_cache", None)
                if ok:
                    st.session_state.pop("rx_last_error", None)
                    st.session_state["rx_last_save_msg"] = msg
                else:
                    st.session_state["rx_last_error"] = msg
                st.rerun()
    if st.session_state.get("rx_last_save_msg"):
        st.success(st.session_state["rx_last_save_msg"])

    agent_state = st.session_state.get("rx_agent_state")
    if agent_state:
        result: PrescriptionAnalysisResult = agent_state["result"]
        upload_hash = str(agent_state["upload_hash"])
        saved_hashes: set[str] = st.session_state.setdefault("rx_saved_hashes", set())
        already_saved = upload_hash in saved_hashes

        render_section_header("Extracted Medications", str(agent_state["filename"]))

        m1, m2, m3 = st.columns(3)
        with m1:
            render_metric_card("OCR Confidence", _format_confidence(result.ocr_confidence))
        with m2:
            render_metric_card("LLM Confidence", _format_confidence(result.llm_confidence))
        with m3:
            render_metric_card("Entries Found", str(len(result.medications)))

        # 5. Missing fields, ambiguities, allergy and duplicate warnings
        _render_rx_warnings(result)

        with st.expander("Inspect Raw OCR Text", expanded=False):
            st.text_area(
                "Raw OCR Text",
                value=result.raw_ocr_text,
                height=140,
                disabled=True,
                key=f"rx_raw_ocr_{upload_hash}",
            )

        if result.medications:
            # 4. Summary table of extracted entries
            summary_rows = [
                {
                    "Medicine": med.medication_name or "Missing",
                    "Dosage": med.dosage or "Missing",
                    "Frequency": med.frequency or "Missing",
                    "Route": med.route or "Missing",
                    "Missing Fields": ", ".join(med.missing_fields) if med.missing_fields else "None",
                    "Ambiguities": "; ".join(med.ambiguities) if med.ambiguities else "None",
                }
                for med in result.medications
            ]
            st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

            if already_saved:
                st.info("Approved medications from this prescription have already been saved.")

            render_section_header("Review, Edit & Approve")
            decisions: list[str] = []
            edited_entries: list[dict[str, str]] = []

            for idx, med in enumerate(result.medications):
                missing_str = ", ".join(med.missing_fields) if med.missing_fields else "None"
                amb_str = "; ".join(med.ambiguities) if med.ambiguities else "None"
                st.markdown(
                    f"""
                    <div class="mt-card mt-card-accent">
                        <strong>Entry #{idx + 1}: {html.escape(med.medication_name or 'Unspecified Medication')}</strong>
                        <div style="font-size:0.83rem;color:#475569;margin-top:0.2rem;">
                            Missing fields: {html.escape(missing_str)} · Ambiguities: {html.escape(amb_str)}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # 6. Editable fields
                prefix = f"rx_{upload_hash}_{idx}"
                c1, c2, c3, c4 = st.columns(4)
                med_name = c1.text_input("Medicine Name *", value=med.medication_name or "", key=f"{prefix}_name")
                dosage = c2.text_input("Dosage *", value=med.dosage or "", key=f"{prefix}_dosage")
                frequency = c3.text_input("Frequency *", value=med.frequency or "", key=f"{prefix}_freq")
                route = c4.text_input("Route *", value=med.route or "", key=f"{prefix}_route")

                c5, c6, c7, c8 = st.columns(4)
                end_date = c5.text_input("Duration / End Date", value=med.end_date or "", key=f"{prefix}_end")
                start_date = c6.text_input("Start Date", value=med.start_date or "", key=f"{prefix}_start")
                prescriber = c7.text_input("Prescriber", value=med.prescriber or "", key=f"{prefix}_prescriber")
                indication = c8.text_input("Indication", value=med.indication or "", key=f"{prefix}_indication")

                c9, c10 = st.columns([1, 2])
                next_refill = c9.text_input("Next Refill Date", value=med.next_refill_date or "", key=f"{prefix}_refill")
                notes = c10.text_input("Special Instructions", value=med.notes or "", key=f"{prefix}_notes")

                # 7. Approve / Reject controls (never auto-approved)
                decision = st.radio(
                    f"Decision for Entry #{idx + 1}",
                    options=["Pending Review", "Approve", "Reject"],
                    index=0,
                    horizontal=True,
                    key=f"{prefix}_decision",
                )
                decisions.append(decision)
                edited_entries.append(
                    {
                        "medication_name": med_name,
                        "dosage": dosage,
                        "frequency": frequency,
                        "route": route,
                        "end_date": end_date,
                        "start_date": start_date,
                        "prescriber": prescriber,
                        "indication": indication,
                        "next_refill_date": next_refill,
                        "notes": notes,
                    }
                )

            # 8. Save Approved Medications
            if st.button(
                "Save Approved Medications",
                type="primary",
                disabled=already_saved,
                key="rx_save_btn",
            ):
                approved_inputs: list[VerifiedMedicationInput] = []
                missing_errors: list[str] = []
                rejected_count = 0

                for idx, (decision, entry) in enumerate(zip(decisions, edited_entries)):
                    if decision == "Reject":
                        rejected_count += 1
                        continue
                    if decision != "Approve":
                        continue

                    req_missing = [
                        label
                        for label, val in (
                            ("Medicine Name", entry["medication_name"]),
                            ("Dosage", entry["dosage"]),
                            ("Frequency", entry["frequency"]),
                            ("Route", entry["route"]),
                        )
                        if not val.strip()
                    ]
                    if req_missing:
                        missing_errors.append(
                            f"Entry #{idx + 1}: missing {', '.join(req_missing)}"
                        )
                        continue

                    approved_inputs.append(
                        VerifiedMedicationInput(
                            medication_name=entry["medication_name"].strip(),
                            dosage=entry["dosage"].strip(),
                            frequency=entry["frequency"].strip(),
                            route=entry["route"].strip(),
                            verified=True,
                            prescriber=entry["prescriber"].strip(),
                            indication=entry["indication"].strip(),
                            start_date=entry["start_date"].strip() or None,
                            end_date=entry["end_date"].strip() or None,
                            next_refill_date=entry["next_refill_date"].strip() or None,
                            status="active",
                            notes=entry["notes"].strip(),
                        )
                    )

                if missing_errors:
                    st.error("Required fields missing: " + "; ".join(missing_errors))
                elif not approved_inputs:
                    if rejected_count == len(decisions):
                        st.info("All entries were rejected. No medications were saved.")
                    else:
                        st.warning("Select 'Approve' on at least one medication before saving.")
                else:
                    try:
                        save_res = save_approved_medications_safe(
                            patient_id=patient_id,
                            approved_medications=approved_inputs,
                            analysis_result=result,
                            uploaded_filename=str(agent_state["filename"]),
                            uploaded_bytes=bytes(agent_state["file_bytes"]),
                            uploads_dir=uploads_dir,
                            db_path=db_path,
                        )
                    except (DuplicateSubmissionError, PrescriptionVerificationError, ValueError) as exc:
                        st.warning(str(exc))
                    else:
                        saved_hashes.add(upload_hash)
                        st.session_state["rx_last_save_msg"] = (
                            f"Saved {len(save_res.saved_medication_ids)} verified medication(s) "
                            f"and archived the original prescription (Document #{save_res.saved_document_id})."
                        )
                        st.rerun()
        else:
            st.warning("No medication entries were extracted. Inspect the raw OCR text above.")

    meds = snapshot.medications
    if not meds.empty:
        with st.expander(f"Saved Medications ({len(meds)})", expanded=False):
            st.dataframe(
                meds[["medication_name", "dosage", "frequency", "route", "status", "notes"]],
                width="stretch",
                hide_index=True,
            )


def render_appointment_guardian_page(
    snapshot: DashboardSnapshot,
    config: MediTrackConfig,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Render Agent 3 Appointment Guardian with next-visit extraction, improvement goals, and risk prediction."""
    _ = config
    render_page_header(
        "",
        "Appointment Guardian",
        "Find when to book your next visit, pre-fill appointment details from medical files, track pre-visit improvements, and check attendance risk.",
    )

    render_ollama_connection_banner(
        config,
        key_prefix="ag",
        note_when_ready="Ready for AI document & improvement analysis",
    )

    patient_id = int(snapshot.patient["id"])
    appts = snapshot.appointments
    guardian_records = load_appointment_guardian_records(patient_id=patient_id, db_path=db_path)
    latest_by_appt: dict[int, dict[str, Any]] = guardian_records["latest_by_appointment"]
    pending_actions: list[dict[str, Any]] = guardian_records["pending_actions"]

    today = date.today()
    # Apply pre-fill BEFORE instantiating any form widgets
    pending_prefill: AppointmentGuidancePlan | None = st.session_state.pop("ag_apply_prefill", None)
    if pending_prefill is not None:
        st.session_state["ag_form_title"] = pending_prefill.appointment_title
        st.session_state["ag_form_doctor"] = pending_prefill.doctor_name
        st.session_state["ag_form_specialty"] = pending_prefill.specialty
        st.session_state["ag_form_location"] = pending_prefill.location
        try:
            st.session_state["ag_form_appt_date"] = (
                date.fromisoformat(pending_prefill.recommended_date)
                if pending_prefill.recommended_date
                else today + timedelta(days=14)
            )
        except ValueError:
            st.session_state["ag_form_appt_date"] = today + timedelta(days=14)
        try:
            hh, mm = pending_prefill.recommended_time.split(":")[:2]
            st.session_state["ag_form_appt_time"] = dt_time(int(hh), int(mm))
        except Exception:
            st.session_state["ag_form_appt_time"] = dt_time(9, 30)
        st.session_state["ag_form_prep"] = pending_prefill.prep_instructions

    st.session_state.setdefault("ag_form_title", "Endocrinology Follow-Up")
    st.session_state.setdefault("ag_form_doctor", "Dr. Elena Rostova, MD")
    st.session_state.setdefault("ag_form_specialty", "Endocrinology")
    st.session_state.setdefault("ag_form_location", "Main Clinic")
    st.session_state.setdefault("ag_form_appt_date", today + timedelta(days=14))
    st.session_state.setdefault("ag_form_appt_time", dt_time(9, 30))
    st.session_state.setdefault("ag_form_prep", "")

    # SECTION 1: Extract Next Appointment & Pre-Visit Improvement Goals
    render_section_header(
        "Next Appointment & Improvement Plan",
        "Auto-fills booking details from uploaded reports or stored records",
    )
    g_col1, g_col2 = st.columns([1.45, 1.0])
    with g_col1:
        ag_file = st.file_uploader(
            "Upload discharge summary, clinic note, or lab report (PDF, DOCX, PNG, JPG, TXT)",
            type=["pdf", "docx", "png", "jpg", "jpeg", "txt", "md"],
            key="ag_doc_uploader",
        )
    with g_col2:
        st.markdown("<div style='height:1.55rem;'></div>", unsafe_allow_html=True)
        b_extract, b_records = st.columns(2)
        with b_extract:
            extract_clicked = st.button(
                "Analyse File & Pre-Fill",
                type="primary",
                key="ag_extract_file_btn",
                width="stretch",
            )
        with b_records:
            analyze_rec_clicked = st.button(
                "Analyse Stored Records",
                key="ag_analyze_records_btn",
                width="stretch",
            )

    if extract_clicked:
        if ag_file is None:
            st.warning("Please upload a medical file first to extract next appointment details.")
        else:
            with st.spinner("Extracting follow-up date, booking details, and improvement goals..."):
                try:
                    plan = extract_appointment_guidance_from_upload(
                        patient_id=patient_id,
                        filename=ag_file.name,
                        raw_bytes=ag_file.getvalue(),
                        db_path=db_path,
                    )
                except Exception as exc:
                    st.error(f"Could not extract appointment guidance: {exc}")
                else:
                    st.session_state["ag_guidance_plan"] = plan
                    st.session_state["ag_apply_prefill"] = plan
                    st.session_state["ag_last_notice"] = (
                        f"Extracted next-appointment details from '{ag_file.name}' and pre-filled the booking form below."
                    )
                    st.rerun()

    if analyze_rec_clicked:
        with st.spinner("Analyzing upcoming appointments, follow-up tasks, and recent documents..."):
            try:
                plan = load_patient_appointment_improvement_plan(
                    patient_id=patient_id,
                    db_path=db_path,
                )
            except Exception as exc:
                st.error(f"Could not analyze stored records: {exc}")
            else:
                st.session_state["ag_guidance_plan"] = plan
                st.session_state["ag_apply_prefill"] = plan
                st.session_state["ag_last_notice"] = (
                    "Updated next-appointment timing and pre-visit improvement goals from stored patient records."
                )
                st.rerun()

    guidance_plan: AppointmentGuidancePlan | None = st.session_state.get("ag_guidance_plan")
    if guidance_plan is not None and int(guidance_plan.patient_id) == patient_id:
        urg_cls = (
            "mt-badge-danger"
            if guidance_plan.booking_urgency == "Priority"
            else ("mt-badge-warn" if guidance_plan.booking_urgency == "Soon" else "mt-badge-ok")
        )
        mode_tag = (
            f"Analyzed by {guidance_plan.model_name}"
            if guidance_plan.used_llm
            else "Structured Document Extraction (Offline Fallback)"
        )
        with st.container(border=True):
            st.markdown(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                    <strong style="font-size:1.0rem;color:#0F172A;">When to Book: {html.escape(guidance_plan.recommended_timeframe)}</strong>
                    <div>
                        <span class="mt-badge {urg_cls}">{html.escape(guidance_plan.booking_urgency)}</span>
                        <span class="mt-badge mt-badge-info" style="margin-left:0.3rem;">{html.escape(mode_tag)}</span>
                    </div>
                </div>
                <div style="font-size:0.86rem;color:#334155;margin-top:0.35rem;">
                    <strong>Suggested Visit:</strong> {html.escape(guidance_plan.appointment_title)} with {html.escape(guidance_plan.doctor_name)} ({html.escape(guidance_plan.specialty)})<br/>
                    <strong>Target Visit Date:</strong> {html.escape(guidance_plan.recommended_date or 'Verify with clinic')} ·
                    <strong>Book Appointment By:</strong> {html.escape(guidance_plan.book_by_date or 'As soon as possible')}
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("**What to Improve & Prepare Before Next Appointment:**")
            for goal in guidance_plan.improvement_goals:
                st.markdown(f"- {goal}")
            st.caption(guidance_plan.summary_notes)

    # SECTION 2: Create / Book Appointment (Pre-filled when analyzed above)
    render_section_header("Create Appointment")
    with st.form("ag_create_appointment_form", clear_on_submit=False):
        r1c1, r1c2, r1c3, r1c4 = st.columns([1.4, 1.2, 1.0, 1.0])
        new_title = r1c1.text_input("Appointment Title", key="ag_form_title")
        new_doctor = r1c2.text_input("Doctor Name", key="ag_form_doctor")
        new_specialty = r1c3.text_input("Specialty", key="ag_form_specialty")
        new_location = r1c4.text_input("Location", key="ag_form_location")

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        appt_date = r2c1.date_input("Appointment Date", key="ag_form_appt_date")
        appt_time = r2c2.time_input("Appointment Time", key="ag_form_appt_time")
        booked_date = r2c3.date_input("Booking Date", value=today)
        booked_time = r2c4.time_input("Booking Time", value=dt_time(9, 0))

        new_prep = st.text_input(
            "Pre-Visit Goals & Preparation Notes",
            key="ag_form_prep",
            placeholder="e.g. Repeat HbA1c, bring 14-day glucose & BP log",
        )

        submitted = st.form_submit_button("Create Appointment", type="primary")
        if submitted:
            appt_dt = datetime.combine(appt_date, appt_time)
            sched_dt = datetime.combine(booked_date, booked_time)
            if not new_title.strip() or not new_doctor.strip() or not new_specialty.strip():
                st.error("Appointment title, doctor name, and specialty are required.")
            elif appt_dt < sched_dt:
                st.error("Appointment date/time cannot be earlier than the booking timestamp.")
            else:
                created_id = create_appointment_record(
                    patient_id=patient_id,
                    title=new_title.strip(),
                    provider_name=new_doctor.strip(),
                    specialty=new_specialty.strip(),
                    location=new_location.strip() or "Main Clinic",
                    scheduled_at=sched_dt.isoformat(),
                    appointment_at=appt_dt.isoformat(),
                    prep_instructions=new_prep.strip(),
                    db_path=db_path,
                )
                st.session_state["ag_last_created_id"] = created_id
                st.session_state["ag_last_notice"] = (
                    f"Created appointment #{created_id}: {new_title.strip()}."
                )
                st.rerun()

    if st.session_state.get("ag_last_notice"):
        st.success(st.session_state["ag_last_notice"])

    live_assessments: dict[int, AppointmentAssessment] = st.session_state.setdefault(
        "ag_assessments", {}
    )

    # SECTION 2: Appointment Predictions
    render_section_header("Appointment Predictions")
    st.caption(
        "Risk scores are statistical estimates from historical scheduling patterns, not certainties."
    )

    upcoming_df = (
        appts[appts["status"].isin(["scheduled", "confirmed"])]
        if not appts.empty
        else appts
    )

    if upcoming_df.empty:
        st.info("No upcoming scheduled or confirmed appointments.")
    else:
        btn_col1, btn_col2 = st.columns([1.2, 2.0])
        with btn_col1:
            if st.button(
                "Predict Appointment Risk",
                type="primary",
                key="ag_assess_all_btn",
            ):
                try:
                    batch = assess_patient_upcoming_appointments(
                        patient_id=patient_id,
                        persist_predictions=True,
                        log_activity=True,
                        db_path=db_path,
                    )
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")
                else:
                    for item in batch:
                        live_assessments[item.appointment_id] = item
                    st.session_state["ag_last_notice"] = (
                        f"Updated risk predictions for {len(batch)} upcoming appointment(s)."
                    )
                    st.rerun()

        last_created_id = st.session_state.get("ag_last_created_id")
        if last_created_id is not None:
            with btn_col2:
                if st.button(
                    f"Predict New Appointment (#{last_created_id})",
                    key="ag_assess_new_btn",
                ):
                    try:
                        assessed = assess_single_appointment(
                            appointment_id=int(last_created_id),
                            persist_prediction=True,
                            log_activity=True,
                            db_path=db_path,
                        )
                    except Exception as exc:
                        st.error(f"Could not predict appointment #{last_created_id}: {exc}")
                    else:
                        live_assessments[int(last_created_id)] = assessed
                        st.session_state["ag_last_notice"] = (
                            f"Predicted risk for appointment #{last_created_id}."
                        )
                        st.rerun()

        table_rows: list[dict[str, Any]] = []
        assessed_cards: list[tuple[int, str, str, str, list[dict[str, Any]], AppointmentAssessment | None]] = []

        for _, row in upcoming_df.iterrows():
            appt_id = int(row["id"])
            sched_raw = row.get("scheduled_at") if "scheduled_at" in row else None
            has_booking_ts = isinstance(sched_raw, str) and bool(sched_raw.strip())
            live_item = live_assessments.get(appt_id)
            saved_item = latest_by_appt.get(appt_id)

            if not has_booking_ts:
                risk_text = "Unknown"
                prob_text = "Insufficient booking history"
                explanation = ""
                factors_list: list[dict[str, Any]] = []
            elif live_item is not None and live_item.prediction_available and live_item.no_show_probability is not None:
                risk_text = _risk_label(live_item.risk_level)
                prob_text = f"{live_item.no_show_probability:.1%}"
                explanation = live_item.explanation_text
                factors_list = [
                    {
                        "Factor": f.factor_name,
                        "Details": f.observed_summary,
                        "Impact": f"{f.probability_delta:+.1%}",
                    }
                    for f in live_item.contributing_factors
                ]
            elif saved_item is not None:
                risk_text = _risk_label(str(saved_item["risk_level"]))
                prob_text = f"{float(saved_item['no_show_probability']):.1%}"
                explanation = str(saved_item["explanation_text"])
                factors_list = [
                    {
                        "Factor": f.get("factor_name", ""),
                        "Details": f.get("observed_summary", ""),
                        "Impact": f"{float(f.get('probability_delta', 0.0)):+.1%}",
                    }
                    for f in saved_item.get("contributing_factors", [])
                ]
            else:
                risk_text = "Unknown"
                prob_text = "Not assessed yet"
                explanation = ""
                factors_list = []

            table_rows.append(
                {
                    "ID": appt_id,
                    "Appointment": f"{row['title']} ({row['provider_name']})",
                    "Date": str(row["appointment_at"]),
                    "Risk Level": risk_text,
                    "No-Show Probability": prob_text,
                }
            )
            if has_booking_ts and explanation:
                assessed_cards.append(
                    (
                        appt_id,
                        str(row["title"]),
                        risk_text,
                        explanation,
                        factors_list,
                        live_item,
                    )
                )

        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

        for appt_id, title, risk_text, explanation, factors_list, live_item in assessed_cards:
            st.markdown(
                f"""
                <div class="mt-card mt-card-accent">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">
                        <strong>#{appt_id} · {html.escape(title)}</strong>
                        {status_badge(risk_text.lower())}
                    </div>
                    <div style="font-size:0.86rem;color:#334155;margin-top:0.35rem;">
                        {html.escape(explanation)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if factors_list:
                with st.expander(f"Contributing Factors (#{appt_id})", expanded=False):
                    st.dataframe(pd.DataFrame(factors_list), width="stretch", hide_index=True)

            if live_item is not None and live_item.prediction_available and live_item.recommended_action is not None:
                if st.button(f"Propose Reminder (#{appt_id})", key=f"ag_queue_{appt_id}"):
                    action_id = queue_appointment_reminder(assessment=live_item, db_path=db_path)
                    st.session_state["ag_last_notice"] = (
                        f"Created reminder suggestion #{action_id} for appointment #{appt_id}."
                    )
                    st.rerun()

    # SECTION 3: Reminder Approval
    render_section_header("Reminder Approval")
    st.caption(
        "Approving records your decision in SQLite only. MediTrack never sends SMS automatically."
    )
    if not pending_actions:
        st.info("No pending reminder suggestions.")
    else:
        for action in pending_actions:
            action_id = int(action["id"])
            st.markdown(
                f"""
                <div class="mt-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <strong>Reminder Suggestion #{action_id} (Appt #{action.get('appointment_id')})</strong>
                        {status_badge(str(action['status']))}
                    </div>
                    <div style="font-size:0.86rem;color:#334155;margin-top:0.35rem;">
                        <strong>Suggested Message:</strong> {html.escape(str(action['proposed_message']))}<br/>
                        <strong>Reason:</strong> {html.escape(str(action['rationale']))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            b1, b2, _ = st.columns([1, 1, 4])
            if b1.button("Approve", key=f"ag_approve_{action_id}", type="primary"):
                review_appointment_reminder(
                    action_id=action_id,
                    decision="approved",
                    approved_by="streamlit_user",
                    db_path=db_path,
                )
                st.session_state["ag_last_notice"] = (
                    f"Recorded approval for reminder suggestion #{action_id} (no SMS sent)."
                )
                st.rerun()
            if b2.button("Reject", key=f"ag_reject_{action_id}"):
                review_appointment_reminder(
                    action_id=action_id,
                    decision="rejected",
                    approved_by="streamlit_user",
                    db_path=db_path,
                )
                st.session_state["ag_last_notice"] = (
                    f"Recorded rejection for reminder suggestion #{action_id}."
                )
                st.rerun()


def _set_phm_question(prompt_text: str) -> None:
    st.session_state["phm_question_input"] = prompt_text


def render_personal_health_memory_page(
    snapshot: DashboardSnapshot,
    config: MediTrackConfig,
    db_path: Path | str = DEFAULT_DB_PATH,
    uploads_dir: Path | str = HEALTH_MEMORY_UPLOADS_DIR,
    vector_dir: Path | str = FAISS_INDEX_DIR,
) -> None:
    """Render simplified, interactive Agent 4 Personal Health Memory page."""
    render_page_header(
        "",
        "Personal Health Memory",
        "Upload your medical documents, remove files you no longer need, and ask grounded AI questions.",
    )

    patient_id = int(snapshot.patient["id"])
    patient_name = str(snapshot.patient["full_name"])
    docs = snapshot.medical_documents
    memory_state = load_personal_health_memory_state(patient_id=patient_id, db_path=db_path)
    indexed_doc_ids: set[int] = set(memory_state.get("indexed_document_ids") or set())
    chat_history: list[dict[str, Any]] = memory_state["chat_history"]

    # Live Ollama / Qwen3:4B status bar
    render_ollama_connection_banner(
        config,
        key_prefix="phm",
        note_when_ready="RAG answers powered locally",
        right_label=f"Patient vault: {patient_name}",
    )

    if st.session_state.get("phm_last_error"):
        st.error(st.session_state["phm_last_error"])
    if st.session_state.get("phm_last_notice"):
        st.success(st.session_state["phm_last_notice"])

    # SECTION 1 & 2: Clean Upload + Manage Uploaded Files workspace
    col_upload, col_docs = st.columns([1.0, 1.45], gap="large")

    with col_upload:
        render_section_header("Upload Document")
        with st.container(border=True):
            uploaded = st.file_uploader(
                "Select a medical file",
                type=["pdf", "docx", "png", "jpg", "jpeg", "txt", "md", "csv", "json"],
                key="phm_file_uploader",
                help="Supports PDF, DOCX, PNG, JPG, TXT, MD, CSV, and JSON up to 10 MB.",
            )
            doc_type = st.selectbox(
                "Document Category",
                options=[
                    "Lab Report",
                    "Prescription",
                    "Clinical Note",
                    "Discharge Summary",
                    "Medical Record",
                ],
                index=0,
                key="phm_doc_type_select",
            )
            if st.button(
                "Upload and Index Document",
                type="primary",
                key="phm_upload_btn",
                width="stretch",
            ):
                if uploaded is None:
                    st.warning("Please select a file before uploading.")
                else:
                    with st.spinner("Reading file and indexing into your personal health vault..."):
                        try:
                            ingest_res = ingest_health_memory_document(
                                patient_id=patient_id,
                                filename=uploaded.name,
                                raw_bytes=uploaded.getvalue(),
                                doc_type=doc_type,
                                db_path=db_path,
                                uploads_dir=uploads_dir,
                                vector_dir=vector_dir,
                            )
                        except Exception as exc:
                            st.session_state["phm_last_error"] = f"Document upload failed: {exc}"
                            st.session_state.pop("phm_last_notice", None)
                        else:
                            st.session_state.pop("phm_last_error", None)
                            if ingest_res.deduplicated:
                                st.session_state["phm_last_notice"] = (
                                    f"'{ingest_res.filename}' is already in your documents."
                                )
                            else:
                                st.session_state["phm_last_notice"] = (
                                    f"Uploaded and indexed '{ingest_res.filename}' "
                                    f"({ingest_res.page_count} page(s))."
                                )
                            st.rerun()

    with col_docs:
        render_section_header("Uploaded Documents", f"Scoped to {patient_name}")
        if docs.empty:
            st.info("No documents stored yet. Upload a medical report on the left to begin.")
        else:
            show_rag_only = st.checkbox(
                "Show RAG-searchable uploaded files only",
                value=False,
                key="phm_rag_only_filter",
            )
            docs_display = docs.copy()
            docs_display["_is_indexed"] = docs_display["id"].astype(int).isin(indexed_doc_ids)
            if show_rag_only:
                docs_display = docs_display[docs_display["_is_indexed"]]

            docs_display = docs_display.sort_values(
                by=["_is_indexed", "id"],
                ascending=[False, False],
            )

            if docs_display.empty:
                st.info("No RAG-indexed uploaded files yet. Upload a document to search it with AI.")
            else:
                for _, row in docs_display.iterrows():
                    doc_id = int(row["id"])
                    doc_title = str(row["title"])
                    doc_cat = str(row["document_type"])
                    doc_date = str(row["document_date"])
                    pages = int(row["page_count"]) if "page_count" in row and pd.notna(row["page_count"]) else 1
                    is_indexed = bool(row["_is_indexed"])
                    status_pill = (
                        status_badge("indexed")
                        if is_indexed
                        else '<span class="mt-badge mt-badge-info">Record Only</span>'
                    )

                    with st.container(border=True):
                        c_info, c_del = st.columns([4.2, 1.0])
                        with c_info:
                            st.markdown(
                                f"""
                                <div style="display:flex;align-items:center;flex-wrap:wrap;gap:0.45rem;">
                                    <strong style="color:#0F172A;font-size:0.95rem;">{html.escape(doc_title)}</strong>
                                    {status_pill}
                                </div>
                                <div style="font-size:0.81rem;color:#64748B;margin-top:0.2rem;">
                                    {html.escape(doc_cat)} · {html.escape(doc_date)} · {pages} page(s)
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                        with c_del:
                            if st.button(
                                "Delete",
                                key=f"phm_delete_{doc_id}",
                                help=f"Remove {doc_title}",
                                width="stretch",
                            ):
                                removed = delete_health_memory_document(
                                    patient_id=patient_id,
                                    document_id=doc_id,
                                    db_path=db_path,
                                    uploads_dir=uploads_dir,
                                    vector_dir=vector_dir,
                                )
                                if removed is not None:
                                    st.session_state["phm_last_notice"] = (
                                        f"Deleted '{removed['title']}'."
                                    )
                                    st.session_state.pop("phm_last_error", None)
                                    prev_ans = st.session_state.get("phm_last_answer")
                                    if prev_ans is not None and any(
                                        c.filename == doc_title or c.document_id == doc_id
                                        for c in getattr(prev_ans, "citations", [])
                                    ):
                                        st.session_state.pop("phm_last_answer", None)
                                    st.rerun()

    # SECTION 3: Ask Your Health Memory (Conversational RAG Q&A)
    render_section_header("Ask Your Health Memory")
    sample_questions = (
        "What did my prescription mention about Metformin and Lisinopril?",
        "Summarize my uploaded medical documents.",
        "What follow-up instructions were recorded?",
    )
    q_cols = st.columns(len(sample_questions))
    for i, sample_q in enumerate(sample_questions):
        q_cols[i].button(
            sample_q,
            key=f"phm_quick_q_{i}",
            on_click=_set_phm_question,
            args=(sample_q,),
            width="stretch",
        )

    ask_col1, ask_col2 = st.columns([4.2, 1.1])
    with ask_col1:
        question = st.text_input(
            "Ask a question",
            key="phm_question_input",
            placeholder="What did my previous medical report mention?",
            label_visibility="collapsed",
        )
    with ask_col2:
        ask_clicked = st.button(
            "Ask MediTrack",
            type="primary",
            key="phm_ask_btn",
            width="stretch",
        )

    if ask_clicked:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner(f"Searching your documents and asking {config.default_model}..."):
                try:
                    answer_obj = ask_personal_health_memory(
                        patient_id=patient_id,
                        question=question.strip(),
                        save_history=True,
                        db_path=db_path,
                        uploads_dir=uploads_dir,
                        vector_dir=vector_dir,
                    )
                except Exception as exc:
                    st.error(f"Could not answer question: {exc}")
                else:
                    st.session_state["phm_last_answer"] = answer_obj
                    st.rerun()

    last_answer: MemoryAnswer | None = st.session_state.get("phm_last_answer")
    if last_answer is not None and int(last_answer.patient_id) == patient_id:
        with st.container(border=True):
            mode_badge = (
                f'<span class="mt-badge mt-badge-ok">✨ Answered with {html.escape(last_answer.model_name)} RAG</span>'
                if last_answer.used_llm
                else '<span class="mt-badge mt-badge-warn">📄 Direct Document Excerpts</span>'
            )
            st.markdown(
                f"<div style='margin-bottom:0.45rem;'>{mode_badge}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(last_answer.answer)

        if last_answer.citations:
            render_section_header("Sources")
            for idx, cit in enumerate(last_answer.citations, start=1):
                with st.expander(
                    f"[{idx}] {cit.filename} — Page {cit.page_number}",
                    expanded=(idx == 1),
                ):
                    st.markdown(f"**{cit.filename}** (Page {cit.page_number})")
                    st.write(cit.excerpt)
        st.caption(last_answer.disclaimer)

    if chat_history:
        with st.expander(f"Recent Questions ({len(chat_history)})", expanded=False):
            for turn in chat_history:
                st.markdown(f"**Q:** {turn['question']}")
                st.markdown(str(turn["answer"]))
                cits = turn.get("citations") or []
                if cits:
                    st.caption(
                        "Sources: " + ", ".join(f"{c['filename']} (p.{c['page_number']})" for c in cits)
                    )
                st.divider()


def render_database_viewer_page(
    *,
    account_id: int | None = None,
    patient_id: int | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Render the read-only MediTrack SQLite Database Viewer scoped to the active profile."""
    render_page_header(
        "",
        "MediTrack Database",
        "Read-only SQLite inspector scoped to your active family profile. Records cannot be edited or deleted here.",
    )

    top_c1, top_c2, top_c3 = st.columns([2.2, 1.0, 1.0])
    with top_c1:
        selected_table = st.selectbox(
            "Select Table",
            options=list(DATABASE_VIEWER_TABLES),
            key="db_viewer_table_select",
        )
    with top_c2:
        st.markdown("<div style='height:1.7rem;'></div>", unsafe_allow_html=True)
        st.button("Refresh", key="db_viewer_refresh_btn", width="stretch")
    with top_c3:
        st.markdown("<div style='height:1.7rem;'></div>", unsafe_allow_html=True)
        st.button(
            "Close Viewer",
            key="db_viewer_close_btn",
            width="stretch",
            on_click=close_database_viewer,
        )

    mask_contacts = st.checkbox(
        "Mask personal contact details (for screen-sharing)",
        value=(account_id is None),
        key="db_viewer_mask_toggle",
    )

    preview = fetch_readonly_table_preview(
        selected_table,
        db_path=db_path,
        patient_id=patient_id,
        account_id=account_id,
        mask_contacts=mask_contacts,
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        render_metric_card("Table", preview.table_name)
    with m2:
        render_metric_card("Total Rows", str(preview.row_count))
    with m3:
        render_metric_card("Columns", str(len(preview.columns)))

    st.caption(f"Columns: {', '.join(preview.columns)}")
    if preview.masked_columns:
        st.caption(
            "Privacy masking applied to personal contact columns: "
            + ", ".join(preview.masked_columns)
        )

    if preview.dataframe.empty:
        st.info(f"Table '{preview.table_name}' currently has 0 rows for this profile.")
    else:
        st.dataframe(preview.dataframe, width="stretch", hide_index=True)

"""MediTrack Streamlit entrypoint with family login, multi-profile isolation, and 3 AI agents."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import streamlit as st

from config import load_config
from database import DEFAULT_DB_PATH, fetch_profiles_for_account, initialize_database
from services import load_dashboard_snapshot, start_local_ollama_service
from ui_theme import inject_theme
from views import (
    PAGE_LABELS,
    PAGES,
    activate_profile,
    close_database_viewer,
    get_cached_ollama_status,
    logout_account,
    open_database_viewer,
    open_profile_manager,
    render_appointment_guardian_page,
    render_database_viewer_page,
    render_home_page,
    render_login_page,
    render_personal_health_memory_page,
    render_prescription_intelligence_page,
    render_profiles_page,
)


def _sync_sidebar_navigation() -> None:
    selected = st.session_state.get("nav_radio", "Home")
    if selected in PAGES:
        st.session_state["current_page"] = selected
    st.session_state["show_database_viewer"] = False
    st.session_state["show_profile_manager"] = False


def _on_profile_select() -> None:
    selected_id = st.session_state.get("profile_selector")
    if selected_id is not None:
        activate_profile(int(selected_id), go_home=False)


def main() -> None:
    st.set_page_config(
        page_title="MediTrack",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()
    initialize_database(db_path=DEFAULT_DB_PATH, seed_if_empty=True)

    account = st.session_state.get("auth_account")
    if not account:
        render_login_page(db_path=DEFAULT_DB_PATH)
        return

    config = load_config()
    if (
        "unittest" not in sys.modules
        and not st.session_state.get("ollama_auto_attempted", False)
    ):
        st.session_state["ollama_auto_attempted"] = True
        status_now = get_cached_ollama_status(config, force_refresh=True)
        if not status_now.get("running"):
            start_local_ollama_service(config)
            get_cached_ollama_status(config, force_refresh=True)

    account_id = int(account["id"])
    profiles = fetch_profiles_for_account(account_id, db_path=DEFAULT_DB_PATH)

    st.session_state.setdefault("current_page", "Home")
    if st.session_state["current_page"] not in PAGES:
        st.session_state["current_page"] = "Home"
    st.session_state.setdefault("show_database_viewer", False)
    st.session_state.setdefault("show_profile_manager", False)
    st.session_state["nav_radio"] = st.session_state["current_page"]

    valid_ids = [int(p["id"]) for p in profiles]
    active_pid = st.session_state.get("active_patient_id")
    if valid_ids:
        if active_pid not in valid_ids:
            active_pid = valid_ids[0]
            st.session_state["active_patient_id"] = active_pid
        st.session_state["profile_selector"] = active_pid
    else:
        st.session_state.pop("active_patient_id", None)
        st.session_state.pop("profile_selector", None)
        active_pid = None

    with st.sidebar:
        st.markdown(
            f"""
            <div class="mt-sidebar-brand">
                <div class="mt-sidebar-brand-title">MediTrack</div>
                <div class="mt-sidebar-brand-sub">{account['display_name']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if profiles:
            profile_map = {
                int(p["id"]): f"{p['full_name']} ({p.get('relationship') or 'Self'})"
                for p in profiles
            }
            st.selectbox(
                "Family Profile",
                options=valid_ids,
                format_func=lambda pid: profile_map.get(int(pid), str(pid)),
                key="profile_selector",
                on_change=_on_profile_select,
            )

        sb_c1, sb_c2 = st.columns(2)
        with sb_c1:
            st.button(
                "Profiles",
                key="nav_manage_profiles_btn",
                width="stretch",
                on_click=open_profile_manager,
            )
        with sb_c2:
            st.button(
                "Sign Out",
                key="auth_logout_btn",
                width="stretch",
                on_click=logout_account,
            )

        st.divider()
        st.radio(
            "Navigation",
            options=PAGES,
            format_func=lambda page: PAGE_LABELS.get(page, page),
            label_visibility="collapsed",
            key="nav_radio",
            on_change=_sync_sidebar_navigation,
        )

        st.divider()
        sb_ai_status = get_cached_ollama_status(config)
        if sb_ai_status.get("running") and sb_ai_status.get("has_primary_model"):
            st.caption(f"🟢 Local AI Ready (`{config.default_model}`)")
            if st.button("Refresh AI Status", key="sidebar_refresh_ollama_btn", width="stretch"):
                get_cached_ollama_status(config, force_refresh=True)
                st.rerun()
        else:
            st.caption(f"🟡 Ollama Offline (`{config.default_model}`)")
            if st.button(
                "Connect Ollama",
                key="sidebar_connect_ollama_btn",
                type="primary",
                width="stretch",
            ):
                with st.spinner("Connecting local Ollama..."):
                    ok, msg = start_local_ollama_service(config)
                st.session_state.pop("ollama_status_cache", None)
                if ok:
                    st.session_state["sidebar_ai_msg"] = ("success", msg)
                else:
                    st.session_state["sidebar_ai_msg"] = ("warning", msg)
                st.rerun()
        if st.session_state.get("sidebar_ai_msg"):
            kind, msg = st.session_state.pop("sidebar_ai_msg")
            if kind == "success":
                st.success(msg)
            else:
                st.warning(msg)

    if active_pid is None or st.session_state.get("show_profile_manager", False):
        render_profiles_page(account, profiles, db_path=DEFAULT_DB_PATH)
        return

    snapshot = load_dashboard_snapshot(db_path=DEFAULT_DB_PATH, patient_id=active_pid)
    active_rel = snapshot.patient.get("relationship") or "Self"

    # Top bar with Read-Only Database Viewer access
    top_left, top_right = st.columns([4.5, 1.2])
    with top_left:
        st.caption(
            f"Profile: {snapshot.patient['full_name']} ({active_rel}) · Model: {config.default_model}"
        )
    with top_right:
        if st.session_state.get("show_database_viewer", False):
            st.button(
                "Back to App",
                key="top_back_to_app_btn",
                width="stretch",
                on_click=close_database_viewer,
            )
        else:
            st.button(
                "View Database",
                key="top_view_database_btn",
                width="stretch",
                on_click=open_database_viewer,
            )

    if st.session_state.get("show_database_viewer", False):
        render_database_viewer_page(
            account_id=account_id,
            patient_id=active_pid,
            db_path=DEFAULT_DB_PATH,
        )
        return

    current_page = st.session_state.get("current_page", "Home")
    if current_page == "Home":
        render_home_page(
            snapshot,
            config,
            account_id=account_id,
            db_path=DEFAULT_DB_PATH,
        )
    elif current_page == "Prescription Intelligence":
        render_prescription_intelligence_page(snapshot, config, db_path=DEFAULT_DB_PATH)
    elif current_page == "Appointment Guardian":
        render_appointment_guardian_page(snapshot, config, db_path=DEFAULT_DB_PATH)
    elif current_page == "Personal Health Memory":
        render_personal_health_memory_page(snapshot, config, db_path=DEFAULT_DB_PATH)


if __name__ == "__main__":
    main()

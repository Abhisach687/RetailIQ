"""A small HTTP client keeps Streamlit independent of model and storage code."""

import os
import requests
import streamlit as st

URL = os.getenv(
    "API_BASE_URL", os.getenv("RETAILIQ_API", "http://127.0.0.1:8000")
).rstrip("/")


def call(path, method="GET", **kwargs):
    """Turn API errors into readable feedback while keeping the page usable."""
    if path == "/chats" or path.startswith("/chats/"):
        headers = dict(kwargs.get("headers") or {})
        workspace = st.session_state.get("workspace")
        if workspace:
            headers["Authorization"] = f"Bearer {workspace}"
        kwargs["headers"] = headers
    try:
        response = requests.request(
            method, URL + path, timeout=(8, 1200), **kwargs
        )
    except requests.RequestException:
        st.error(
            "RetailIQ could not reach the API. Check that the backend is running, then retry."
        )
        st.stop()

    if not response.ok:
        try:
            body = response.json()
        except ValueError:
            body = {}
        detail = body.get("detail") if isinstance(body, dict) else None
        message = detail or f"The API returned HTTP {response.status_code} ({response.reason})."
        st.error(str(message))
        st.stop()

    try:
        return response.json()
    except ValueError:
        st.error(f"The API returned an invalid response (HTTP {response.status_code}).")
        st.stop()


@st.cache_data(ttl=300, show_spinner=False)
def read(path, **params):
    """Cache read-only dashboard data for a short period."""
    return call(path, params=params)

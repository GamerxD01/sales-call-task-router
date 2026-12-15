"""Settings lookup: Streamlit secrets first (Streamlit Community Cloud), then
environment variables / .env. Keys never need to live in the repo."""
from __future__ import annotations

import os
import sys


def get_setting(name: str, default: str | None = None) -> str | None:
    # Only touch st.secrets when running inside Streamlit; the CLI and tests skip it.
    if "streamlit" in sys.modules:
        try:
            import streamlit as st

            if name in st.secrets:
                value = str(st.secrets[name]).strip()
                if value:
                    return value
        except Exception:  # no secrets.toml, or not in a Streamlit run
            pass
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default

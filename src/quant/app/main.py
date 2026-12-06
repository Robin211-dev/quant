"""Lokale Streamlit-App (nur 127.0.0.1): Übersicht, Konto, Zeitreise, Auswertung, Regeln."""

from __future__ import annotations

import streamlit as st

from quant.app import pages
from quant.app.helpers import DISCLAIMER

PAGES = {
    "Übersicht": pages.page_overview,
    "Paper-Konto": pages.page_account,
    "Zeitreise": pages.page_timetravel,
    "Auswertung": pages.page_analysis,
    "Regeln": pages.page_rules,
    "Studien": pages.page_studies,
}


def main() -> None:
    st.set_page_config(page_title="Quant – lokale Übersicht", layout="wide")
    choice = st.sidebar.radio("Seite", list(PAGES))
    st.caption(f"⚠ {DISCLAIMER}")
    PAGES[choice]()


main()

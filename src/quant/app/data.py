"""Gecachte Lader der App. Kein Netzwerk beim Start (Live-Kurse nur auf Knopfdruck)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from quant.config import load_costs, load_settings, load_universe
from quant.paper.prices import PriceService

NO_DATA_MSG = (
    "Es sind noch keine aufbereiteten Kursdaten vorhanden (data/processed). "
    "Bitte außerhalb der App `make data` ausführen und die Seite neu laden."
)


@st.cache_resource(show_spinner="Kurse laden ...")
def get_service() -> PriceService:
    """PriceService mit geladenen Preisen und Hilfsreihen (wirft bei fehlenden Daten)."""
    svc = PriceService()
    _ = svc.prices  # früh laden, damit Fehler sofort sichtbar werden
    _ = svc.aux
    return svc


@st.cache_data(show_spinner="Übersicht berechnen (einmalig, dauert etwas) ...")
def get_overview(_svc: PriceService, last_date: str) -> pd.DataFrame:
    """Kennzahlen je Titel; last_date dient nur als Cache-Schlüssel."""
    from quant.overview.ranking import build_overview

    n_jobs = int(load_settings().get("n_jobs", 1))
    return build_overview(_svc.prices, load_universe(), load_costs(), n_jobs=n_jobs)


@st.cache_data
def get_universe() -> list[dict]:
    return load_universe()


@st.cache_data
def get_settings() -> dict:
    return load_settings()


@st.cache_data
def get_costs() -> dict:
    return load_costs()

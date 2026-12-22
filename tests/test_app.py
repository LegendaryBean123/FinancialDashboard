"""Smoke tests: run the whole Streamlit app against the data snapshot in data/."""
import shutil
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import config
import data

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Always read the committed CSVs; fail loudly if anything tries the network."""
    def no_network(*args, **kwargs):
        raise RuntimeError("network disabled in tests")

    monkeypatch.setattr(data, "_cache_is_fresh", lambda path: path.exists())
    monkeypatch.setattr(data, "_download_close", no_network)
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def run_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def _risk_free_caption(at: AppTest) -> str:
    return next(c.value for c in at.caption if "Risk-free rate" in c.value)


def test_app_renders_all_tabs():
    at = run_app()
    assert [t.label for t in at.tabs] == ["Overview", "Risk", "Benchmark", "Correlations", "Answers"]
    assert at.title[0].value == "Financial Market & Risk Dashboard"
    assert len(at.metric) >= 4
    assert not at.warning
    assert _risk_free_caption(at).endswith("Risk-free rate: 13-week T-bill.")


def test_app_answers_all_four_questions():
    at = run_app()
    questions = [s.value for s in at.subheader if s.value[:2] in {"1.", "2.", "3.", "4."}]
    assert len(questions) == 4


def test_app_warns_when_tbill_rate_unavailable(monkeypatch, tmp_path):
    # Saved prices but no saved T-bill data, and the download fails
    shutil.copy(config.DATA_DIR / "prices.csv", tmp_path / "prices.csv")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    at = run_app()
    assert any("Couldn't load the 13-week T-bill rate" in w.value for w in at.warning)
    assert "T-bill data unavailable" in _risk_free_caption(at)


def test_app_uses_saved_data_when_downloads_fail(monkeypatch):
    # Saved data is out of date and Yahoo is unreachable (common on shared cloud hosts)
    monkeypatch.setattr(data, "_cache_is_fresh", lambda path: False)
    at = run_app()
    assert any("Showing saved prices up to" in w.value for w in at.warning)
    assert not any("T-bill" in w.value for w in at.warning)  # saved T-bill data used, not the constant
    assert _risk_free_caption(at).endswith("Risk-free rate: 13-week T-bill.")


def test_app_constant_risk_free_rate():
    at = run_app()
    at.sidebar.radio[0].set_value("Constant").run()
    at.sidebar.number_input[0].set_value(3.0).run()
    assert not at.exception
    assert _risk_free_caption(at).endswith("Risk-free rate: constant 3.00%.")


def test_app_drawdown_stress_definition():
    at = run_app()
    stress_radio = next(r for r in at.radio if r.label == "Stress definition")
    stress_radio.set_value(stress_radio.options[1]).run()
    assert not at.exception


def test_app_needs_at_least_one_asset():
    at = run_app()
    at.sidebar.multiselect[0].set_value([]).run()
    assert any("Pick at least one asset" in w.value for w in at.warning)


def test_app_single_asset():
    at = run_app()
    at.sidebar.multiselect[0].set_value([config.ASSETS[0]]).run()
    assert not at.exception, [e.message for e in at.exception]

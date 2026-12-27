"""Shared fixtures and test-count bookkeeping for power-market-dashboard tests."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import pytest

from power_market.anomaly import detect_anomalous_days
from power_market.benchmark import run_benchmark
from power_market.config import MarketConfig
from power_market.data import generate_demo_market
from power_market.features import ensure_time_columns
from power_market.plots import render_report_figures


def pytest_collection_modifyitems(items: list) -> None:
    """Publish actual collected test count so README lock test can verify it."""
    os.environ["P6_COLLECTED_TEST_COUNT"] = str(len(items))


@pytest.fixture(scope="session")
def demo_cfg() -> MarketConfig:
    """Default 60-min 365-day demo configuration."""
    return MarketConfig()


@pytest.fixture(scope="session")
def demo_df(demo_cfg: MarketConfig):
    """Raw synthetic demo market dataframe (no derived time columns)."""
    return generate_demo_market(demo_cfg)


@pytest.fixture(scope="session")
def enriched_df(demo_df):
    """Demo dataframe enriched with time features and net_load."""
    return ensure_time_columns(demo_df)


@pytest.fixture(scope="session")
def benchmark() -> dict:
    """Full default benchmark run (computed once per session)."""
    return run_benchmark()


@pytest.fixture(scope="session")
def default_anomaly(demo_df):
    """Default anomaly result on default demo data."""
    return detect_anomalous_days(demo_df)


@pytest.fixture(scope="session")
def report_figs(demo_df) -> dict[str, bytes]:
    """Rendered report PNG byte strings (rendered once per session)."""
    return render_report_figures(demo_df, "演示数据（电力市场机理合成，非真实出清数据）")

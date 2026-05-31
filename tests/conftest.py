import configparser
import os
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _dwave_token_available() -> bool:
    if os.getenv("DWAVE_API_TOKEN"):
        return True
    conf_path = PROJECT_ROOT / "dwave.conf"
    if conf_path.exists():
        cp = configparser.ConfigParser()
        cp.read(conf_path)
        if cp.get("defaults", "token", fallback=""):
            return True
    return False


def _live_qpu_opt_in() -> bool:
    return os.getenv("PAPER1_RUN_LIVE_QPU_TESTS", "").strip().lower() in {"1", "true", "yes", "on"}


def pytest_collection_modifyitems(config, items):
    if _dwave_token_available() and _live_qpu_opt_in():
        return

    skip_live_qpu = pytest.mark.skip(
        reason="live_qpu tests require D-Wave credentials and explicit opt-in via PAPER1_RUN_LIVE_QPU_TESTS=1."
    )
    for item in items:
        if "live_qpu" in item.keywords:
            item.add_marker(skip_live_qpu)

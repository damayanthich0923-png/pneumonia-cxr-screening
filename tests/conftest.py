"""Shared fixtures. The model is loaded once per test session."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TESTS_DIR = Path(__file__).resolve().parent
PARITY_DIR = TESTS_DIR / "parity_images"
PARITY_REF = TESTS_DIR / "notebook_reference.json"
UNSEEN_DIR = TESTS_DIR / "unseen_images"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


@pytest.fixture(scope="session")
def flask_app():
    from app import app
    app.config["TESTING"] = True
    return app


@pytest.fixture(scope="session")
def client(flask_app):
    return flask_app.test_client()


@pytest.fixture(scope="session")
def classifier():
    from app import classifier as clf
    return clf


def save_result(name, payload):
    with open(RESULTS_DIR / name, "w") as f:
        json.dump(payload, f, indent=2)

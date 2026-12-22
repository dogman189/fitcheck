"""Shared test setup: store isolation.

backend.wardrobe._data_dir() reads FITCHECK_WARDROBE_DIR at call time and
falls back to the app's real data dir — the user's actual garments and
journal. Without isolation, any test that reaches a store endpoint writes
into that real store: test_backend.py's four /rate tests did exactly that
once the History journaling hook landed (36 junk rows in one day, all
byte-identical to the tests' own fixture PNG).

The autouse fixture points the store at a per-test tmp dir for every test.
Tests that set FITCHECK_WARDROBE_DIR themselves (test_history.py,
test_wardrobe.py, test_garment_api.py, test_combine_api.py) override it —
their own setenv runs after the fixture's and wins.
"""

import pytest


@pytest.fixture(autouse=True)
def isolate_fitcheck_store(monkeypatch, tmp_path):
    monkeypatch.setenv("FITCHECK_WARDROBE_DIR", str(tmp_path))

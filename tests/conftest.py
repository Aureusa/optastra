import logging

import pytest


@pytest.fixture(autouse=True)
def _fresh_logging():
    """Whatever handlers a test installs, the next one starts without. `fit` leaves handlers
    it did not install alone, and pytest adds its own to a logger that an earlier test set up."""
    root = logging.getLogger("optastra")
    before, propagate = root.handlers[:], root.propagate
    root.handlers[:] = []
    yield
    root.handlers[:], root.propagate = before, propagate

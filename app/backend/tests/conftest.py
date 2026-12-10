import os

import pytest

# The app reads this when it is imported, and TestClient sends Host: testserver.
os.environ["MULENET_ALLOWED_HOSTS"] = "127.0.0.1,localhost,testserver"


@pytest.fixture(autouse=True)
def case_file(monkeypatch, tmp_path):
    monkeypatch.setenv("MULENET_CASES", str(tmp_path / "cases.sqlite"))

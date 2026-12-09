import pytest


@pytest.fixture(autouse=True)
def case_file(monkeypatch, tmp_path):
    monkeypatch.setenv("MULENET_CASES", str(tmp_path / "cases.sqlite"))

"""Юніт-тести перевірки версії transformers у App/ConvertHfParakeet.py.

Ізольовані: версія передається рядком або підміняється через monkeypatch,
тому torch, моделі й інтернет не потрібні. Запуск:

    uv run pytest Tests/test_transformers_version_check.py -v
"""
from importlib.metadata import PackageNotFoundError

import pytest

import ConvertHfParakeet as conv


@pytest.mark.parametrize("installed", ["5.16.1", "5.21.9", "5.22.0.dev0", "4.57.6"])
def test_old_version_is_rejected(installed):
    with pytest.raises(conv.StageError, match="застарий"):
        conv.check_transformers_version(installed)


@pytest.mark.parametrize("installed", ["5.22.0", "5.22.2", "5.30.1", "6.0.0"])
def test_supported_version_passes(installed):
    assert conv.check_transformers_version(installed) == installed


def test_error_message_names_both_versions_and_fix():
    with pytest.raises(conv.StageError) as exc:
        conv.check_transformers_version("5.16.1")
    msg = str(exc.value)
    assert "5.16.1" in msg
    assert conv.MIN_TRANSFORMERS in msg
    assert "uv add" in msg


def test_installed_version_is_read_when_not_given(monkeypatch):
    monkeypatch.setattr("importlib.metadata.version", lambda name: "5.16.1")
    with pytest.raises(conv.StageError, match="5.16.1"):
        conv.check_transformers_version()


def test_missing_transformers_is_reported(monkeypatch):
    def not_installed(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr("importlib.metadata.version", not_installed)
    with pytest.raises(conv.StageError, match="не встановлено"):
        conv.check_transformers_version()


def test_unparsable_version_is_reported():
    with pytest.raises(conv.StageError, match="не вдалося розібрати"):
        conv.check_transformers_version("not-a-version")


def test_main_stops_before_any_work_on_old_version(monkeypatch, capsys):
    """Зі старою версією main() одразу повертає 1 і нічого не експортує."""
    monkeypatch.setattr("importlib.metadata.version", lambda name: "5.16.1")

    def must_not_run(*args, **kwargs):
        raise AssertionError("main() пішов далі перевірки версії")

    monkeypatch.setattr(conv, "run_selftest", must_not_run)
    monkeypatch.setattr(conv, "stage_download", must_not_run)

    assert conv.main(["--selftest"]) == 1
    assert conv.main(["--skip-download"]) == 1
    out = capsys.readouterr().out
    assert "❌" in out and "5.16.1" in out

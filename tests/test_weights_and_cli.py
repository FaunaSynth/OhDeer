import hashlib

import pytest

from ohdeer import __version__
from ohdeer.cli import main
from ohdeer.weights import verified


def entry_for(path):
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_download_and_verify(tmp_path):
    source = tmp_path / "server"
    source.mkdir()
    (source / "model.bin").write_bytes(b"weights" * 1000)
    entry = entry_for(source / "model.bin")
    config = {"weights_url": source.as_uri()}
    path = verified(entry, config, tmp_path / "cache")
    assert path.read_bytes() == b"weights" * 1000
    assert not list((tmp_path / "cache").glob("*.part"))


def test_wrong_file_is_refused(tmp_path):
    (tmp_path / "model.bin").write_bytes(b"something else")
    with pytest.raises(ValueError, match="SHA-256"):
        verified({"file": "model.bin", "sha256": "0" * 64}, {}, tmp_path)


def test_missing_file_without_url_explains_what_to_do(tmp_path, monkeypatch):
    monkeypatch.delenv("OHDEER_WEIGHTS_URL", raising=False)
    with pytest.raises(FileNotFoundError, match="ohdeer weights --download"):
        verified({"file": "model.bin", "sha256": "0" * 64}, {"weights_url": None}, tmp_path)


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0 and __version__ in capsys.readouterr().out


def test_predict_rejects_a_missing_folder(tmp_path):
    assert main(["predict", str(tmp_path / "nowhere")]) == 2


def test_weights_status_reports_missing_files(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OHDEER_WEIGHTS_URL", raising=False)
    assert main(["weights", "--weights-dir", str(tmp_path)]) == 1
    assert "missing" in capsys.readouterr().out

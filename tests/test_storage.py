"""Unit tests for core/utils/storage.py."""

import logging

from core.utils import storage


def test_save_received_image_writes_file(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, name="SAVE_DIR", value=tmp_path)

    storage.save_received_image(b"image-bytes", "order1")

    files = list(tmp_path.iterdir())
    assert len(files) == 1
    assert files[0].name.endswith("-order1.png")
    assert files[0].read_bytes() == b"image-bytes"


def test_save_received_image_uses_unique_file_names(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, name="SAVE_DIR", value=tmp_path)

    storage.save_received_image(b"first", "order1")
    storage.save_received_image(b"second", "order1")

    files = list(tmp_path.iterdir())
    assert len(files) == 2
    assert len({file.name for file in files}) == 2


def test_save_received_image_blocks_path_traversal(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(storage, name="SAVE_DIR", value=tmp_path)
    outside = tmp_path.parent / "escape-storage-test.png"

    with caplog.at_level(logging.INFO, logger="core.utils.storage"):
        storage.save_received_image(b"evil", "x/../../escape-storage-test")

    assert "outside save directory" in caplog.text
    assert list(tmp_path.iterdir()) == []
    assert not outside.exists()


def test_save_received_image_blocks_symlink(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(storage, name="SAVE_DIR", value=tmp_path)
    monkeypatch.setattr(storage, name="uuid4", value=lambda: "fixed-uuid")
    target = tmp_path / "target.png"
    target.write_bytes(b"original")
    link = tmp_path / "fixed-uuid-order1.png"
    link.symlink_to(target)

    with caplog.at_level(logging.INFO, logger="core.utils.storage"):
        storage.save_received_image(b"new data", "order1")

    assert "Symlink detected" in caplog.text
    assert target.read_bytes() == b"original"


def test_save_received_image_logs_write_failure(monkeypatch, tmp_path, caplog):
    missing_dir = tmp_path / "missing"
    monkeypatch.setattr(storage, name="SAVE_DIR", value=missing_dir)

    with caplog.at_level(logging.ERROR, logger="core.utils.storage"):
        storage.save_received_image(b"data", "order1")

    assert "Failed to save image" in caplog.text
    assert not missing_dir.exists()

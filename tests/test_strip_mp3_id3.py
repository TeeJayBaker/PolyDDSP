"""Metadata cleanup must preserve audio bytes, timing, and original files."""
from __future__ import annotations

from pathlib import Path
import runpy

import numpy as np
import pytest
import soundfile as sf

strip_id3 = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "strip_mp3_id3.py")
)["strip_id3"]


def _tag(body: bytes, version: int = 3, footer: bool = False) -> bytes:
    size = len(body)
    header = b"ID3" + bytes([version, 0, 0x10 if footer else 0])
    header += bytes((size >> shift) & 0x7F for shift in (21, 14, 7, 0))
    return header + body + (b"3DI" + header[3:] if footer else b"")


def test_malformed_comment_cleanup_preserves_decoded_audio(tmp_path: Path, capfd) -> None:
    path = tmp_path / "song.mp3"
    signal = 0.1 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
    sf.write(path, signal, 16000, format="MP3")
    original_audio = path.read_bytes()
    expected, sr = sf.read(path)
    expected_info = sf.info(path)
    # COMM body: Latin-1, English, description with no terminating NUL.
    comment = b"\x00engbroken"
    tag = _tag(b"COMM" + len(comment).to_bytes(4, "big") + b"\x00\x00" + comment)
    tagged = tag + original_audio
    path.write_bytes(tagged)
    before, _ = sf.read(path)
    assert "No comment text / valid description?" in capfd.readouterr().err

    assert strip_id3(path, write=True) >= len(tag)
    # The encoder may also have written its own leading ID3 tag.
    backup = path.with_name("song.mp3.bak")
    assert backup.read_bytes() == tagged
    after, actual_sr = sf.read(path)
    actual_info = sf.info(path)
    assert capfd.readouterr().err == ""
    assert actual_sr == sr
    assert actual_info.frames == expected_info.frames
    np.testing.assert_array_equal(after, before)
    np.testing.assert_array_equal(after, expected)


@pytest.mark.parametrize("version,footer", [(2, False), (3, False), (4, False), (4, True)])
def test_dry_run_backup_and_audio_bytes(tmp_path: Path, version: int, footer: bool) -> None:
    path = tmp_path / "song.mp3"
    audio = b"\xff\xfb" + bytes(range(256)) * 8
    tagged = _tag(b"metadata" * 32, version, footer) + audio
    path.write_bytes(tagged)
    assert strip_id3(path) == len(tagged) - len(audio)
    assert path.read_bytes() == tagged
    assert not path.with_name("song.mp3.bak").exists()

    strip_id3(path, write=True)
    assert path.read_bytes() == audio
    assert path.with_name("song.mp3.bak").read_bytes() == tagged
    assert strip_id3(path, write=True) == 0


def test_existing_backup_is_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "song.mp3"
    original = _tag(b"metadata") + b"\xff\xfbpayload"
    path.write_bytes(original)
    backup = path.with_name("song.mp3.bak")
    backup.write_bytes(b"previous original")
    with pytest.raises(FileExistsError):
        strip_id3(path, write=True)
    assert path.read_bytes() == original
    assert backup.read_bytes() == b"previous original"


@pytest.mark.parametrize("tagged", [
    b"ID3",
    b"ID3\x03\x00\x00\x80\x00\x00\x01payload",
    _tag(b"metadata")[:-1],
    _tag(b"metadata") + b"not MPEG audio",
    _tag(b"metadata", version=4, footer=True)[:-1],
])
def test_invalid_boundaries_leave_original_untouched(tmp_path: Path, tagged: bytes) -> None:
    path = tmp_path / "song.mp3"
    path.write_bytes(tagged)
    with pytest.raises(ValueError):
        strip_id3(path, write=True)
    assert path.read_bytes() == tagged
    assert not path.with_name("song.mp3.bak").exists()

"""segment.get_files(): which raw recordings --segment-all picks up (issue #3, Windows duplicate).

Every data root is a pytest tmp_path; the "recordings" are empty files.
"""

import pathlib

import pytest

RECORDINGS = ["038.999_EITv-1A.mp3", "038.997_EITv-1A.WMA"]


@pytest.fixture
def data_root(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOEIT_DATA_ROOT", str(tmp_path))
    return tmp_path


@pytest.fixture
def raw_version_a(data_root):
    raw_dir = data_root / "raw" / "audio_files" / "version_a"
    raw_dir.mkdir(parents=True)
    for name in RECORDINGS + ["segment_window_timestamps.json", "notes.txt"]:
        (raw_dir / name).touch()
    return raw_dir


@pytest.fixture
def reverse_listing(monkeypatch):
    """Simulate a filesystem that lists a folder in reverse name order.

    NTFS happens to list names alphabetically and ext4 in hash order, so without this the
    order a test sees depends on the machine.
    """
    real_glob = pathlib.Path.glob

    def glob_reversed(self, *args, **kwargs):
        return iter(sorted(real_glob(self, *args, **kwargs), reverse=True))

    monkeypatch.setattr(pathlib.Path, "glob", glob_reversed)


def found_names(folder):
    from src.preprocessing.segment import get_files

    return [p.name for p in get_files(folder)]


def test_get_files_returns_each_recording_once(raw_version_a):
    names = found_names("version_a")

    # No duplicates: on Windows, glob("*.mp3") and glob("*.MP3") match the same files.
    assert len(names) == len(set(names))
    # Only the audio files, not the window JSON or other files.
    assert set(names) == set(RECORDINGS)


def test_get_files_returns_recordings_in_sorted_order(raw_version_a, reverse_listing):
    names = found_names("version_a")

    assert names == sorted(names)


def test_get_files_missing_folder_returns_empty_list(data_root):
    assert found_names("version_b") == []

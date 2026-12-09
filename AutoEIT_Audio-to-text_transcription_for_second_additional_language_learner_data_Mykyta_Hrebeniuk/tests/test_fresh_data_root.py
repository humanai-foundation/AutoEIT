"""Running the pipeline against a fresh, empty AUTOEIT_DATA_ROOT (issue #3).

No audio models, audio decoding or private data: the VAD model, the VAD timestamps and
pydub's AudioSegment are stubbed, and every data root is a pytest tmp_path.
"""
import importlib
import json
import logging
import sys

import pytest


@pytest.fixture
def data_root(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOEIT_DATA_ROOT", str(tmp_path))
    return tmp_path


@pytest.fixture
def restore_root_logger():
    # Modules that configure logging at import may attach a FileHandler under tmp_path.
    root = logging.getLogger()
    before = list(root.handlers)
    yield
    for handler in root.handlers[:]:
        if handler not in before:
            root.removeHandler(handler)
            handler.close()


class FakeAudio:
    """Stands in for pydub.AudioSegment: slicing returns itself, export writes an empty file."""

    @classmethod
    def from_file(cls, path):
        return cls()

    def __getitem__(self, key):
        return self

    def export(self, path, format):
        open(path, "wb").close()


@pytest.fixture
def stub_vad(monkeypatch):
    monkeypatch.setattr("src.preprocessing.segment.load_silero_vad", lambda: object())
    monkeypatch.setattr(
        "src.preprocessing.vad.compute_merged_timestamps",
        lambda audio_path, model: [[0.0, 1.0], [3.0, 4.0]],
    )
    monkeypatch.setattr("src.preprocessing.vad.AudioSegment", FakeAudio)


def make_raw(data_root, folder, *names):
    raw_dir = data_root / "raw" / "audio_files" / folder
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        (raw_dir / name).touch()
    return raw_dir


# 1. logs/ is created before a FileHandler opens a log file in it

def test_log_path_creates_logs_dir(data_root):
    from src.utils.paths import log_path

    path = log_path("pipeline.log")

    assert path == data_root / "logs" / "pipeline.log"
    assert (data_root / "logs").is_dir()
    assert log_path("pipeline.log") == path  # an existing logs/ is fine


@pytest.mark.parametrize(
    "module",
    [
        "src.main",
        "src.transcription.transcribe_v2",
        "src.transcription.transcribe_resegmented_whisper",
    ],
)
def test_entry_point_imports_on_fresh_data_root(data_root, restore_root_logger, monkeypatch, module):
    monkeypatch.delitem(sys.modules, module, raising=False)

    importlib.import_module(module)

    assert (data_root / "logs").is_dir()


# 2. segmentation creates segmented/v1/<version>/ before exporting clips

def test_segment_all_writes_clips_on_fresh_data_root(data_root, stub_vad):
    from src.preprocessing.segment import segment_all

    make_raw(data_root, "version_a", "038.999_EITv-1A.mp3")

    segment_all()

    clips = sorted(p.name for p in (data_root / "segmented" / "v1" / "version_a").iterdir())
    assert clips == ["038.999_EITv-1A_item0.mp3", "038.999_EITv-1A_item1.mp3"]


def test_segment_file_writes_clips_on_fresh_data_root(data_root, stub_vad):
    from src.preprocessing.segment import segment_file

    make_raw(data_root, "version_b", "038.998_EITv-1B.WMA")

    segment_file(filename="038.998_EITv-1B.WMA", folder="version_b")

    clips = sorted(p.name for p in (data_root / "segmented" / "v1" / "version_b").iterdir())
    assert clips == ["038.998_EITv-1B_item0.mp3", "038.998_EITv-1B_item1.mp3"]


# 3. get_files() returns each recording once

def test_get_files_returns_each_recording_once(data_root):
    from src.preprocessing.segment import get_files

    make_raw(
        data_root, "version_a",
        "038.999_EITv-1A.mp3", "038.997_EITv-1A.WMA", "segment_window_timestamps.json", "notes.txt",
    )

    assert [p.name for p in get_files("version_a")] == ["038.997_EITv-1A.WMA", "038.999_EITv-1A.mp3"]


def test_get_files_missing_folder_returns_empty_list(data_root):
    from src.preprocessing.segment import get_files

    assert get_files("version_b") == []


# 4. resegment_window skips a version that has no window file

def test_resegment_skips_version_without_window_file(data_root, monkeypatch, caplog):
    from src.preprocessing import resegment_window

    raw_dir = make_raw(data_root, "version_b", "038.998_EITv-1B.WMA")
    window = {"beginning": 12.0, "end": 35.0, "raw_audio_file": "038.998_EITv-1B.WMA"}
    (raw_dir / "segment_window_timestamps.json").write_text(
        json.dumps({"038.998_EITv-1B": window}), encoding="utf-8"
    )

    calls = []

    def fake_resegment_recording(recording, window, raw_path, out_dir, model, merge_gap):
        calls.append((recording, out_dir))
        return 3

    monkeypatch.setattr(resegment_window, "load_silero_vad", lambda: object())
    monkeypatch.setattr(resegment_window, "resegment_recording", fake_resegment_recording)
    monkeypatch.setattr(sys, "argv", ["resegment_window"])

    with caplog.at_level(logging.WARNING):
        resegment_window.main()

    # version_a has no window file: it is skipped with a warning, and version_b still runs.
    assert calls == [("038.998_EITv-1B", data_root / "segmented" / "v2" / "version_b")]
    assert any("version_a" in r.getMessage() and "not found" in r.getMessage() for r in caplog.records)

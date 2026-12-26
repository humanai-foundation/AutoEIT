"""Running the pipeline against a fresh, empty AUTOEIT_DATA_ROOT (issue #3).

No audio models, audio decoding or private data: the VAD model, the VAD timestamps and
pydub's AudioSegment are stubbed, and every data root is a pytest tmp_path.
"""

import ast
import importlib
import logging
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def data_root(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOEIT_DATA_ROOT", str(tmp_path))
    return tmp_path


@pytest.fixture
def file_handlers(monkeypatch):
    """Record every logging.FileHandler built during the test, and close them all afterwards.

    Under pytest the root logger already has pytest's capture handlers, so a module's
    logging.basicConfig(...) at import does nothing: the FileHandler is still built (opening
    logs/<name>.log, which is what crashed), but it is never attached to a logger. Without
    this fixture its open file would be left for the garbage collector (ResourceWarning).
    """
    created = []

    class RecordingFileHandler(logging.FileHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    monkeypatch.setattr(logging, "FileHandler", RecordingFileHandler)
    yield created
    root = logging.getLogger()
    for handler in created:
        root.removeHandler(handler)  # no-op unless basicConfig did attach it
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
    # A second call, with logs/ already there, is fine.
    assert log_path("pipeline.log") == path


# Entry points whose imports work on a CPU-only install. Each builds its FileHandler at import.
@pytest.mark.parametrize(
    "module",
    [
        "src.main",
        "src.transcription.transcribe_v2",
        "src.transcription.transcribe_resegmented_whisper",
    ],
)
def test_entry_point_imports_on_fresh_data_root(
    data_root, file_handlers, monkeypatch, module
):
    monkeypatch.delitem(sys.modules, module, raising=False)

    importlib.import_module(module)

    assert [Path(h.baseFilename).parent for h in file_handlers] == [data_root / "logs"]


# Every module that opens a log file, including the ones whose model dependencies (NeMo,
# transformers, cloud SDKs) are too heavy to import in a test, and the two that build their
# handler inside main() rather than at import.
#
# Discovery parses the source rather than grepping for "FileHandler(": a grep misses
# `logging.FileHandler (x)` and an aliased `from logging import FileHandler as FH`, and
# a module could then drop out of the parametrised list below without any test failing.
EXPECTED_LOGGING_MODULES = 17


def _file_handler_aliases(tree):
    """Local names that refer to a *FileHandler class, including aliased imports."""
    aliases = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("logging"):
            for a in node.names:
                if a.name.endswith("FileHandler"):
                    aliases.add(a.asname or a.name)
    return aliases


def file_handler_paths(module_path):
    """The source of the log-file path argument of every *FileHandler(...) call in a module.

    Returns one string per call. A call we cannot read the path argument of yields None, so
    the test reports it rather than raising IndexError.
    """
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    aliases = _file_handler_aliases(tree)
    paths = []
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        func = ast.unparse(call.func)
        # `logging.FileHandler`, a bare or aliased import, and RotatingFileHandler & co.
        if not (func.split(".")[-1].endswith("FileHandler") or func in aliases):
            continue
        if call.args:
            paths.append(ast.unparse(call.args[0]))
        else:
            kw = next((k.value for k in call.keywords if k.arg == "filename"), None)
            paths.append(ast.unparse(kw) if kw is not None else None)
    return paths


LOGGING_MODULES = sorted(p for p in SRC.rglob("*.py") if file_handler_paths(p))


def test_logging_modules_are_discovered():
    # Pin the count: without this, coverage could silently fall from 17 modules to a handful
    # and every remaining parametrisation would still pass.
    found = [p.relative_to(SRC).as_posix() for p in LOGGING_MODULES]
    assert len(found) >= EXPECTED_LOGGING_MODULES, found


@pytest.mark.parametrize(
    "module_path", LOGGING_MODULES, ids=lambda p: p.relative_to(SRC).as_posix()
)
def test_file_handler_path_comes_from_log_path(module_path):
    paths = file_handler_paths(module_path)

    assert paths
    for path in paths:
        assert path is not None, "FileHandler called without a readable path argument"
        assert path.startswith("log_path("), path


# 2. segmentation creates segmented/v1/<version>/ before exporting clips


def test_segment_all_writes_clips_on_fresh_data_root(data_root, stub_vad):
    from src.preprocessing.segment import segment_all

    make_raw(data_root, "version_a", "038.999_EITv-1A.mp3")

    segment_all()

    clips = sorted(
        p.name for p in (data_root / "segmented" / "v1" / "version_a").iterdir()
    )
    assert clips == ["038.999_EITv-1A_item0.mp3", "038.999_EITv-1A_item1.mp3"]


def test_segment_file_writes_clips_on_fresh_data_root(data_root, stub_vad):
    from src.preprocessing.segment import segment_file

    make_raw(data_root, "version_b", "038.998_EITv-1B.WMA")

    segment_file(filename="038.998_EITv-1B.WMA", folder="version_b")

    clips = sorted(
        p.name for p in (data_root / "segmented" / "v1" / "version_b").iterdir()
    )
    assert clips == ["038.998_EITv-1B_item0.mp3", "038.998_EITv-1B_item1.mp3"]

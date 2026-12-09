from .vad import run_vad
from silero_vad import load_silero_vad
from src.utils.paths import data_path
import logging

AUDIO_SUFFIXES = (".mp3", ".wma")

def get_files(folder: str):
    dir = data_path("raw", "audio_files", folder)

    # Match the suffix case-insensitively in one pass: globbing *.mp3 and *.MP3 separately
    # returns every file twice on Windows, where pathlib glob matching ignores case.
    files = sorted(f for f in dir.glob("*") if f.suffix.lower() in AUDIO_SUFFIXES)

    return files

def ensure_output_dir(folder: str):
    # run_vad exports into segmented/v1/<folder>/ but does not create it.
    data_path("segmented", "v1", folder).mkdir(parents=True, exist_ok=True)

def segment_all():
        
    logging.info(f"Loading VAD model")
    model = load_silero_vad()
    for folder in ["version_a", "version_b"]:
        files = get_files(folder)
        logging.info(f"Found {len(files)} files in {folder}")
        ensure_output_dir(folder)
        for file in files:
            logging.info(f"Processing {file.name}")
            try:
                run_vad(filename=file.name, folder=folder, model=model)
                logging.info(f"Done: {file.name}")
            except Exception as e:
                logging.error(f"Failed on {file.name}: {e}")
    

def segment_file(filename: str, folder: str):
    logging.info(f"Loading VAD model")
    model = load_silero_vad()
    ensure_output_dir(folder)
    run_vad(filename=filename, folder=folder, model=model)

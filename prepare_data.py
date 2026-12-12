"""Run once: convert raw audio to 16 kHz mono PCM, then transcribe with Whisper.

Outputs data/wav16k/{train,test}/<filename>.wav and data/transcripts.csv (split,filename,text).
Both steps skip work already on disk, so reruns take seconds.
"""
import csv
import os
import subprocess
import sys
from pathlib import Path

import soundfile as sf

RAW = Path("dataset")
OUT = Path("data")
WAV = OUT / "wav16k"
TRANSCRIPTS = OUT / "transcripts.csv"
# the machine's old tensorflow 2.8 breaks on protobuf 7 when transformers imports it; we only need torch
os.environ.setdefault("USE_TF", "0")
SPLITS = {"train": RAW / "csvs/train.csv", "test": RAW / "csvs/test.csv"}


def items():
    for split, path in SPLITS.items():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                yield split, row["filename"]


def convert():
    for split, name in items():
        src, dst = RAW / "audios" / split / f"{name}.wav", WAV / split / f"{name}.wav"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            # ffmpeg sniffs the container, so the MP4/AAC files named .wav convert too
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vn",
                            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)], check=True)
        info = sf.info(dst)
        assert info.samplerate == 16000 and info.channels == 1, (dst, info)
    print(f"converted: {sum(1 for _ in WAV.rglob('*.wav'))} files in {WAV}", flush=True)


def transcribe():
    done = set()
    if TRANSCRIPTS.exists():
        with open(TRANSCRIPTS, newline="", encoding="utf-8") as f:
            done = {(r["split"], r["filename"]) for r in csv.DictReader(f)}
    todo = [it for it in items() if it not in done]
    print(f"transcribe: {len(done)} cached, {len(todo)} to do", flush=True)
    if not todo:
        return
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-base.en",
                   chunk_length_s=30, device=-1)
    new_file = not TRANSCRIPTS.exists()
    with open(TRANSCRIPTS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["split", "filename", "text"])
        for i, (split, name) in enumerate(todo, 1):
            audio, sr = sf.read(WAV / split / f"{name}.wav", dtype="float32")
            # greedy decoding (num_beams=1) so the transcripts are deterministic
            text = asr({"raw": audio, "sampling_rate": sr},
                       generate_kwargs={"num_beams": 1, "do_sample": False})["text"].strip()
            w.writerow([split, name, text])
            f.flush()  # keep progress if interrupted
            print(f"[{i}/{len(todo)}] {split}/{name}: {text[:80]}", flush=True)


if __name__ == "__main__":
    convert()
    if "--convert_only" not in sys.argv:
        transcribe()

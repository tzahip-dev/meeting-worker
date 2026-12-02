#!/usr/bin/env python3
"""RunPod Serverless handler — Meeting Capture worker, Drive-native (no VPS).

Job input:
    {"drive_file_id": "<Drive file ID of the recording>",     # required
     "original_filename": "...", "original_mtime": "...",     # optional, default from Drive
     "no_fire": false, "no_archive": false}                   # optional, for test runs

Flow:
    download original from Drive → ffmpeg 16 kHz mono WAV → ASR + diarization + speaker
    embeddings (unchanged models/logic from vast_worker.py) → results/<run_id>/ on Drive
    → ledger → move original to archive/audio/<year>/ → wake the Claude worker task.

The handler always RETURNS (never raises) so RunPod marks the job COMPLETED and does not
auto-retry; the outcome is in the returned dict, in done.json (status ok|failed) on Drive,
and in the message that wakes Claude.

Env: HF_TOKEN, MODELS_DIR, WORK_DIR, GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET,
     GOOGLE_REFRESH_TOKEN, FIRE_URL, FIRE_TOKEN  (+ optional MC_*_ID folder overrides)
"""

import hashlib
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/")

import runpod  # noqa: E402

import drive_io  # noqa: E402
import fire_claude  # noqa: E402
from vast_worker import (  # noqa: E402
    WORK_DIR, MODELS_DIR, DIARIZATION_DEFAULT, log,
    get_audio_duration, generate_source_info,
    run_asr, run_diarization, run_embedding,
    assign_speakers_to_words, build_turns_from_words, mark_overlap_flags,
    compute_overlap_seconds, analyze_quality,
    write_outputs, write_failure_output,
)

def _patch_faster_whisper_decode():
    """faster-whisper's decode_audio() calls av.open(metadata_errors=...), which the
    PyAV in this image rejects. Our input is already a 16 kHz mono WAV, so read it
    with soundfile and bypass PyAV entirely."""
    import numpy as np
    import soundfile as sf
    import faster_whisper.audio as fw_audio
    import faster_whisper.transcribe as fw_transcribe

    def decode_audio(input_file, sampling_rate=16000, split_stereo=False):
        data, sr = sf.read(str(input_file), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != sampling_rate:
            raise RuntimeError(f"expected {sampling_rate} Hz WAV, got {sr}")
        return np.ascontiguousarray(data)

    fw_audio.decode_audio = decode_audio
    fw_transcribe.decode_audio = decode_audio


try:
    _patch_faster_whisper_decode()
except ImportError as _e:  # e.g. local tests without GPU stack
    print(f"[warn] decode_audio patch skipped: {_e}", flush=True)

MIN_DURATION_S = 60  # same threshold the old orchestrator used (ffprobe duration > 60s)
REQUIRED_ENV = ["GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "GOOGLE_REFRESH_TOKEN"]

MODELS_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)


# ── helpers ────────────────────────────────────────────────────────────────

def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_to_wav(src: Path, dst: Path) -> None:
    """Any input → 16 kHz mono 16-bit PCM WAV (what the old orchestrator produced)."""
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn",
           "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not dst.exists():
        raise RuntimeError(f"ffmpeg failed: {r.stderr[-300:]}")


def peak_vram_probe():
    def probe() -> int:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5)
            return int(out.stdout.strip().split("\n")[0])
        except Exception:
            return 0
    return probe


def notify_claude(text: str, enabled: bool = True) -> None:
    if enabled:
        fire_claude.fire(text)
    else:
        log(f"(no_fire) would have woken Claude with: {text}")


def run_pipeline(wav: Path, sha: str, source: dict, duration_s: float,
                 run_id: str, run_dir: Path, drive) -> bool:
    """ASR → diarization → embeddings → files in run_dir.

    Returns True on success. On failure writes a done.json with status=failed (the format
    Claude's runner expects) and returns False. Never raises for pipeline errors.
    """
    t_start = time.time()
    probe = peak_vram_probe()
    peak_vram_mb = 0
    stage = "init"
    try:
        stage = "glossary"
        glossary = drive_io.fetch_glossary(drive)
        peak_vram_mb = max(peak_vram_mb, probe())

        stage = "asr"
        segments, words = run_asr(wav, glossary)
        peak_vram_mb = max(peak_vram_mb, probe())
        if not segments:
            raise RuntimeError("ASR produced no segments")

        stage = "diarization"
        diarization, diar_model = run_diarization(wav)
        peak_vram_mb = max(peak_vram_mb, probe())
        if not diarization:
            diarization = [{"speaker": "SPEAKER_00", "start": 0, "end": duration_s}]
            diar_model = DIARIZATION_DEFAULT

        stage = "embedding"
        embeddings = run_embedding(wav, diarization)
        peak_vram_mb = max(peak_vram_mb, probe())

        stage = "merge"
        if words:
            assign_speakers_to_words(words, diarization)
            turns = build_turns_from_words(words)
            mark_overlap_flags(turns, diarization, words)
        else:
            turns = [{"i": 1, "t": 0, "d": duration_s, "s": "SPEAKER_00",
                      "c": 1.0, "a": 0.5, "o": False, "x": segments[0]["text"]}]
        overlap_s = compute_overlap_seconds(diarization)
        quality = analyze_quality(turns)

        stage = "write"
        write_outputs(
            run_dir=run_dir, run_id=run_id, source=source,
            segments=segments, diarization=diarization, diar_model=diar_model,
            turns=turns, embeddings=embeddings, quality=quality,
            duration_s=duration_s, overlap_s=overlap_s,
            peak_vram_mb=peak_vram_mb, total_sec=time.time() - t_start,
            diarizen_experiment=False,
        )
        return True
    except Exception as e:
        tb = traceback.format_exc()
        log(f"❌ Pipeline failed at {stage}: {e}")
        write_failure_output(run_dir, run_id, source, stage, str(e), tb)
        return False


# ── the job ────────────────────────────────────────────────────────────────

def process_job(inp: dict) -> dict:
    file_id = str(inp.get("drive_file_id", "")).strip()
    if not file_id:
        return {"status": "failed", "error": "drive_file_id required"}
    missing = [k for k in REQUIRED_ENV if not os.environ.get(k)]
    if missing:
        return {"status": "failed", "error": f"missing env: {', '.join(missing)}"}

    fire_enabled = not inp.get("no_fire")
    archive_enabled = not inp.get("no_archive")

    drive = drive_io.get_service()
    meta = drive_io.get_file_meta(drive, file_id)
    if meta.get("trashed"):
        raise RuntimeError("Drive file is in the trash")
    original_filename = inp.get("original_filename") or meta["name"]
    original_mtime = inp.get("original_mtime") or meta.get("modifiedTime", "")

    job_dir = WORK_DIR / f"job_{file_id[:12]}"
    shutil.rmtree(job_dir, ignore_errors=True)
    job_dir.mkdir(parents=True)
    try:
        raw = job_dir / ("original" + (Path(original_filename).suffix.lower() or ".bin"))
        log(f"⬇ Downloading {original_filename} from Drive")
        drive_io.download_file(drive, file_id, raw)

        wav = job_dir / "audio_16k.wav"
        normalize_to_wav(raw, wav)
        raw.unlink(missing_ok=True)

        duration_s = get_audio_duration(wav)
        if duration_s < MIN_DURATION_S:
            notify_claude(f"דולג - ההקלטה קצרה מדי ({duration_s:.0f} שניות): {original_filename}", fire_enabled)
            return {"status": "skipped", "reason": "too_short", "duration_s": round(duration_s, 1)}

        sha = sha256_of(wav)
        prior = [e for e in drive_io.ledger_entries(drive) if e.get("sha256") == sha]
        if any(e.get("status") == "ok" for e in prior):
            notify_claude(f"דולג - ההקלטה כבר עובדה בעבר: {original_filename}", fire_enabled)
            return {"status": "duplicate", "sha256": sha}

        source = generate_source_info(wav, sha, {
            "original_filename": original_filename,
            "original_mtime": original_mtime,
        })
        source["drive_file_id"] = file_id

        run_id = f"{datetime.now().strftime('%y%m%d_%H%M%S')}_{sha[:8]}"
        run_dir = WORK_DIR / run_id
        log(f"🎬 {run_id}  ({original_filename}, {duration_s:.0f}s)")

        ok = run_pipeline(wav, sha, source, duration_s, run_id, run_dir, drive)
        try:
            folder_id = drive_io.upload_run(drive, run_dir, run_id)
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)
        drive_io.ledger_append(drive, run_id, sha, "ok" if ok else "failed", attempts=len(prior) + 1)

        if ok and archive_enabled:
            try:
                drive_io.archive_original(drive, file_id)
            except Exception as e:  # results are safe on Drive; a stuck original is cosmetic
                log(f"⚠ could not archive original: {e}")

        if ok:
            notify_claude(f"עבודה חדשה - run_id: {run_id}, folder_id: {folder_id}", fire_enabled)
        else:
            notify_claude(f"כשל בעיבוד - run_id: {run_id}, folder_id: {folder_id}. "
                          f"פרטי השגיאה ב-done.json בתיקייה. הקובץ נשאר ב-inbox.", fire_enabled)
        return {"status": "ok" if ok else "failed", "run_id": run_id, "folder_id": folder_id}
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


def handler(job):
    inp = (job or {}).get("input") or {}
    try:
        return process_job(inp)
    except Exception as e:
        log(f"❌ Job failed before results were published: {e}")
        log(traceback.format_exc()[-800:])
        notify_claude(f"כשל - לא נוצרה תיקיית תוצאות. קובץ Drive: {inp.get('drive_file_id', '?')}. שגיאה: {str(e)[:200]}",
                      not inp.get("no_fire"))
        return {"status": "failed", "error": str(e)[:300]}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})

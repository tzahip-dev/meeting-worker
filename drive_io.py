#!/usr/bin/env python3
"""Google Drive I/O for the Meeting Capture RunPod worker.

Replaces the VPS receiver (worker_receiver_v3.py): the worker now reads the
original recording straight from Drive and writes results straight to Drive.

Auth: OAuth refresh token of the account that owns the MeetingCapture folder
(same account Hermes used), so every created file stays owned by that account.
Env: GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, GOOGLE_REFRESH_TOKEN
"""

import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# Folder IDs under MeetingCapture/ (verified 2026-12-01). Override via env if they ever move.
RESULTS_ID = os.environ.get("MC_RESULTS_ID", "1pL-RmrQTV9y1vYjUPYr0Kwd-fWbkHyPj")
ARCHIVE_ID = os.environ.get("MC_ARCHIVE_ID", "19spX9Y_ZIuyV92xDqdUw3st2x51vEFHe")
DOCS_ID = os.environ.get("MC_DOCS_ID", "1bP4juvzr36aMDrhL86vB7Uray7ATkwgH")

FOLDER_MIME = "application/vnd.google-apps.folder"
MIME_MAP = {
    ".yaml": "text/yaml",
    ".yml": "text/yaml",
    ".json": "application/json",
    ".jsonl": "application/jsonl",
    ".md": "text/markdown",
    ".txt": "text/plain",
}
# Upload order matters: Claude treats done.json as "run complete", so it goes LAST.
UPLOAD_ORDER = ["meta.yaml", "turns.jsonl", "quality.json", "embeddings.json"]
DEBUG_FILES = ["transcript.json", "transcript.md", "diarization.json",
               "diarization_details.json", "segments.json", "speakers.md"]
RETRIES = 3


def _q(value: str) -> str:
    """Escape a string for a Drive query literal."""
    return value.replace("\\", "\\\\").replace("'", "\\'")


def get_service():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    creds = Credentials(
        token=None,
        refresh_token=os.environ["GOOGLE_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["GOOGLE_CLIENT_ID"],
        client_secret=os.environ["GOOGLE_CLIENT_SECRET"],
        scopes=["https://www.googleapis.com/auth/drive"],
    )
    creds.refresh(Request())
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def get_file_meta(drive, file_id: str) -> dict:
    return drive.files().get(
        fileId=file_id,
        fields="id,name,mimeType,size,modifiedTime,parents,trashed",
        supportsAllDrives=True,
    ).execute(num_retries=RETRIES)


def download_file(drive, file_id: str, dest: Path) -> int:
    """Stream a Drive file to disk. Returns bytes written."""
    from googleapiclient.http import MediaIoBaseDownload

    dest.parent.mkdir(parents=True, exist_ok=True)
    request = drive.files().get_media(fileId=file_id, supportsAllDrives=True)
    with open(dest, "wb") as fh:
        downloader = MediaIoBaseDownload(fh, request, chunksize=16 * 1024 * 1024)
        done = False
        while not done:
            _, done = downloader.next_chunk(num_retries=RETRIES)
    return dest.stat().st_size


def read_text(drive, file_id: str) -> str:
    from googleapiclient.http import MediaIoBaseDownload

    buf = io.BytesIO()
    downloader = MediaIoBaseDownload(buf, drive.files().get_media(fileId=file_id, supportsAllDrives=True))
    done = False
    while not done:
        _, done = downloader.next_chunk(num_retries=RETRIES)
    return buf.getvalue().decode("utf-8")


def find_child(drive, parent_id: str, name: str, folder: bool = False) -> Optional[str]:
    q = f"name='{_q(name)}' and '{parent_id}' in parents and trashed=false"
    if folder:
        q += f" and mimeType='{FOLDER_MIME}'"
    res = drive.files().list(
        q=q, fields="files(id,modifiedTime)", orderBy="modifiedTime desc",
        supportsAllDrives=True, includeItemsFromAllDrives=True,
    ).execute(num_retries=RETRIES)
    files = res.get("files", [])
    return files[0]["id"] if files else None


def ensure_folder(drive, parent_id: str, name: str) -> str:
    existing = find_child(drive, parent_id, name, folder=True)
    if existing:
        return existing
    body = {"name": name, "mimeType": FOLDER_MIME, "parents": [parent_id]}
    return drive.files().create(body=body, fields="id", supportsAllDrives=True).execute(num_retries=RETRIES)["id"]


def upload_file(drive, path: Path, parent_id: str, name: Optional[str] = None) -> str:
    from googleapiclient.http import MediaFileUpload

    name = name or path.name
    mime = MIME_MAP.get(path.suffix, "application/octet-stream")
    media = MediaFileUpload(str(path), mimetype=mime, resumable=True)
    body = {"name": name, "parents": [parent_id]}
    return drive.files().create(
        body=body, media_body=media, fields="id", supportsAllDrives=True
    ).execute(num_retries=RETRIES)["id"]


def upload_run(drive, run_dir: Path, run_id: str) -> str:
    """Create results/<run_id>/ and upload the worker output. done.json goes last.

    Raises if any file fails, so a half-uploaded run is never announced to Claude.
    Returns the run folder ID.
    """
    folder_id = ensure_folder(drive, RESULTS_ID, run_id)
    names = [n for n in UPLOAD_ORDER if (run_dir / n).exists()]
    names += [n for n in DEBUG_FILES if (run_dir / n).exists()]
    for name in names:
        upload_file(drive, run_dir / name, folder_id)
    if not (run_dir / "done.json").exists():
        raise RuntimeError("done.json missing — refusing to publish incomplete run")
    upload_file(drive, run_dir / "done.json", folder_id)
    return folder_id


# ── Ledger (results/state/ledger.json) ──────────────────────────────────────

def _ledger_ref(drive):
    state_id = ensure_folder(drive, RESULTS_ID, "state")
    return state_id, find_child(drive, state_id, "ledger.json")


def ledger_entries(drive) -> list:
    _, ledger_id = _ledger_ref(drive)
    if not ledger_id:
        return []
    try:
        data = json.loads(read_text(drive, ledger_id))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def ledger_has_ok(drive, sha256: str) -> bool:
    return any(e.get("sha256") == sha256 and e.get("status") == "ok" for e in ledger_entries(drive))


def ledger_append(drive, run_id: str, sha256: str, status: str, attempts: int = 1) -> None:
    from googleapiclient.http import MediaIoBaseUpload

    state_id, ledger_id = _ledger_ref(drive)
    entries = ledger_entries(drive) if ledger_id else []
    entries.append({
        "sha256": sha256,
        "run_id": run_id,
        "status": status,
        "attempts": attempts,
        "processed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00"),
    })
    media = MediaIoBaseUpload(
        io.BytesIO(json.dumps(entries, ensure_ascii=False, indent=2).encode("utf-8")),
        mimetype="application/json", resumable=False,
    )
    if ledger_id:
        drive.files().update(fileId=ledger_id, media_body=media, supportsAllDrives=True).execute(num_retries=RETRIES)
    else:
        drive.files().create(
            body={"name": "ledger.json", "parents": [state_id]},
            media_body=media, fields="id", supportsAllDrives=True,
        ).execute(num_retries=RETRIES)


# ── Glossary (docs/taxonomy.yaml → Whisper initial_prompt) ──────────────────

def glossary_from_yaml(raw: str) -> str:
    """Same extraction the old receiver did: every string value, de-duplicated."""
    import yaml

    try:
        data = yaml.safe_load(raw)
    except Exception:
        return raw
    terms = []

    def walk(node):
        if isinstance(node, str):
            terms.append(node)
        elif isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)
    return ", ".join(sorted({t.strip() for t in terms if len(t.strip()) > 2}))


def fetch_glossary(drive) -> str:
    try:
        file_id = find_child(drive, DOCS_ID, "taxonomy.yaml")
        if not file_id:
            return ""
        return glossary_from_yaml(read_text(drive, file_id))
    except Exception as e:  # glossary is an optimisation, never a reason to fail the job
        print(f"⚠ glossary fetch failed: {e}", flush=True)
        return ""


# ── Archive the original recording ──────────────────────────────────────────

def archive_original(drive, file_id: str) -> str:
    """Move the source recording to archive/audio/<year>/ (by file ID, not by name)."""
    meta = get_file_meta(drive, file_id)
    year = datetime.now(timezone.utc).strftime("%Y")
    audio_id = ensure_folder(drive, ARCHIVE_ID, "audio")
    year_id = ensure_folder(drive, audio_id, year)
    remove = ",".join(meta.get("parents", []))
    drive.files().update(
        fileId=file_id, addParents=year_id, removeParents=remove,
        fields="id,parents", supportsAllDrives=True,
    ).execute(num_retries=RETRIES)
    return year_id

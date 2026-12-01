#!/usr/bin/env python3
"""Wake the Claude MeetingCapture worker task when the RunPod job finishes.

Env: FIRE_URL   — the task's Fire URL (…/v1/claude_code/routines/trig_…/fire)
     FIRE_TOKEN — the task's bearer token (shown once when generated)
"""

import json
import os
import urllib.error
import urllib.request

BETA_HEADER = os.environ.get("FIRE_BETA_HEADER", "experimental-cc-routine-2026-04-01")


def fire(text: str, timeout: int = 30) -> bool:
    url = os.environ.get("FIRE_URL", "")
    token = os.environ.get("FIRE_TOKEN", "")
    if not url or not token:
        print("⚠ FIRE_URL / FIRE_TOKEN not set — Claude will not be woken", flush=True)
        return False
    req = urllib.request.Request(
        url,
        data=json.dumps({"text": text}).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "anthropic-beta": BETA_HEADER,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            print(f"🔔 Fired Claude: HTTP {resp.status}", flush=True)
            return 200 <= resp.status < 300
    except urllib.error.HTTPError as e:
        print(f"⚠ Fire failed: HTTP {e.code} {e.read()[:200]!r}", flush=True)
    except Exception as e:
        print(f"⚠ Fire failed: {e}", flush=True)
    return False

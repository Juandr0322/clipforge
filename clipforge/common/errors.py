"""
What a failed job shows on the review page.

Stages store the raw exception text in manifest.error (for the CLI and
debugging). The page must only get fixed sentences (docs/LESSONS.md), so
`page_error` maps known API failures to a clear instruction, keeps
messages that stages already wrote as page-safe sentences, and replaces
anything else with a generic sentence naming the step.
"""
from __future__ import annotations

import re

KEY_REJECTED = ("Claude rejected the API key. Put a valid ANTHROPIC_API_KEY "
                "in .env (no quotes or spaces), restart ClipForge, then "
                "retry.")
NO_CREDIT = ("The Claude API account is out of credit. Add credit in the "
             "Anthropic Console, then retry.")
RATE_LIMITED = ("The Claude API is rate-limiting this key. Wait a minute, "
                "then retry.")
API_BUSY = "The Claude API is busy right now. Wait a minute, then retry."
NO_NETWORK = ("Could not reach the Claude API. Check the internet "
              "connection, then retry.")

# (pattern in the raw text, sentence); first match wins
_KNOWN = [
    (r"authentication_error|invalid x-api-key|error code: 401|"
     r"api[_ ]key.*(missing|not set|invalid)", KEY_REJECTED),
    (r"credit balance|billing|error code: 402", NO_CREDIT),
    (r"rate_limit|error code: 429", RATE_LIMITED),
    (r"overloaded|error code: 529|error code: 5\d\d", API_BUSY),
    (r"apiconnectionerror|connection error|name or service not known|"
     r"getaddrinfo failed", NO_NETWORK),
]

_STEP = {"ingested": "importing the video", "transcribed": "transcribing",
         "candidates_ready": "picking highlights",
         "refined": "tightening the cuts", "reframed": "reframing",
         "rendered": "rendering"}

_UNSAFE = re.compile(r"[/\\{}\[\]<>'\"`\n\r\t]|error code|traceback|"
                     r"exception|errno|request_id|ffmpeg|ffprobe",
                     re.IGNORECASE)


def page_error(raw, stage=None, job_id: str | None = None) -> str:
    stage_name = getattr(stage, "value", stage)
    step = _STEP.get(stage_name, "processing")
    generic = (f"The {step} step failed. The details are in the ClipForge "
               "window; press retry once it is fixed.")
    if not isinstance(raw, str) or not raw.strip():
        return generic
    low = raw.lower()
    for pat, sentence in _KNOWN:
        if re.search(pat, low):
            return sentence
    text = raw.strip()
    if (len(text) > 220 or _UNSAFE.search(text)
            or (job_id and job_id in text)):
        return generic
    return text

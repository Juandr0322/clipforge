"""Check schemas/*.schema.json against the files the pipeline really writes.

1. Every schema is valid JSON Schema (draft 2020-12).
2. Committed fixtures validate.
3. A mock-engine run (ingest -> refine) on a fixture video writes
   manifest/transcript/candidates/refined files that validate.
4. Optional: extra job dirs given as arguments are validated too
   (e.g. `python scripts/validate_schemas.py ~/clipforge-workspace/*`).

Needs ffmpeg and `pip install jsonschema`. Exit code 1 on any failure.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent
SCHEMAS = ROOT / "schemas"
JOB_FILES = {  # job-dir file -> schema
    "manifest.json": "manifest",
    "transcript.json": "transcript",
    "candidates.json": "candidates",
    "refined.json": "refined",
}
FIXTURES = {ROOT / "tests/fixtures/candidates_v1.json": "candidates"}
VIDEO = ROOT / "tests/fixtures/speech_60s.mp4"
STAGES = {"ingest": [], "transcribe": ["--engine", "mock"],
          "highlight": ["--engine", "mock"], "refine": []}


def load_validators() -> dict[str, Draft202012Validator]:
    out = {}
    for p in sorted(SCHEMAS.glob("*.schema.json")):
        schema = json.loads(p.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        out[p.name.removesuffix(".schema.json")] = Draft202012Validator(schema)
    return out


def check(path: Path, v: Draft202012Validator) -> int:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    errs = sorted(v.iter_errors(data), key=lambda e: list(e.path))
    for e in errs[:5]:
        print(f"FAIL {path}: {'/'.join(map(str, e.path)) or '<root>'}: {e.message}")
    if not errs:
        print(f"ok   {path.name} ({path.parent.name})")
    return len(errs)


def check_job(job: Path, vs: dict) -> int:
    found = [(job / f, s) for f, s in JOB_FILES.items() if (job / f).is_file()]
    return sum(check(p, vs[s]) for p, s in found)


def mock_run(ws: Path) -> Path:
    env = {**os.environ, "CLIPFORGE_ASR": "mock", "CLIPFORGE_HL": "mock",
           "CLIPFORGE_DETECTOR": "haar"}
    job = "schemacheck"
    for stage, opts in STAGES.items():
        arg = [str(VIDEO), "--job-id", job] if stage == "ingest" else [job]
        subprocess.run([sys.executable, "-m", "clipforge.cli", stage, *arg,
                        *opts, "--workspace", str(ws)], env=env, check=True,
                       cwd=ROOT, stdout=subprocess.DEVNULL)
    return ws / job


def main(argv: list[str]) -> int:
    vs = load_validators()
    print(f"schemas valid: {', '.join(vs)}")
    bad = sum(check(p, vs[s]) for p, s in FIXTURES.items())
    with tempfile.TemporaryDirectory() as tmp:
        job = mock_run(Path(tmp))
        missing = [f for f in JOB_FILES if not (job / f).is_file()]
        if missing:
            print(f"FAIL mock run did not write {missing}")
            bad += len(missing)
        bad += check_job(job, vs)
    for d in argv:
        bad += check_job(Path(d), vs)
    print("schema validation:", "FAILED" if bad else "passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

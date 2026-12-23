# SPDX-License-Identifier: AGPL-3.0-only
"""Run the real-crash benchmark against locally downloaded logs.

    python -m bench.run --logs DIR [--json OUT]

``--json bench/results.json`` refreshes the committed results; ``scripts/gen_docs.py``
then renders the table in bench/README.md from that file.

DIR holds the logs named ``<id>.bin`` (the ``id`` field of bench/real_crashes.json).
Nothing is downloaded: fetch each entry's ``source_url`` yourself. A file whose
sha256 differs from the manifest is reported and skipped, so results always refer
to the labelled flight. Missing files are skipped, and ``--json`` then refuses to write
unless ``--allow-partial`` is given, so a partial run never replaces the committed results.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

from ardupilot_mcp import __version__
from ardupilot_mcp.orchestrator import diagnose
from ardupilot_mcp.parser import parse_bin

from .scoring import Score, score_report, summarize

MANIFEST = os.path.join(os.path.dirname(__file__), "real_crashes.json")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _revision() -> str | None:
    """The checkout the run measured, e.g. ``ad5035b`` or ``ad5035b-dirty``."""
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            capture_output=True,
            text=True,
            check=True,
            cwd=os.path.dirname(__file__),
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def _score_file(entry: dict, logs: str) -> Score | str:
    """The entry's score, or why its log was skipped."""
    path = os.path.join(logs, f"{entry['id']}.bin")
    if not os.path.exists(path):
        return "missing"
    if _sha256(path) != entry["sha256"]:
        return "sha256 mismatch"
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # pymavlink prints on corrupt bytes
            return score_report(entry, diagnose(parse_bin(path)))
    except Exception as exc:  # noqa: BLE001 - one unreadable log must not abort the run
        return f"could not analyse: {exc}"


def _score_all(entries: list[dict], logs: str, jobs: int) -> list[Score | str]:
    dirs = [logs] * len(entries)
    if jobs <= 1:
        return list(map(_score_file, entries, dirs))
    with ProcessPoolExecutor(jobs) as pool:
        return list(pool.map(_score_file, entries, dirs))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--logs", required=True, help="directory with <id>.bin files")
    ap.add_argument("--json", help="write per-log scores and the summary here")
    ap.add_argument("--allow-partial", action="store_true", help="write --json even when logs were skipped")
    ap.add_argument("--jobs", type=int, default=1, help="logs to analyse at the same time (default 1)")
    args = ap.parse_args(argv)
    if not os.path.isdir(args.logs):
        ap.error(f"--logs {args.logs!r} is not a directory")

    with open(MANIFEST, encoding="utf-8") as fh:
        entries = json.load(fh)["entries"]
    scores, skipped = [], []
    unavailable = [e["id"] for e in entries if e.get("unavailable")]
    entries = [e for e in entries if not e.get("unavailable")]
    for e, s in zip(entries, _score_all(entries, args.logs, args.jobs), strict=True):
        if isinstance(s, str):
            skipped.append((e["id"], s))
            continue
        scores.append(s)
        mark = {True: "HIT ", False: "miss", None: "  - "}[s.hit]
        fc = f" false-critical: {', '.join(s.false_criticals)}" if s.false_criticals else ""
        print(f"{mark} {s.id:<12} {s.category:<22} top={s.top_check} onset={s.onset_check}{fc}")
    summary = summarize(scores)
    summary["measured_on"] = {"version": __version__, "revision": _revision()}
    if unavailable:
        summary["unavailable"] = unavailable  # their source is gone; not part of the score
    print(json.dumps(summary, indent=1))
    for sid, why in skipped:
        print(f"skipped {sid}: {why}", file=sys.stderr)
    if args.json:
        if skipped and not args.allow_partial:
            print(
                f"not writing {args.json}: {len(skipped)} of {len(entries)} logs were skipped "
                "(pass --allow-partial to write it anyway)",
                file=sys.stderr,
            )
            return 1
        with open(args.json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"summary": summary, "scores": [asdict(s) for s in scores]}, fh, indent=1)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

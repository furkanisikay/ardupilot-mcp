# AGENTS.md — rules for AI agents & contributors

This file is the contract for anyone (human or AI: Claude Code, Cursor, Copilot,
Codex, …) working in this repo. Read it before changing anything. `CLAUDE.md`,
`.cursor/rules/` and `.github/copilot-instructions.md` all point here.

## What this is

An **MCP server that diagnoses ArduPilot flight logs** (onboard DataFlash `.bin` and
ground-station `.tlog`). You give it a log; an LLM client (Claude Desktop, …) calls our
tools and explains in plain language what went wrong, grounded in a deterministic check
engine. Licensed AGPL-3.0-only.

## Golden rules (do not break these)

1. **Deterministic core, LLM explains.** Every finding is produced by a deterministic
   check (thresholds, math, decoded events) — never by an LLM. The LLM only narrates
   and cites. Do not add "the model decides if it's bad" logic to the server.
2. **Offline & read-only by construction.** The server parses local files only. It must
   never open a network connection, arm/fly a vehicle, or write parameters. This is the
   whole safety story — do not add actuation or network I/O to the package.
3. **No unsupported assumptions.** Every numeric threshold, enum, default and factual
   claim must be backed by an authoritative source (ArduPilot wiki/firmware, MAVLink,
   the MCP spec) and recorded in [`docs/SOURCES.md`](docs/SOURCES.md). Put the source
   URL in a comment next to the constant. If it's a judgement call we chose, label it a
   *design choice*, not a fact.
4. **Keep docs in sync.** Run `python scripts/gen_docs.py` after changing a tool, a check
   or the version, or after refreshing `bench/results.json`: it regenerates
   `docs/reference.md`, the version in `server.json` and `.claude-plugin/*.json`, the
   license in `.claude-plugin/plugin.json`, and the `<!-- gen:NAME -->` regions of
   `README.md`, `README.en.md` and `bench/README.md` (the example output, the check and
   benchmark-log counts, the benchmark table). Edit text outside those markers only.
   `tests/test_docs_sync.py` fails when any of them is stale or when a tool is missing
   from the tools table of `README.md` or `README.en.md`. A user-visible change needs a
   `CHANGELOG.md` entry (the PR workflow fails without one) and a new threshold an entry
   in `docs/SOURCES.md` (reviewers check that).
5. **Tests gate everything.** `ruff`, `mypy` and `pytest` must all pass. New behaviour
   needs tests. CI runs these on every PR and protects `main`.

## Architecture (where things live)

```
ardupilot_mcp/
  parser.py        DataFlash .bin -> FlightLog   (the ONLY pymavlink-dependent module;
                   numpy-decodes columns from pymavlink's index, falls back to recv_match)
  flight_log.py    FlightLog domain model (pure, columnar; checks/tests use this, no real .bin needed)
  model.py         Pydantic models (Finding, DiagnosisReport, VehicleProfile, ...)
  checks/          one module per check; @register_check auto-registers it
    base.py        Check ABC + registry (id, requires, vehicles, run())
    util.py        shared numeric helpers (intervals_above, make_finding, ...)
  orchestrator.py  runs all checks -> DiagnosisReport (+ attaches doc references)
  forum_report.py  forum_report tool: paste-ready Markdown reply with text plots, no positions
  dedupe.py        one event, one finding: ERR / failsafe-mode / firmware echoes join the
                   finding that measured the event (`Finding.related`)
  timeline.py      incident timeline: onset (first anomaly while armed) vs impact; flags
                   findings that start after the crash (`after_impact`). Time order, never cause
  tuning.py        advisory tuning (notch, PID, autotune) — not a check
  notch.py         harmonic-notch advice from the batch sampler (ISBH/ISBD), a fast IMU
                   stream, the in-flight FFT (FTN1) or ESC RPM, with the mode and REF for the
                   vehicle; ESC RPM also tells a motor harmonic from a frame resonance
  profile.py       VehicleProfile (frame, motors, battery cells, power margin)
  tlog.py          MAVLink telemetry log (.tlog) -> FlightLog, mapped onto the DataFlash
                   names the checks read (ATT, VIBE, XKF4, BAT, GPS, RCIN/RCOU, ...)
  param_file.py    parse a user-exported .param / .params file
  param_meta.py    documented parameter metadata per firmware release, bundled in
                   data/params/ (facts only; regenerate with scripts/gen_param_meta.py)
  usual_params.py  settings few other craft fly with, against data/usual/ (made from the
                   logs of several hundred craft by scripts/gen_usual_params.py)
  ardupilot_meta.py  ArduPilot reference data (modes, ERR/EV enums, frame classes)
  ardupilot_docs.py  curated, verified ArduPilot doc URLs attached to findings
  server.py        MCPServer (MCP Python SDK 2) + the read-only MCP tools; tools run on
                   worker threads, so the log cache is locked
  __main__.py      `python -m ardupilot_mcp` (stdio)
tests/             pytest; synthetic logs via tests/helpers.py + tests/synth_bin.py
tests/scenarios/   labelled fault-injection flights in Copter-4.6.3's exact log format
                   (tests/test_scenarios.py: expected findings fire, clean flights stay clean)
bench/             real-crash benchmark: labelled forum flights (URL + sha256 + label, no
                   logs) and an offline scorer, `python -m bench.run --logs DIR`
scripts/          gen_docs.py (generated docs, manifests, README regions), gen_param_meta.py, gen_usual_params.py, gen_motor_geometry.py
docs/              SOURCES.md (every assumption, audited and cited), reference.md (generated),
                   clients.md (client setup), design/ (dated design records)
.github/           CONTRIBUTING, SECURITY, CLA, issue/PR templates, workflows
```

## How to add a check (the main contribution path)

A check is one module + one test. The registry makes it a drop-in.

1. Create `ardupilot_mcp/checks/<name>.py`:
   ```python
   from ..flight_log import FlightLog
   from ..model import Finding, Severity
   from .base import Check, register_check
   from .util import make_finding

   THRESHOLD = 60.0  # source: <authoritative URL for this value>


   @register_check
   class MyCheck(Check):
       id = "my_check"
       title = "My check"
       category = "vibration"  # grouping
       requires = {"VIBE"}  # message types needed (auto-skip if absent)
       vehicles = None  # or {"copter", "heli"} to gate by vehicle kind
       description = "One line for list_checks."

       def run(self, log: FlightLog) -> list[Finding]: ...  # deterministic; cite numbers in the explanation
   ```
2. Add `"my_check"` to `_CHECK_MODULES` in `ardupilot_mcp/checks/__init__.py`.
3. (Optional) map it to doc references in `CHECK_TOPICS` in `ardupilot_mcp/ardupilot_docs.py`.
4. Write `tests/checks/test_my_check.py`: the skip/empty case, a clean (no-finding)
   case, and one case per severity. Test against synthetic logs (`make_flight_log` /
   `build_series`) — no real `.bin` needed.
5. Run `python scripts/gen_docs.py` (the check appears in `docs/reference.md`), add a
   `CHANGELOG.md` entry, and add any new threshold to `docs/SOURCES.md` with its source.
6. If the check fires on a new kind of fault, add a labelled flight to
   `tests/scenarios/flights.py` (and a benign variant that must stay clean).
7. Run the commands below until green. If you have the benchmark logs locally, run
   `python -m bench.run --logs DIR` before and after, and put the change in top-1, top-3
   and false criticals in the changelog entry (a threshold change must not raise false
   criticals without a reason).

## Commands

```bash
pip install -e ".[dev]"
ruff check ardupilot_mcp tests scripts bench examples    # lint
ruff format ardupilot_mcp tests scripts bench examples   # format
mypy ardupilot_mcp                    # types
pytest                                # tests (includes the docs-sync gate)
python scripts/gen_docs.py            # regenerate docs/reference.md, the manifests and README regions
pre-commit install                    # optional: run the above on every commit
python -m ardupilot_mcp               # run the server (stdio)
python examples/analyze.py log.bin    # diagnose a log from the CLI
```

## Conventions

- Thresholds/facts in **named module-level constants**, each with a source comment.
- Finding `explanation` must cite the concrete numbers (peaks, counts, thresholds);
  numeric evidence goes in `samples=`.
- Be conservative — **avoid false positives**. Prefer skipping to crying wolf. Validate
  new checks against `_reallogs/` (gitignored real logs) so clean flights stay clean.
- `samples` values are numbers, not strings (the Pydantic model enforces it).
- **Multi-instance messages.** 4.x logs every IMU/GPS/compass/battery/EKF core under ONE
  message name (VIBE.IMU, GPS.I, MAG.I, BAT.Inst, XKF*.C). Never read them as one series:
  loop over `log.instances(mtype)` and use `log.series(mtype, field, inst)`. Decide severity
  from the primary instance and label the rest.
- **Armed time.** Ground/bench data (before arming, after disarm) looks like faults. Use
  `log.armed_mask(times)` / `log.armed_intervals()` for in-flight judgements.
- `log.get()` builds dicts — fine for event-like types (ERR/EV/MODE/MSG); for high-rate data
  use `series()`/`times()`/`aligned()`, which stay in numpy.
- Python ≥ 3.11, full type hints, `from __future__ import annotations`.
- Every Python file outside `tests/` starts with `# SPDX-License-Identifier: AGPL-3.0-only`.
- PR titles and squash commits follow Conventional Commits (`feat:`, `fix:`, `docs:`, ...);
  the title sets the release-notes label.

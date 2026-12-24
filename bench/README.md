# Real-crash benchmark

`real_crashes.json` lists real ArduPilot flight logs that users posted on
[discuss.ardupilot.org](https://discuss.ardupilot.org), each labelled with the cause that
someone who analysed the log stated in the thread.

## What a label means

- **confirmed**: an ArduPilot developer stated the cause, or the pilot confirmed that the fix worked.
- **expert**: an experienced helper stated the cause and the pilot accepted it.
- Threads where the replies only guessed, contradicted each other or never reached a cause
  are left out. A label quotes nobody: `rationale` is a one-sentence summary and
  `label_post` links the post it rests on.

Categories: `vibration`, `power_brownout`, `thrust_loss_motor_esc`, `compass_interference`, `gps`,
`ekf`, `rc_failsafe_link`, `tuning_oscillation`, `mechanical_frame`, `configuration`,
`pilot_error`, `firmware_bug`, `not_a_fault`.

## The logs are not here

The logs belong to the people who posted them, so they are not redistributed. Each entry has
its `source_url` and `sha256`. Download the files (unpack a `.zip` source to its `.bin`), name
each one `<id>.bin`, and run:

```bash
python -m bench.run --logs DIR [--json scores.json]
```

A file whose sha256 differs from the manifest is skipped, so a score always refers to the
labelled flight. The runner never touches the network.

## What is scored

For each log, `bench/scoring.py` takes the report's findings in report order: before the
impact first, then the most severe, with a finding that another names as its explanation
moved in front of it.

- **top-1**: the first WARN/CRITICAL finding points at the labelled cause.
- **top-3**: one of the first three does.
- **false critical**: a CRITICAL finding that points at neither the cause nor a listed
  secondary cause. Findings that only record the crash itself (ERR `CRASH_CHECK`, the
  crash-check disarm, a crash-failsafe mode change) name no cause and are never false, and neither
  is a finding that states the labelled cause itself (the entry's `cause`, below). On a
  `not_a_fault` flight, every other CRITICAL finding is false.
- `pilot_error`, `firmware_bug` and `not_a_fault` have no check of their own, so they count only
  towards false criticals and, when a finding can state the cause, the strict score.
- **strict (cause)**: an entry's `cause` lists the findings that state its labelled cause
  itself, as `[check, title pattern]` pairs written from the label (the check id may be an
  alternation, the pattern is a case-insensitive regex). The category score credits any finding
  from a check that could name the cause; the strict score credits only the one that does. An
  entry whose cause no finding could state from the log has no `cause` and is not scored strictly.

An entry marked `unavailable` lost its source (the file was removed); it stays in the manifest
for the record and is left out of every score.

A finding points at a cause through its check (`CATEGORY_CHECKS`). For the `events`,
`firmware` and `integrity` checks, which report many subsystems, the ERR subsystem, verdict
or symptom named in the title decides it (a recording that ends mid-flight is the brown-out
signature).

## Results on unseen logs

The benchmark's logs also guided the checks, so its scores flatter them. Each batch below was
labelled from its thread and scored once before anyone read the reports or changed a check for it;
only then did it join the benchmark. These rows are never re-measured.

| Batch | Code | Top-1 | Top-3 | Strict first | Strict top-3 | False criticals |
|---|---|---|---|---|---|---|
| 16 forum crashes, December 2026 | `638b65b` | 7 / 16 | 10 / 16 | 4 / 12 | 7 / 12 | 10 |
| 16 forum flights, 5 of them without a fault, December 2026 | `1fb0e53` | 5 / 9 | 8 / 9 | 1 / 2 | 1 / 2 | 10 |
| 12 forum crashes picked for their setup errors and motor failures, December 2026 | `ad7c77a` | 2 / 12 | 2 / 12 | 1 / 12 | 1 / 12 | 14 |
| 20 forum flights, 3 of them without a fault, December 2026 | `77abfbf` | 3 / 15 | 6 / 15 | 3 / 17 | 6 / 17 | 14 |
| 30 forum flights, 2018 to 2026, December 2026 | `8e368f8` | 13 / 27 | 16 / 27 | 8 / 28 | 11 / 28 | 25 |
| 25 forum flights, 13 of them without a crash, December 2026 | `129494b` | 9 / 22 | 11 / 22 | 8 / 25 | 10 / 25 | 30 |
| 20 Plane and QuadPlane forum flights, December 2026 | `2b84b95` | 5 / 14 | 8 / 14 | 6 / 19 | 9 / 19 | 18 |
| 25 multicopter forum flights, December 2026 | `4e5a1fb` | 14 / 25 | 18 / 25 | 11 / 25 | 14 / 25 | 14 |
| 30 forum flights, most of them multicopters, December 2026 | `c6a696d` | 12 / 29 | 16 / 29 | 5 / 29 | 8 / 29 | 13 |
| 28 forum flights, December 2026 | `c6a696d` | 13 / 27 | 17 / 27 | 13 / 28 | 16 / 28 | 12 |
| 45 forum flights, December 2026 | `bd2c9ac` | 16 / 39 | 21 / 39 | 10 / 38 | 14 / 38 | 27 |
| 76 forum flights, 7 of them without a fault, December 2026 | `1219314` | 23 / 67 | 41 / 67 | 17 / 69 | 28 / 69 | 34 |
| 72 forum flights, 9 of them without a fault, December 2026 | `8c0be72` | 20 / 63 | 29 / 63 | 13 / 62 | 24 / 62 | 18 |
| 45 forum flights, 8 of them without a fault, December 2026 | `4e0aeb0` | 10 / 31 | 16 / 31 | 10 / 34 | 13 / 34 | 19 |
| 73 forum flights, 10 of them without a fault, December 2026 | `4e0aeb0` | 24 / 61 | 40 / 61 | 17 / 62 | 27 / 62 | 33 |
| 78 forum flights, 12 of them without a fault, December 2026 | `b9eb05d` | 23 / 60 | 33 / 60 | 19 / 66 | 30 / 66 | 47 |
| 74 flights from the forum and the issue tracker, 11 of them without a fault, December 2026 | `542c801` | 19 / 55 | 29 / 55 | 15 / 63 | 25 / 63 | 28 |
| 68 flights from the forum and the issue tracker, 12 of them without a fault, December 2026 | `542c801` | 17 / 52 | 25 / 52 | 14 / 53 | 18 / 53 | 21 |
| 61 flights from the forum and the issue tracker, 5 of them without a fault, December 2026 | `43e288b` | 16 / 50 | 25 / 50 | 11 / 56 | 16 / 56 | 22 |
| 41 forum flights, 6 of them without a fault, December 2026 | `da257ab` | 15 / 30 | 19 / 30 | 9 / 35 | 11 / 35 | 15 |
| 67 forum flights, 11 of them without a fault, December 2026 | `924d369` | 20 / 53 | 28 / 53 | 13 / 60 | 19 / 60 | 27 |
| 68 forum flights, 9 of them without a fault, December 2026 | `05511a2` | 24 / 55 | 29 / 55 | 9 / 59 | 12 / 59 | 16 |
| 52 forum flights, 7 of them without a fault, December 2026 | `9121503` | 11 / 40 | 17 / 40 | 8 / 45 | 16 / 45 | 28 |

Of the 76 flights, 21 labels are weak (a guess in the thread, or one its owner doubted). Those flights did not join the benchmark; the 55
others score 17 / 49, 31 / 49, 14 / 51, 22 / 51 and 18 false criticals. Of the 72 flights, 16 labels are weak and stay out too; the 56 others score
18 / 49, 23 / 49, 10 / 48, 18 / 48 and 12 false criticals. Of the 45 and the 73 flights, 6 and 15 labels are weak; the 39 others of the first score
9 / 26, 14 / 26, 8 / 29, 10 / 29 and 16 false criticals, the 58 others of the second 21 / 47, 34 / 47, 14 / 47, 22 / 47 and 21.
Of the 78 flights, 6 labels are weak; the 72 others score 20 / 55, 30 / 55, 17 / 60, 27 / 60 and 46 false criticals.

The 78 flights also scored `4e0aeb0`: 24 / 60, 32 / 60, 20 / 66, 29 / 66 and 50 false criticals. Between the two commits the checks gained many
rules for settings, and the strict score on the benchmark rose from 313 to 338 of 482: rules written from single logs did not carry over.

Of the 74 flights, 3 labels are weak and none of them is scored. The 74 also scored two older commits: `a56fd88` with 19 / 55, 27 / 55, 15 / 63,
23 / 63 and 36 false criticals, `ab41ec4` with 11 / 55, 23 / 55, 9 / 63, 15 / 63 and 51. Eight of the 63 causes are firmware bugs, eleven are
settings: the tool states one of these nineteen first.

Of the 68 flights, 17 labels are weak; the 51 others score 16 / 40, 23 / 40, 13 / 41, 17 / 41 and 12 false criticals. The 68 also scored `a56fd88`
with 18 / 52, 26 / 52, 14 / 53, 17 / 53 and 22 false criticals, and `ab41ec4` with 11 / 52, 18 / 52, 7 / 53, 14 / 53 and 28.

On the same 68 flights a language model that saw nothing but the answers of this server's tools (about twelve calls a flight; no thread, no
label, no raw log) wrote down its causes in order. It named the labelled cause first on 23 of the 53 and among its first three on 30, where the list of findings
has 14 and 18. Of the 12 flights without a fault it called 5 sound, left 4 open and saw a fault in 3. Whether its words meant the labelled cause was
judged by hand, not by the pattern that scores the findings, so the two counts compare only roughly. The findings are the smaller part of what
the tools can show: on 15 of the 30 the list has the cause nowhere in its first three.

Of the 61 flights, 16 labels are weak; the 45 others score 12 / 37, 18 / 37, 10 / 42, 13 / 42 and 18 false criticals. Four of the five flights
without a fault were drawn on top of the random ones; none of the four has a critical finding. The 61 also scored `542c801` with 17 / 50, 23 / 50,
10 / 56, 15 / 56 and 21 false criticals, `a56fd88` with 17 / 50, 21 / 50, 10 / 56, 15 / 56 and 22, and `ab41ec4` with 13 / 50, 18 / 50, 6 / 56, 12 / 56
and 23. The work between `542c801` and `43e288b`, most of it on logs already in the benchmark, brought one more first cause here.

The language model with nothing but the tools' answers (about fifteen calls a flight) named the labelled cause of these flights first on 23 of
the 56 and among its first three on 31, where the list of findings has 11 and 16. A second reader, who saw only its causes and the labels, judged
the match; 15 of the 56 verdicts were close. Of the 20 faults by a setting the list names none and the model 7. Of the five flights without a
fault it called two sound and left three open.

Of the 41 flights, 13 labels are weak; the 28 others score 10 / 21, 12 / 21, 8 / 24, 10 / 24 and 12 false criticals. The 41 also scored `43e288b` with
16 / 30, 20 / 30, 10 / 35, 12 / 35 and 16 false criticals, and `ab41ec4` with 13 / 30, 19 / 30, 9 / 35, 10 / 35 and 24. On these flights the work since
`ab41ec4` took away false criticals and did not find more causes.

The language model with nothing but the tools' answers named the labelled cause of these flights first on 14 of the 35 and among its first three
on 21, where the list of findings has 9 and 11; 11 of the 35 verdicts were close. Of the six flights without a fault it called five sound.

Of the 67 flights, 15 labels are weak; the 52 others score 17 / 44, 23 / 44, 11 / 49, 15 / 49 and 23 false criticals. The 67 also scored `da257ab` with
19 / 53, 27 / 53, 13 / 60, 19 / 60 and 28 false criticals, and `ab41ec4` with 16 / 53, 23 / 53, 11 / 60, 16 / 60 and 40. The work between `da257ab` and
`924d369` brought more first causes on the logs already in the benchmark and none here. Of the 15 faults by a setting and the seven by
tuning, the list names the category of two first.

Two language models read the 67 flights with nothing but the tools' answers, one with those of `da257ab` and one with those of `924d369` (at most eight
calls a flight). Two judges, who did not know which reader had written what, compared the causes with the labels and agreed on 130 of the 134. Of the
56 faults the reader of the newer tools named the labelled cause first on 29 or 31, by judge, and among its first three on 37 or 40; the reader of the
older ones on 22 and on 33 or 34. The findings alone have the labelled cause first on 13 of 60. Of the 11 flights without a fault the readers called four
and five sound.

Of the 68 flights scored with `05511a2`, 30 labels are weak; the 38 others score 18 / 32, 21 / 32, 8 / 35, 10 / 35 and 8 false criticals. The 68 also scored `924d369` with
23 / 55, 29 / 55, 9 / 59, 12 / 59 and 17 false criticals, and `ab41ec4` with 17 / 55, 27 / 55, 5 / 59, 8 / 59 and 41. The work between `924d369` and
`05511a2` changed next to nothing here. None of the 14 faults by a setting, the seven by tuning, the four by GPS and the four firmware bugs is named first.

Two language models read the 68 flights of `05511a2` in the same way, one with the answers of `ab41ec4` and one with those of `05511a2`. The two judges agreed on 134 of
the 136 answers. Of the 59 faults the reader of the newer tools named the labelled cause first on 16 and among its first three on 29; the reader of
the older ones on 17 or 18, by judge, and on 23 or 25. Neither difference is beyond chance (sign test: 0.69 or 1 for the first cause, 0.39 or 0.18 for the
first three). Of the 9 flights without a fault they called four and five sound.

Of the 52 flights, 20 labels are weak; the 32 others score 7 / 26, 12 / 26, 6 / 31, 13 / 31 and 15 false criticals. The 52 also scored `05511a2` with
11 / 40, 17 / 40, 8 / 45, 16 / 45 and 30 false criticals, and `ab41ec4` with 8 / 40, 16 / 40, 6 / 45, 11 / 45 and 34. So the rules between `05511a2` and
`9121503` changed no place of a cause here. Of the twelve faults by a setting one is named first, of the seven by tuning one, of the six by vibration three.

A setting that causes the fault is what the tool misses most on new flights: of the 107 such causes in the last eight batches it states nine first.

Of the second batch, 139172_0 had been among the unlabelled logs the thresholds were tried on.

## Results

The changelog notes how each change moved these numbers. CI checks this table against
`bench/results.json`, not against the code, so refresh both when a change moves the scores: run
`python -m bench.run --logs DIR --json bench/results.json` and then `python scripts/gen_docs.py`,
which renders this table from `bench/results.json`.

<!-- gen:results -->
Measured on ardupilot-mcp 1.0.0 (4c47a18).

| Scorable logs | Top-1 | Top-3 | Logs with a false critical | False criticals |
|---|---|---|---|---|
| 781 | 496 | 601 | 211 / 937 | 275 |

False criticals by check: `attitude` 130, `ekf` 54, `thrust_loss` 16, `events` 15, `vibration` 15, `motors` 12, `power` 9, `firmware` 7, `gps` 7, `integrity` 5, `rcin` 4, `compass` 1. 275 of the 275 start before the impact, so they reach the top of the report rather than the after-impact tail. In 164 of them the report itself names another finding as the cause.

Strict score: the finding that states the labelled cause itself is first on 507 of the 826 logs with a cause pattern and in the first three on 599.
<!-- /gen:results -->

# VG-encode

Spend It Right prototype and model workbench for the IIT Guwahati EnCode 2027
challenge.

The starting prototype was copied from
[vaibhavwarrior7/Spend-It-Right](https://github.com/vaibhavwarrior7/Spend-It-Right)
with the source owner's permission. The source repository is left unchanged.

## One-command run

From PowerShell, run `powershell -ExecutionPolicy Bypass -File .\run_auditor.ps1`.
If all three real competition CSVs are in `data\competition`, it runs the
competition checks, training, scoring, and review-sheet creation. If none are
there, it runs the clearly labeled synthetic demo. If only some are present, it
stops and lists the missing files.

## Local data

The challenge CSVs are intentionally not stored in Git. The `.gitignore` excludes
CSV files and the `data/` directory. The training and evaluation scripts need:

- `creators.csv`
- `posts.csv`
- `unseen_creators.csv`

Put these files in the ignored `data/` directory, or set
`SPEND_IT_RIGHT_DATA_DIR` to a local folder containing them. The scripts also
continue to support the original layout with the CSVs at the repository root.
To regenerate the unseen-creator split, also place `verified_seed_channels.csv`
in that folder; `validate_and_split.py` writes its generated split and summary
there so raw-data outputs do not replace tracked repository summaries.

PowerShell example:

```powershell
$env:SPEND_IT_RIGHT_DATA_DIR = 'C:\path\to\local\spend-it-right-data'
python src/train_campaign_auditor.py
```

The raw files should stay local and must not be committed. The frozen split,
random seed, and final-test rules in `DATA_NOTE.md` remain the source of truth.

## Reproducing model work

From the repository root, with the local data available:

```powershell
python src/audit_dataset.py
python src/train_campaign_auditor.py
python src/train_influencer_intel.py
python src/train_trend_scout.py
python src/evaluate_planner_tuning.py
```

The dataset audit checks identifiers, duplicate rows, dates, views, follower
counts, price bands, orphan posts, and the frozen time windows. It prints an
aggregate JSON report and never edits the input CSVs. Any hard issue stops the
run with a nonzero exit code. Warnings need review before the results are used.
To audit a data folder outside the repo, run
`python src/audit_dataset.py --data-dir C:\path\to\local\data`.

Campaign Auditor results are written to `results/campaign_auditor_tuning.json`.
The evaluation uses seen creators and pre-final-test history; do not tune on the
locked final test set.

See [MODEL_EVIDENCE.md](MODEL_EVIDENCE.md) for the current baselines, evaluation
limits, and the next steps for a defensible final evaluation.

## Local streaming auditor

The trainable review model is implemented in `src/stream_auditor.py`. It learns
from seen creators in the frozen training period, using clean histories plus
controlled spike, posting-gap, and topic-swap examples. Train it locally, then
score once or watch an append-updated `posts.csv`:

```powershell
python src/stream_auditor.py train
python src/stream_auditor.py once
python src/stream_auditor.py watch --interval 10
```

The fitted model and `stream_audit_latest.csv` are written under ignored
`data/`. The output gives a review-priority score and the component signals;
flags are for human review and do not establish fraud. By default, development
scoring leaves out unseen creators and posts dated 2026-09-28 or later to keep
the locked final-test data out of review. For a final evaluation or live
monitoring, use `--include-locked`. A collector or other process must append new
rows with `creator_id, video_id, title, date, views` for new information to
arrive.

## Competition data workflow

To copy competition CSVs from a local source folder, compare them with the
frozen snapshot, train the local model, score the development set, and create a
manual review sheet, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_competition.ps1 -SourceDir "C:\folder\with\the\csvs"
```

Omit `-SourceDir` if the three CSVs are already in `data\competition`. The
snapshot check compares creator/post counts, time-window counts, and the unseen
creator list with `DATA_NOTE.md`. The review sheet is saved as
`data\competition\review_log.csv`; fill `evidence_checked`, `assessment`, and
`reason` after checking each creator. Existing review sheets are preserved.

To create a **synthetic demo only** and exercise the full workflow without
competition data:

```powershell
python src/create_demo_data.py
python src/audit_dataset.py --data-dir data/demo
python src/stream_auditor.py train --data-dir data/demo
python src/stream_auditor.py once --data-dir data/demo
```

`data/demo/DATASET_README.txt` marks the generated rows as synthetic. Demo
training validates the code path and is not evidence about real creators.

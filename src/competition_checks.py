"""Check the local competition files and start a manual review sheet.

Usage: python src/competition_checks.py {snapshot,review} --data-dir data/competition
"""
import argparse
import os
import re
import sys

import pandas as pd

from features import FINAL_TEST_END_INCL, TRAIN_END_EXCL, TUNING_END_EXCL

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check_snapshot(data_dir):
    """Compare the CSVs with the frozen figures recorded in DATA_NOTE.md."""
    creators = pd.read_csv(os.path.join(data_dir, "creators.csv"))
    posts = pd.read_csv(os.path.join(data_dir, "posts.csv"))
    unseen = pd.read_csv(os.path.join(data_dir, "unseen_creators.csv"))
    with open(os.path.join(REPO_ROOT, "DATA_NOTE.md"), encoding="utf-8") as f:
        frozen = set(re.findall(r"\|\s*\d+\s*\|\s*`(UC[\w-]+)`", f.read()))
    dates = pd.to_datetime(posts["date"], utc=True)
    checks = {
        "creators": (len(creators), 500),
        "posts": (len(posts), 89423),
        "train posts": (int((dates < TRAIN_END_EXCL).sum()), 47024),
        "tuning posts": (int(((dates >= TRAIN_END_EXCL) & (dates < TUNING_END_EXCL)).sum()), 11391),
        "final-test posts": (int(((dates >= TUNING_END_EXCL) & (dates <= FINAL_TEST_END_INCL)).sum()), 16573),
        "buffer posts": (int((dates > FINAL_TEST_END_INCL).sum()), 14435),
    }
    ok = True
    for name, (got, want) in checks.items():
        print(f"{name}: {got} (expected {want})")
        ok = ok and got == want
    ids = set(unseen["creator_id"].astype(str).str.strip())
    print(f"unseen IDs: {len(ids)}, matching DATA_NOTE: {len(ids & frozen)} of {len(frozen)}")
    if not ok or ids != frozen:
        print("Data does not match the frozen snapshot.", file=sys.stderr)
        return 1
    return 0


def start_review(data_dir, top=25, sample=15):
    """Write top-priority rows plus a random low-priority sample for labelling."""
    out = os.path.join(data_dir, "review_log.csv")
    if os.path.exists(out):
        print("Kept existing " + out)
        return 0
    scores = pd.read_csv(os.path.join(data_dir, "stream_audit_latest.csv"))
    head = scores.head(top).assign(selected_as="top_priority")
    lower = scores.iloc[max(top, len(scores) // 2):]
    low = lower.sample(min(sample, len(lower)), random_state=42).assign(selected_as="random_low_priority")
    rows = pd.concat([head, low])[[
        "creator_id", "selected_as", "review_priority", "history_posts_scored",
        "spike_signal", "gap_signal", "topic_drift_signal",
    ]]
    for column in ("evidence_checked", "assessment", "reason"):
        rows[column] = ""
    rows.to_csv(out, index=False)
    print(f"Created {out} with {len(rows)} rows")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "review"))
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()
    action = check_snapshot if args.action == "snapshot" else start_review
    return action(args.data_dir)


if __name__ == "__main__":
    raise SystemExit(main())

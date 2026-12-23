"""Run non-destructive readiness checks on a local Spend It Right dataset.

The report contains aggregate counts only. It never writes or modifies source CSVs.
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import pandas as pd

from features import FINAL_TEST_END_INCL, TUNING_END_EXCL, TRAIN_END_EXCL

REQUIRED_CREATOR_COLUMNS = {"creator_id", "followers", "band"}
REQUIRED_POST_COLUMNS = {"creator_id", "video_id", "title", "date", "views"}
VALID_BANDS = {"under_10k", "10k_50k", "50k_250k", "250k_1m", "1m_plus"}


def _missing_columns(frame, required):
    return sorted(required - set(frame.columns))


def _file_fingerprint(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"bytes": os.path.getsize(path), "sha256": digest.hexdigest()}


def audit_dataset(data_dir):
    creator_path = os.path.join(data_dir, "creators.csv")
    post_path = os.path.join(data_dir, "posts.csv")
    missing_files = [p for p in (creator_path, post_path) if not os.path.isfile(p)]
    if missing_files:
        raise FileNotFoundError("Missing required CSV(s): " + ", ".join(missing_files))

    creators = pd.read_csv(creator_path)
    posts = pd.read_csv(post_path)
    creator_missing = _missing_columns(creators, REQUIRED_CREATOR_COLUMNS)
    post_missing = _missing_columns(posts, REQUIRED_POST_COLUMNS)
    if creator_missing or post_missing:
        details = []
        if creator_missing:
            details.append("creators.csv missing " + ", ".join(creator_missing))
        if post_missing:
            details.append("posts.csv missing " + ", ".join(post_missing))
        raise ValueError("; ".join(details))

    issues = []
    warnings = []
    creators["creator_id"] = creators["creator_id"].astype("string").str.strip()
    posts["creator_id"] = posts["creator_id"].astype("string").str.strip()
    creators["band"] = creators["band"].astype("string").str.strip()
    posts["date_parsed"] = pd.to_datetime(posts["date"], errors="coerce", utc=True)
    posts["views_numeric"] = pd.to_numeric(posts["views"], errors="coerce")
    creators["followers_numeric"] = pd.to_numeric(creators["followers"], errors="coerce")

    if creators["creator_id"].isna().any() or (creators["creator_id"] == "").any():
        issues.append("creators.csv contains blank creator_id values")
    if posts["creator_id"].isna().any() or (posts["creator_id"] == "").any():
        issues.append("posts.csv contains blank creator_id values")
    duplicate_creators = int(creators["creator_id"].duplicated().sum())
    duplicate_posts = int(posts.duplicated(["creator_id", "video_id"]).sum())
    if duplicate_creators:
        issues.append(f"creators.csv has {duplicate_creators} duplicate creator_id row(s)")
    if duplicate_posts:
        issues.append(f"posts.csv has {duplicate_posts} duplicate creator_id/video_id row(s)")

    invalid_dates = int(posts["date_parsed"].isna().sum())
    invalid_views = int(posts["views_numeric"].isna().sum())
    negative_views = int((posts["views_numeric"] < 0).sum())
    invalid_followers = int(creators["followers_numeric"].isna().sum())
    negative_followers = int((creators["followers_numeric"] < 0).sum())
    if invalid_dates:
        issues.append(f"posts.csv has {invalid_dates} missing or unparseable date value(s)")
    if invalid_views:
        issues.append(f"posts.csv has {invalid_views} missing or non-numeric views value(s)")
    if negative_views:
        issues.append(f"posts.csv has {negative_views} negative views value(s)")
    if invalid_followers or negative_followers:
        issues.append(
            f"creators.csv has {invalid_followers} missing/non-numeric and "
            f"{negative_followers} negative follower value(s)"
        )

    unknown_bands = sorted(set(creators["band"].dropna()) - VALID_BANDS)
    if unknown_bands:
        issues.append("Unknown creator band(s): " + ", ".join(unknown_bands))
    orphan_ids = sorted(set(posts["creator_id"].dropna()) - set(creators["creator_id"].dropna()))
    if orphan_ids:
        issues.append(f"posts.csv references {len(orphan_ids)} creator_id value(s) absent from creators.csv")

    valid_posts = posts[posts["date_parsed"].notna()].copy()
    valid_posts["split"] = "post_cutoff_buffer"
    dates = valid_posts["date_parsed"]
    valid_posts.loc[dates < TRAIN_END_EXCL, "split"] = "train"
    valid_posts.loc[(dates >= TRAIN_END_EXCL) & (dates < TUNING_END_EXCL), "split"] = "tuning"
    valid_posts.loc[(dates >= TUNING_END_EXCL) & (dates <= FINAL_TEST_END_INCL), "split"] = "final_test"

    counts = valid_posts["split"].value_counts().to_dict()
    post_counts = valid_posts.groupby("creator_id").size()
    if len(creators) != 500:
        warnings.append(f"Expected 500 challenge creators; found {len(creators)}")
    if len(valid_posts) == 0:
        issues.append("No posts have valid dates")
    if "final_test" not in counts or counts.get("final_test", 0) == 0:
        warnings.append("No dated posts fall in the frozen final-test window")
    if valid_posts["date_parsed"].max() > FINAL_TEST_END_INCL:
        warnings.append("Posts exist after the final-test cutoff; these belong to the excluded buffer")
    if "followers" in posts.columns or any("follower" in c.lower() or "subscriber" in c.lower() for c in posts.columns):
        warnings.append("Post table contains follower/subscriber fields; do not pass these into model features")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_fingerprints": {
            "creators.csv": _file_fingerprint(creator_path),
            "posts.csv": _file_fingerprint(post_path),
        },
        "creators": {
            "rows": int(len(creators)),
            "unique_ids": int(creators["creator_id"].nunique()),
            "duplicate_id_rows": duplicate_creators,
            "band_counts": {str(k): int(v) for k, v in creators["band"].value_counts(dropna=False).items()},
        },
        "posts": {
            "rows": int(len(posts)),
            "duplicate_creator_video_rows": duplicate_posts,
            "invalid_dates": invalid_dates,
            "invalid_views": invalid_views,
            "negative_views": negative_views,
            "zero_views": int((posts["views_numeric"] == 0).sum()),
            "orphan_creator_ids": len(orphan_ids),
            "date_min_utc": None if valid_posts.empty else valid_posts["date_parsed"].min().isoformat(),
            "date_max_utc": None if valid_posts.empty else valid_posts["date_parsed"].max().isoformat(),
            "split_counts": {str(k): int(v) for k, v in counts.items()},
            "posts_per_creator_min": None if post_counts.empty else int(post_counts.min()),
            "posts_per_creator_median": None if post_counts.empty else float(post_counts.median()),
        },
        "model_safety": {
            "frozen_split_dates_utc": {
                "train_end_exclusive": TRAIN_END_EXCL.isoformat(),
                "tuning_end_exclusive": TUNING_END_EXCL.isoformat(),
                "final_test_end_inclusive": FINAL_TEST_END_INCL.isoformat(),
            },
            "follower_fields_allowed_as_model_inputs": False,
            "raw_data_is_written": False,
        },
        "issues": issues,
        "warnings": warnings,
        "ready_for_model_runs": not issues,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", help="Folder containing creators.csv and posts.csv (defaults to SPEND_IT_RIGHT_DATA_DIR, repo data/, or repo root)")
    parser.add_argument("--output", help="Optional JSON report path; defaults to stdout")
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(__file__))
    configured_dir = args.data_dir or os.environ.get("SPEND_IT_RIGHT_DATA_DIR")
    if configured_dir:
        data_dir = configured_dir
    else:
        data_dir = os.path.join(repo_root, "data")
        if not os.path.isdir(data_dir):
            data_dir = repo_root
    try:
        report = audit_dataset(data_dir)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        print(f"Dataset audit could not run: {exc}", file=sys.stderr)
        return 2

    rendered = json.dumps(report, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(rendered + "\n")
    print(rendered)
    return 0 if report["ready_for_model_runs"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

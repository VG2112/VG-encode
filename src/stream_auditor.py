"""Train and run a local, append-aware ML auditor for creator post histories.

The classifier learns to recognize controlled spike, history-gap, and topic-swap
examples against ordinary histories. Its output is a review-priority score, not
a fraud verdict. Training data and model files stay in the ignored local data/.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, vstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer

from features import RANDOM_SEED, TRAIN_END_EXCL, TUNING_END_EXCL, load_data, resolve_data_dir
from train_campaign_auditor import (
    alter_gap_third,
    alter_spike_5x,
    alter_topic_swap,
    gap_score_v3,
    spike_score_v3,
    topic_drift_score_v3,
)

FEATURE_NAMES = [
    "log_history_count", "median_log_views", "view_mad", "zero_view_rate",
    "log_median_gap_days", "largest_gap_fraction", "spike_signal",
    "gap_signal", "topic_drift_signal",
]
MIN_HISTORY = 30
SHORT_CLEAN_SAMPLES = 2
DEFAULT_MODEL_NAME = "stream_auditor.joblib"
DEFAULT_OUTPUT_NAME = "stream_audit_latest.csv"


def history_features(history, word_vec, char_vec):
    """Extract stable per-creator features from one chronological history."""
    g = history.sort_values(["date_dt", "video_id"]).tail(100).reset_index(drop=True)
    if len(g) < MIN_HISTORY:
        return None
    dates = g["date_dt"].astype("int64").to_numpy()
    days = (dates - dates[0]) / 86400e9
    views = pd.to_numeric(g["views"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(views).all() or (views < 0).any():
        return None
    log_views = np.log1p(views)
    gaps = np.diff(days)
    span = float(days[-1] - days[0])
    titles = g["title"].fillna("").astype(str).tolist()
    return np.asarray([
        np.log1p(len(g)),
        float(np.median(log_views)),
        float(np.median(np.abs(log_views - np.median(log_views)))),
        float(np.mean(views == 0)),
        float(np.log1p(np.median(gaps))) if len(gaps) else 0.0,
        float(np.max(gaps) / span) if len(gaps) and span > 0 else 0.0,
        spike_score_v3(views, days),
        gap_score_v3(days),
        topic_drift_score_v3(titles, word_vec, char_vec),
    ], dtype=float)


def fit_stream_model(data_dir, model_path=None):
    """Train and creator-holdout-check on train-period clean and injected histories."""
    _, posts, _ = load_data(data_dir=data_dir)
    train_posts = posts[(posts["split"] == "train") & (~posts["is_unseen"])].copy()
    train_posts = train_posts.sort_values(["creator_id", "date_dt", "video_id"])
    histories = {
        str(cid): g.reset_index(drop=True)
        for cid, g in train_posts.groupby("creator_id", sort=False)
        if len(g) >= MIN_HISTORY
    }
    if len(histories) < 20:
        raise ValueError(f"Need at least 20 seen creators with {MIN_HISTORY}+ training posts; found {len(histories)}")

    word_vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, min_df=2, sublinear_tf=True)
    all_titles = train_posts["title"].fillna("").astype(str)
    word_vec.fit(all_titles)
    char_vec.fit(all_titles)

    # Topic-swap donors and centroids are learned from training creators only.
    eligible = {cid: g.tail(100).copy() for cid, g in histories.items()}
    centroid_text = [" ".join(eligible[cid]["title"].fillna("").astype(str)) for cid in eligible]
    centroid_mat = vstack([
        hstack([word_vec.transform([doc]), char_vec.transform([doc])], format="csr")
        for doc in centroid_text
    ])
    centroid_by_id = {cid: centroid_mat[i:i + 1] for i, cid in enumerate(eligible)}

    rows, labels, groups = [], [], []
    rng = np.random.default_rng(RANDOM_SEED + 700)
    short_rng = np.random.default_rng(RANDOM_SEED + 701)
    for cid, g in eligible.items():
        clean = history_features(g, word_vec, char_vec)
        if clean is None:
            continue
        rows.append(clean)
        labels.append(0)
        groups.append(cid)
        # Include clean shorter windows so normal history length changes are not
        # automatically interpreted as anomaly evidence during live scoring.
        for _ in range(SHORT_CLEAN_SAMPLES):
            size = int(short_rng.integers(MIN_HISTORY, len(g) + 1))
            start = int(short_rng.integers(0, len(g) - size + 1))
            short_features = history_features(g.iloc[start:start + size], word_vec, char_vec)
            if short_features is not None:
                rows.append(short_features)
                labels.append(0)
                groups.append(cid)
        for transform in (alter_spike_5x, alter_gap_third):
            altered, ok = transform(g, rng)
            if ok:
                features = history_features(altered, word_vec, char_vec)
                if features is not None:
                    rows.append(features)
                    labels.append(1)
                    groups.append(cid)
        altered, ok = alter_topic_swap(g, eligible, centroid_by_id, cid, rng)
        if ok:
            features = history_features(altered, word_vec, char_vec)
            if features is not None:
                rows.append(features)
                labels.append(1)
                groups.append(cid)

    X = np.vstack(rows)
    y = np.asarray(labels, dtype=int)
    group_ids = np.asarray(groups)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    train_idx, hold_idx = next(splitter.split(X, y, groups=group_ids))
    model = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X[train_idx], y[train_idx])
    hold_pred = model.predict(X[hold_idx])
    hold_report = classification_report(
        y[hold_idx], hold_pred, output_dict=True, zero_division=0
    )
    bundle = {
        "model": model,
        "word_vec": word_vec,
        "char_vec": char_vec,
        "feature_names": FEATURE_NAMES,
        "min_history": MIN_HISTORY,
        "training_protocol": "Synthetic spike/gap/topic-swap labels plus clean short windows; seen TRAIN creators only; creator-group holdout.",
        "train_creator_count": int(len(set(group_ids[train_idx]))),
        "holdout_creator_count": int(len(set(group_ids[hold_idx]))),
        "sample_count": int(len(y)),
        "holdout_report": hold_report,
        "frozen_train_end_exclusive_utc": TRAIN_END_EXCL.isoformat(),
    }
    if model_path is None:
        model_path = os.path.join(data_dir, DEFAULT_MODEL_NAME)
    os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
    joblib.dump(bundle, model_path)

    output = {
        "model_path": os.path.abspath(model_path),
        "training_protocol": bundle["training_protocol"],
        "training_creators": bundle["train_creator_count"],
        "holdout_creators": bundle["holdout_creator_count"],
        "training_samples": bundle["sample_count"],
        "synthetic_creator_holdout_metrics": hold_report,
        "note": "Synthetic benchmark metrics do not establish real-world fraud-detection accuracy.",
    }
    return output


def score_file(data_path, model_path, output_path, data_dir, include_locked=False):
    """Score local histories, excluding unseen/final-test data by default."""
    bundle = joblib.load(model_path)
    posts = pd.read_csv(data_path)
    required = {"creator_id", "video_id", "title", "date", "views"}
    missing = sorted(required - set(posts.columns))
    if missing:
        raise ValueError("Input CSV is missing columns: " + ", ".join(missing))
    posts["creator_id"] = posts["creator_id"].astype(str)
    posts["date_dt"] = pd.to_datetime(posts["date"], errors="coerce", utc=True)
    posts["title"] = posts["title"].fillna("").astype(str)
    posts["views"] = pd.to_numeric(posts["views"], errors="coerce")
    posts = posts.dropna(subset=["date_dt", "views"])
    if not include_locked:
        unseen = pd.read_csv(os.path.join(data_dir, "unseen_creators.csv"))
        unseen_ids = set(unseen["creator_id"].astype(str).str.strip())
        posts = posts[(posts["date_dt"] < TUNING_END_EXCL)
                      & ~posts["creator_id"].str.strip().isin(unseen_ids)]
    scored, vectors = [], []
    for cid, history in posts.groupby("creator_id", sort=False):
        feature = history_features(history, bundle["word_vec"], bundle["char_vec"])
        if feature is None:
            continue
        vectors.append(feature)
        scored.append({
            "creator_id": cid,
            "latest_post_utc": history["date_dt"].max().isoformat(),
            "history_posts_scored": min(len(history), 100),
            "review_priority": 0.0,
            "spike_signal": round(float(feature[6]), 4),
            "gap_signal": round(float(feature[7]), 4),
            "topic_drift_signal": round(float(feature[8]), 4),
            "audit_status": "monitor",
        })
    if vectors:
        probs = bundle["model"].predict_proba(np.vstack(vectors))
        anomaly_col = list(bundle["model"].classes_).index(1)
        for row, probability in zip(scored, probs[:, anomaly_col]):
            row["review_priority"] = round(float(probability), 4)
            row["audit_status"] = "needs_review" if probability >= 0.65 else "monitor"
    result = pd.DataFrame(scored)
    if not result.empty:
        result = result.sort_values("review_priority", ascending=False)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    result.to_csv(output_path, index=False)
    return {"scored_creators": int(len(result)), "flagged": int((result["audit_status"] == "needs_review").sum()) if len(result) else 0,
            "output_path": os.path.abspath(output_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "watch", "once"))
    parser.add_argument("--data-dir", help="Local dataset directory; defaults to the configured data folder")
    parser.add_argument("--posts", help="Append-updated CSV to score; defaults to DATA_DIR/posts.csv")
    parser.add_argument("--model", help="Model output/input path; defaults to DATA_DIR/stream_auditor.joblib")
    parser.add_argument("--output", help="Audit output CSV; defaults to DATA_DIR/stream_audit_latest.csv")
    parser.add_argument("--interval", type=float, default=10.0, help="Seconds between local CSV change checks")
    parser.add_argument("--include-locked", action="store_true",
                        help="Include unseen creators and post-cutoff data; use for final evaluation or live monitoring")
    args = parser.parse_args()
    repo_root = os.path.dirname(os.path.dirname(__file__))
    data_dir = args.data_dir or resolve_data_dir(repo_root)
    model_path = args.model or os.path.join(data_dir, DEFAULT_MODEL_NAME)
    posts_path = args.posts or os.path.join(data_dir, "posts.csv")
    output_path = args.output or os.path.join(data_dir, DEFAULT_OUTPUT_NAME)

    if args.action == "train":
        print(json.dumps(fit_stream_model(data_dir, model_path), indent=2))
        return 0
    if not os.path.isfile(model_path):
        print(f"Model not found: {model_path}. Train it first with: python src/stream_auditor.py train", file=sys.stderr)
        return 2
    if args.action == "once":
        print(json.dumps(score_file(posts_path, model_path, output_path, data_dir, args.include_locked), indent=2))
        return 0

    print(f"Watching {posts_path} every {args.interval:g}s; Ctrl+C stops the local watcher.")
    last_state = None
    while True:
        try:
            stat = os.stat(posts_path)
            state = (stat.st_size, stat.st_mtime_ns)
            if state != last_state:
                summary = score_file(posts_path, model_path, output_path, data_dir, args.include_locked)
                print(f"{datetime.now(timezone.utc).isoformat()} {json.dumps(summary)}", flush=True)
                last_state = state
            time.sleep(max(1.0, args.interval))
        except KeyboardInterrupt:
            return 0
        except FileNotFoundError as exc:
            print(f"Waiting for local posts CSV: {exc}", file=sys.stderr, flush=True)
            time.sleep(max(1.0, args.interval))
        except Exception as exc:
            print(f"Audit pass failed; will retry: {exc}", file=sys.stderr, flush=True)
            time.sleep(max(1.0, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())

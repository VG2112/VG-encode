"""Create a clearly synthetic local dataset for auditor workflow demos only."""
import argparse
import os

import numpy as np
import pandas as pd

SEED = 42
TOPICS = [
    ("gaming", ["ranked match", "new update", "beginner guide", "live highlights", "settings test"]),
    ("technology", ["device review", "setup guide", "battery test", "camera sample", "first look"]),
    ("education", ["lesson explained", "practice questions", "exam strategy", "concept basics", "study plan"]),
    ("cooking", ["quick recipe", "kitchen test", "weeknight meal", "ingredient guide", "taste review"]),
    ("travel", ["city guide", "weekend trip", "budget route", "local food", "travel tips"]),
    ("fitness", ["form guide", "weekly workout", "mobility routine", "training notes", "recovery tips"]),
]


def band_for_followers(n):
    if n < 10_000:
        return "under_10k"
    if n < 50_000:
        return "10k_50k"
    if n < 250_000:
        return "50k_250k"
    if n < 1_000_000:
        return "250k_1m"
    return "1m_plus"


def generate(output_dir, creators_n=100, posts_each=80):
    if creators_n < 30 or posts_each < 40:
        raise ValueError("Demo data requires at least 30 creators and 40 posts each")
    rng = np.random.default_rng(SEED)
    os.makedirs(output_dir, exist_ok=True)
    creator_rows, post_rows = [], []
    topic_indexes = rng.integers(0, len(TOPICS), size=creators_n)
    unseen_ids = set(rng.choice(np.arange(creators_n), size=max(1, round(0.1 * creators_n)), replace=False).tolist())

    for creator_index in range(creators_n):
        creator_id = f"DEMO_CHANNEL_{creator_index:04d}"
        topic, templates = TOPICS[int(topic_indexes[creator_index])]
        followers = int(10 ** rng.uniform(3.0, 6.4))
        creator_rows.append({
            "creator_id": creator_id,
            "name": f"Synthetic {topic.title()} Channel {creator_index:03d}",
            "followers": followers,
            "band": band_for_followers(followers),
            "collected_at": "2026-12-23T12:00:00Z",
            "demo_only": True,
        })

        # Repeated subject vocabulary yields realistic within-creator text baselines.
        start = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=int(rng.integers(0, 45)))
        cadence = float(rng.uniform(5.0, 6.0))
        creator_level = float(rng.normal(10.2, 1.1))
        for post_index in range(posts_each):
            day = int(round(post_index * cadence + rng.normal(0, 1.0)))
            date = start + pd.Timedelta(days=max(0, day))
            title = f"{topic.title()} {templates[post_index % len(templates)]} #{post_index % 7}"
            log_views = creator_level + float(rng.normal(0, 0.30)) + 0.002 * post_index
            views = max(0, int(rng.lognormal(log_views, 0.15)))
            post_rows.append({
                "creator_id": creator_id,
                "video_id": f"DEMO_VIDEO_{creator_index:04d}_{post_index:04d}",
                "title": title,
                "date": date.isoformat().replace("+00:00", "Z"),
                "views": views,
            })

    creators = pd.DataFrame(creator_rows)
    posts = pd.DataFrame(post_rows)
    unseen = creators.iloc[sorted(unseen_ids)][["creator_id", "name", "followers", "band"]]
    creators.to_csv(os.path.join(output_dir, "creators.csv"), index=False)
    posts.to_csv(os.path.join(output_dir, "posts.csv"), index=False)
    unseen.to_csv(os.path.join(output_dir, "unseen_creators.csv"), index=False)
    with open(os.path.join(output_dir, "DATASET_README.txt"), "w", encoding="utf-8") as f:
        f.write(
            "SYNTHETIC DEMO DATA ONLY. These rows were generated for software workflow testing.\n"
            "They are not collected from YouTube, are not competition data, and contain no real audit labels.\n"
            f"Seed: {SEED}. Creators: {creators_n}. Posts per creator: {posts_each}.\n"
        )
    return {"output_dir": os.path.abspath(output_dir), "creators": creators_n, "posts": len(posts), "unseen": len(unseen)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "demo"))
    parser.add_argument("--creators", type=int, default=100)
    parser.add_argument("--posts-each", type=int, default=80)
    args = parser.parse_args()
    print(generate(args.output_dir, args.creators, args.posts_each))


if __name__ == "__main__":
    main()

# Model evidence and evaluation plan

This page records what the repository's current saved results support. These
figures are historical results from the dataset used by the prototype; they are
not a claim that the current local data has been rerun. The private challenge
CSVs are intentionally absent from Git, so reproduce the numbers on the local
copy before presenting them as current.

## What is in the prototype

| Component | Output | Current evaluation evidence |
| --- | --- | --- |
| Influencer Intel | Predicted log change from the creator's usual result, expected views, and a low/high range | Seen-creator, time-based tuning comparison against a zero log-ratio baseline |
| Campaign Auditor | Spike, posting-gap, and title-topic drift signals with a risk tier and reasons | Synthetic anomaly injection on seen creators, ranked within 50-creator draws |
| Trend Scout | Ranked topics with predicted near-term growth | Time-based topic ranking evaluation |
| Spending planner | Budget allocation under the prototype's rate card and hard limits | Five weekly tuning-date replay plus baselines and agent ablations |
| Local stream auditor | Review-priority probability plus spike, gap, and title-drift signals | Creator-held-out synthetic anomaly benchmark; requires local training to create the fitted model |

## Saved baseline evidence

The checked-in Campaign Auditor report records a mean of **5.10 of 10** injected
anomalous creators in the top 10, compared with **1.90 of 10** for the jump
baseline. By injected anomaly type, the auditor records 0.70/3 spikes, 2.35/3
posting gaps, and 2.05/4 topic swaps. This indicates that spike detection is the
largest visible weakness in this benchmark. These are synthetic anomaly
results, not measured real-world fraud detection performance.

The checked-in Influencer Intel report records tuning MAE of **0.9417** for
HistGradientBoosting and **0.9808** for the usual-result baseline in log-ratio
units. The creator-bootstrap interval for the MAE improvement is **0.0291 to
0.0491**. Its raw nominal 80% prediction interval covered **77.94%** of tuning
rows and averaged **2.8162** log-ratio units wide, versus 80.76% coverage and
3.1854 width for the broad baseline interval. This is useful initial evidence,
but interval calibration should be evaluated on held-out creators or a later
time block before claiming reliable coverage for new channels.

The planner report is intended to compare the full planner to the most-followed
baseline, planner-only baseline, and one-agent-at-a-time ablations across five
tuning dates. Its results must be checked against realized future views and
constraint compliance. The currently saved tuning replay totals 74,965,953
realized views for the full system versus 90,451,409 for planner-only and
95,234,120 with Influencer Intel removed. That is a clear signal to investigate
the Influencer Intel integration and score weighting before treating the full
system as an improvement. The same report records 84,818,791 views with
Campaign Auditor removed and 75,719,576 with Trend Scout removed. These totals
are comparisons on five dates, not proof of general performance. More views
alone do not prove sponsorship conversions, brand safety, or campaign
profitability.

Trend Scout's saved report averages **3.4 of 10** selected topics in the true
fastest-growing 20%, versus 2.8 for the last-month baseline and 2.07 for random
selection. The margin is promising but based on five tuning dates.

## Evaluation rules to keep

1. Run `python src/audit_dataset.py` before training. Resolve every hard issue
   and document warnings.
2. Keep the frozen creator split and date cutoffs in `src/features.py` and
   `DATA_NOTE.md`. Do not use final-test outcomes to select features, thresholds,
   model settings, or planner weights.
3. Fit feature transformations and models on training data only. Use tuning for
   model selection and report grouped uncertainty where creators contribute
   repeated posts.
4. Run final-test evaluation once after model choices are frozen. Save the
   script revision, dataset fingerprint, configuration, metrics, and timestamp
   alongside the result. Do not overwrite tuning metrics with final-test values.
5. Report slices and failure cases alongside averages: follower band, topic,
   history length, prediction-range coverage, and anomaly type. Include sample
   counts so small groups are visible.
6. For the Campaign Auditor, add human-reviewed real cases before describing a
   risk tier as fraud. The present injections model unusual history patterns;
   they do not establish intent or policy violations.
7. For the planner, report budget usage, number of creators, per-creator share,
   posts per creator, and the selected score components with each plan.

## Next experiment priorities

1. Re-run all tuning baselines from the private data and inspect the Campaign
   Auditor's low spike recall. Compare spike thresholds and sustained-burst
   features on the existing synthetic protocol, keeping the same seed and
   reporting per-type recall and false-positive count.
2. Calibrate Influencer Intel's low/high range using a calibration procedure
   fitted without final-test labels. Report coverage and interval width overall
   and for unseen creators after the one-time final evaluation.
3. Validate planner choices against every baseline and ablation on the same
   dates and briefs. Include hard-constraint checks; don't tune the planner only
   to maximize raw views.
4. Review false positives and missed anomalies with a human reviewer, then
   record adjudicated outcomes before training or tuning a supervised auditor.

## Local stream auditor

`src/stream_auditor.py` adds a Python Random Forest classifier for local review
queues. It creates training examples from seen creators in the frozen training
period, then injects controlled 5x view bursts, deleted posting stretches, and
last-five-title swaps. A creator-group holdout keeps examples from the same
creator together. Run `python src/stream_auditor.py train` to fit the local
artifact; `once` scores the latest CSV and `watch` polls it for updates.

The model's training labels mean “one of these injected patterns” versus
“unmodified sampled history.” They do not mean fraud. Its probability is a
review-priority score from a synthetic training design, not a calibrated fraud
probability. Actual user-facing fraud claims require reviewed real cases and
evaluation on those labels. The fitted model and row-level output stay under
the ignored local `data/` directory.

`src/create_demo_data.py` can produce 100 synthetic creators and 8,000 synthetic
posts under `data/demo/` to verify the end-to-end code path. The checked-out
workspace currently has a model fitted to those demo rows; it is excluded from
Git along with the demo CSVs and must be replaced by a fit on the competition
data before being used for project decisions.

## Data handling

Keep `creators.csv`, `posts.csv`, `unseen_creators.csv`, and generated per-row
predictions local. The dataset audit report is aggregate-only. Avoid committing
API keys, raw creator data, or row-level evidence to the public-facing history.

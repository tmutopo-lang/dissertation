# Iteration 2: design, fixed before evaluation

Written on 30 November 2026, before drift set 2 was collected and before any
iteration-2 model was trained. Nothing below may be changed after drift set 2
is scored; any later change is reported as a departure.

## Why a second iteration

Iteration 1 (Chapter 5) showed that:

1. At the threshold calibrated to validation FPR <= 3%, every system exceeded
   3% on the test partition or on drift set 1. The calibrated threshold spent
   the whole FPR budget on validation data and left no margin for drift.
2. The same hybrid at a fixed threshold of 0.5 kept FPR at 1.65% (test) and
   2.40% (drift set 1), which suggests that a more conservative operating point
   transfers better to newer data.
3. Removing the six temporal features lowered test FPR significantly
   (-0.60 pp [-0.86, -0.34]), which suggests that they encode crawl-time
   conditions that drift.

## The two changes

1. **Threshold rule with a safety margin.** The threshold is the lowest score
   at which the validation FPR is at most **1.5%** (half the 3% budget),
   instead of 3%.
2. **No temporal features.** The six temporal features (dt_prev, t_elapsed,
   position, is_first, is_last, chain_len) are set to zero, as in the
   iteration-1 ablation.

Everything else is unchanged: the tuned hyperparameters of iteration 1
(64 units, 2 layers, 8 heads, dropout 0.23, learning rate 0.00012, batch 128,
head 128-64), class weighting, early stopping, the corpus and the split.
There is no new search. Seeds 42, 43 and 44.

## Systems compared

- **Iteration 2:** hybrid without temporal features, threshold at val FPR <= 1.5%.
- **Iteration 1 at the new rule:** the saved iteration-1 hybrid, re-thresholded
  at val FPR <= 1.5% (separates the effect of the threshold from the features).
- **Iteration 1 as published:** threshold at val FPR <= 3%.
- **Every other system at the new rule:** the six architectures, the five
  re-implemented benchmark studies and the six conventional baselines,
  re-thresholded at val FPR <= 1.5%, so that the comparison stays like-for-like.
- The fixed-threshold-0.5 hybrid, for reference.

## Evaluation

- **Primary test set:** drift set 2, crawled from 1 December 2026, after this
  note was written, labelled by the same two-round VirusTotal rule, and scored
  once by every system.
- **Primary outcome:** FPR of iteration 2 on drift set 2, with a 95% bootstrap
  interval, against the 3% target. Success in point estimate: FPR < 3%.
  Strict success: upper bound of the 95% interval < 3%. Recall is reported
  alongside; a recall below 85% is reported as a material cost.
- **Secondary:** paired differences (bootstrap interval, McNemar exact test,
  Holm correction) between iteration 2 and every other system on drift set 2.
- Results on the original test partition and on drift set 1 are reported as
  well, but are labelled as data that informed this design.

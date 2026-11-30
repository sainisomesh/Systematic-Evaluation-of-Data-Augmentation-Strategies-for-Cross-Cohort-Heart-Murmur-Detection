"""Parity of the supplementary patient metrics and bootstrap against scikit-learn."""
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import screening_metrics as sm


def test_nominal_threshold_is_half_and_includes_ties():
    assert sm.THRESHOLD == 0.5
    y = np.array([1, 1, 0, 0])
    score = np.array([.5, .9, .5, .1])
    rows = sm.evaluate({"m": {"phase_1/triage/all": (y, score)}}, {})
    r = rows.iloc[0]
    assert (r.rule, r.threshold) == ("default_0.5", 0.5)
    assert (r.tp, r.fp, r.fn, r.tn) == (2, 1, 0, 1)


def test_bootstrap_matches_explicit_resamples():
    rng = np.random.default_rng(85)
    n = 70
    y = rng.integers(0, 2, size=n)
    score = np.round(rng.random(n), 1)
    call = score >= .6
    counts = sm.boot_counts(n, 30)
    counts[0] = 0
    counts[0, y == 1] = 1
    estimates = sm.metric_draws(y, score, call, counts)
    assert np.isnan(estimates[0]).all()
    for estimate, draw in zip(estimates[1:], counts[1:], strict=True):
        labels, scores, calls = [np.repeat(a, draw) for a in (y, score, call)]
        expected = [roc_auc_score(labels, scores), average_precision_score(labels, scores),
                    f1_score(labels, calls), recall_score(labels, calls),
                    recall_score(labels, calls, pos_label=0)]
        np.testing.assert_allclose(estimate, expected)


if __name__ == "__main__":
    test_nominal_threshold_is_half_and_includes_ties()
    test_bootstrap_matches_explicit_resamples()
    print("2 screening metric tests passed")

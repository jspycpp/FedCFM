"""Detection error curves and equal error rate."""

import numpy as np


def compute_det_curve(target_scores, nontarget_scores):
    target_scores = np.asarray(target_scores, dtype=np.float64)
    nontarget_scores = np.asarray(nontarget_scores, dtype=np.float64)
    if not target_scores.size or not nontarget_scores.size:
        raise ValueError("EER needs both bonafide and spoof scores")
    all_scores = np.concatenate((target_scores, nontarget_scores))
    if not np.isfinite(all_scores).all():
        raise ValueError("Non-finite evaluation scores")
    labels = np.concatenate(
        (np.ones(target_scores.size), np.zeros(nontarget_scores.size))
    )
    indices = np.argsort(all_scores, kind="mergesort")
    labels = labels[indices]
    target_sums = np.cumsum(labels)
    nontarget_sums = nontarget_scores.size - (
        np.arange(1, all_scores.size + 1) - target_sums
    )
    frr = np.concatenate(([0.0], target_sums / target_scores.size))
    far = np.concatenate(([1.0], nontarget_sums / nontarget_scores.size))
    thresholds = np.concatenate(([all_scores[indices[0]] - 0.001], all_scores[indices]))
    return frr, far, thresholds


def compute_eer(target_scores, nontarget_scores):
    frr, far, thresholds = compute_det_curve(target_scores, nontarget_scores)
    index = np.argmin(np.abs(frr - far))
    return float(np.mean((frr[index], far[index]))), float(thresholds[index])

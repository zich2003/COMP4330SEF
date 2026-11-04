from __future__ import annotations

import warnings
from typing import Callable, Dict, List, Optional

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _per_task_metric(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    metric_name: str,
    task_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Calculate metrics per task, automatically skipping invalid tasks.

    If a task has insufficient valid samples or only a single class (all 0s or all 1s),
    sklearn cannot compute the metric. In this case, it is recorded as ``np.nan`` with a warning.

    Args:
        y_pred: ``[N, num_tasks]`` predicted scores (probabilities or logits).
        y_true: ``[N, num_tasks]`` true labels, may contain NaN.
        metric_fn: sklearn metric function accepting ``(y_true, y_pred)``.
        metric_name: Name of the metric used for warning messages.
        task_names: List of task names; if ``None``, automatically named ``Task_00``...

    Returns:
        ``{task_name: score}``, with uncomputable tasks set to ``np.nan``.
    """
    if y_true.ndim != 2:
        raise ValueError(
            f"y_true must be a 2D matrix of shape [N, num_tasks], got {y_true.shape}"
        )
    if y_pred.shape != y_true.shape:
        raise ValueError(
            f"y_pred and y_true shape mismatch: {y_pred.shape} vs {y_true.shape}"
        )

    num_tasks = y_true.shape[1]
    names = (
        [f"Task_{i:02d}" for i in range(num_tasks)]
        if task_names is None
        else list(task_names)
    )
    if len(names) != num_tasks:
        raise ValueError(
            f"Length of task_names ({len(names)}) does not match the number of tasks ({num_tasks})"
        )

    task_scores: Dict[str, float] = {}

    for task_index in range(num_tasks):
        column_true = y_true[:, task_index]
        column_pred = y_pred[:, task_index]

        mask = (~np.isnan(column_true)) & (column_true != -1)
        
        valid_true = column_true[mask]
        valid_pred = column_pred[mask]

        unique_classes = np.unique(valid_true)
        
        if len(valid_true) > 0 and len(unique_classes) == 2 and set(unique_classes).issubset({0, 1}):
            task_scores[names[task_index]] = float(metric_fn(valid_true, valid_pred))
            
        else:
            warnings.warn(
                f"Task '{names[task_index]}' skipped {metric_name} calculation: "
                f"Insufficient valid samples, single class, or contains -1/uncertain labels "
                f"(Valid N={len(valid_true)}, "
                f"Unique classes={unique_classes}), recorded as NaN.",
                UserWarning,
                stacklevel=3,
            )
            task_scores[names[task_index]] = float("nan")
            
    return task_scores


def compute_multi_task_auc(
    logits: np.ndarray,
    targets: np.ndarray,
    task_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Calculate PR-AUC (Average Precision) for each task.

    For highly imbalanced datasets like Tox21, PR-AUC reflects actual performance
    better than ROC-AUC, thus used as the primary reporting metric.

    Args:
        logits: ``[N, num_tasks]`` predicted scores.
        targets: ``[N, num_tasks]`` true labels (may contain NaN).
        task_names: List of task names.

    Returns:
        ``{task_name: pr_auc}``, with uncomputable tasks set to ``np.nan``.
    """
    return _per_task_metric(
        logits, targets, average_precision_score, "PR-AUC", task_names
    )


def compute_multi_roc_task_auc(
    logits: np.ndarray,
    targets: np.ndarray,
    task_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Calculate ROC-AUC for each task.

    Args:
        logits: ``[N, num_tasks]`` predicted scores.
        targets: ``[N, num_tasks]`` true labels (may contain NaN).
        task_names: List of task names.

    Returns:
        ``{task_name: roc_auc}``, with uncomputable tasks set to ``np.nan``.
    """
    return _per_task_metric(
        logits, targets, roc_auc_score, "ROC-AUC", task_names
    )

def eval_metrics(y_true, y_pred, task_names=None):
  
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)

    if task_names is not None and len(task_names) > 1:
        return compute_multi_roc_task_auc(y_pred, y_true, task_names=task_names)

    else:

        valid_mask = ~np.isnan(y_true) & (y_true != -1)
        y_true_clean = y_true[valid_mask].astype(int)
        y_pred_clean = y_pred[valid_mask]

        if len(np.unique(y_true_clean)) < 2:
            return 0.0

        try:
            return roc_auc_score(y_true_clean, y_pred_clean)
        
        except ValueError:
            return 0.0
  
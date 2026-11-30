import math

from benchmark_config import (
    METHOD_ORDER,
    NYUV2_SPEC,
    PASCAL_CONTEXT_SPEC,
)


PRIMARY_METRICS = NYUV2_SPEC.primary_metrics
PASCAL_CONTEXT_PRIMARY_METRICS = PASCAL_CONTEXT_SPEC.primary_metrics

# Direction used when comparing every metric with the STL baseline.
# Positive signed improvement means that the method is better.
METRIC_DIRECTIONS = dict(NYUV2_SPEC.metric_directions)


def relative_improvement_pct(current, baseline, metric, directions=None):
    """Relative improvement where larger is always better."""
    if baseline == 0:
        return math.nan
    directions = METRIC_DIRECTIONS if directions is None else directions
    direction = directions[metric]
    return direction * (current - baseline) / abs(baseline) * 100.0


def delta_m_pct(metrics, stl_metrics, metric_names=None, directions=None):
    """Mean relative improvement over STL across the primary metrics."""
    metric_names = PRIMARY_METRICS if metric_names is None else metric_names
    values = [
        relative_improvement_pct(
            metrics[metric],
            stl_metrics[metric],
            metric,
            directions=directions,
        )
        for metric in metric_names
    ]
    finite = [value for value in values if math.isfinite(value)]
    return sum(finite) / len(finite) if finite else math.nan

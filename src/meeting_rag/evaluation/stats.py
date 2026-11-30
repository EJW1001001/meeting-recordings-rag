"""Bootstrap confidence intervals for the per-query retrieval metrics (stdlib only, deterministic with a seed)."""
import random

DEFAULT_KEYS = ("recall_at_5", "mrr", "precision_at_3", "hit_at_1", "ndcg_at_5")
_KEY_ALIASES = {"mrr": "reciprocal_rank"}      # the report names the per-query field differently from the aggregate


def bootstrap_ci(values, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple:
    """(mean, low, high) percentile bootstrap of the mean; (None, None, None) for empty input."""
    values = [float(v) for v in values if v is not None]
    if not values:
        return None, None, None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    low = means[min(n_boot - 1, int((alpha / 2) * n_boot))]
    high = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return sum(values) / n, low, high


def report_with_ci(report: dict, keys=DEFAULT_KEYS, **kwargs) -> dict:
    """{key: {"mean", "low", "high", "n"}} over the per-query entries of an evaluate() report that carry the key."""
    out = {}
    for key in keys:
        field = key if any(key in e for e in report.get("per_query", [])) else _KEY_ALIASES.get(key, key)
        values = [e[field] for e in report.get("per_query", []) if field in e]
        mean, low, high = bootstrap_ci(values, **kwargs)
        out[key] = {"mean": mean, "low": low, "high": high, "n": len(values)}
    return out

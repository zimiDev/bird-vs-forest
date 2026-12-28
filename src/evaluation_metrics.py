"""Small, dependency-free evaluation helpers for the classifier."""
import math


def wilson_interval(correct: int, total: int, z: float = 1.959963984540054):
    """Two-sided Wilson score interval for binomial accuracy."""
    if total <= 0 or not 0 <= correct <= total or z <= 0 or not math.isfinite(z):
        raise ValueError("Expected 0 <= correct <= total, total > 0 and positive finite z")
    p = correct / total
    d = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / d
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return max(0.0, centre - margin), min(1.0, centre + margin)


def high_confidence_rate(confidences, threshold: float = 0.8):
    """Rate of unknown images assigned a confident in-domain prediction."""
    scores = list(confidences)
    if not scores or not 0 <= threshold <= 1:
        raise ValueError("Expected nonempty scores and a threshold in [0, 1]")
    if any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("Confidences must be finite probabilities")
    count = sum(s >= threshold for s in scores)
    return count, len(scores), count / len(scores)

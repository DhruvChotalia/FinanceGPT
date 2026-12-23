"""
TrendExtractorTool — extract time-series data points from financial text
and identify growth/decline signals across periods.
"""

import re
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class DataPoint:
    period: str
    value: float
    unit: str


def _parse_financial_value(text: str) -> float | None:
    text = text.strip().replace(",", "")
    multipliers = {"billion": 1e9, "b": 1e9, "million": 1e6, "m": 1e6}
    match = re.search(
        r"[\$]?([\d]+(?:\.[\d]+)?)\s*(billion|million|b|m)?",
        text, re.IGNORECASE,
    )
    if not match:
        return None
    value = float(match.group(1))
    suffix = (match.group(2) or "").lower()
    return value * multipliers.get(suffix, 1.0)


def extract_trend(context: str, metric: str) -> dict:
    """
    Extract time-series values for a given metric from financial text.
    Looks for patterns like 'Revenue 2023: $X, 2024: $Y'.
    Returns data points sorted by period + trend direction.
    """
    metric_pattern = re.escape(metric)
    # Find all year + value pairs near the metric mention
    year_value_pattern = r"(20\d{2}|Q[1-4]\s*20\d{2}|FY\s*20\d{2})[:\s\-]*([\$\d,\.]+\s*(?:billion|million|b|m)?)"

    # Search context near metric mentions
    metric_matches = [(m.start(), m.end()) for m in re.finditer(metric_pattern, context, re.IGNORECASE)]
    data_points: list[DataPoint] = []

    for start, end in metric_matches:
        # Look in a 400-char window around the metric mention
        window = context[max(0, start - 100): min(len(context), end + 300)]
        for ym in re.finditer(year_value_pattern, window, re.IGNORECASE):
            period = ym.group(1).strip()
            value = _parse_financial_value(ym.group(2))
            if value is not None:
                data_points.append(DataPoint(
                    period=period,
                    value=value,
                    unit="$",
                ))

    # Deduplicate by period
    seen = {}
    for dp in data_points:
        if dp.period not in seen:
            seen[dp.period] = dp
    data_points = sorted(seen.values(), key=lambda x: x.period)

    if len(data_points) < 2:
        return {
            "metric":      metric,
            "data_points": [{"period": dp.period, "value": dp.value} for dp in data_points],
            "trend":       "insufficient_data",
            "summary":     f"Found {len(data_points)} data point(s) for '{metric}'. Need at least 2 for trend analysis.",
        }

    values = [dp.value for dp in data_points]
    first, last = values[0], values[-1]
    pct_change = (last - first) / abs(first) * 100 if first != 0 else 0

    if pct_change > 5:
        trend = "growing"
        trend_symbol = "↑"
    elif pct_change < -5:
        trend = "declining"
        trend_symbol = "↓"
    else:
        trend = "stable"
        trend_symbol = "→"

    return {
        "metric":      metric,
        "data_points": [{"period": dp.period, "value": dp.value, "unit": dp.unit} for dp in data_points],
        "trend":       trend,
        "pct_change":  round(pct_change, 2),
        "summary": (
            f"{metric} {trend_symbol} {trend}: "
            f"{data_points[0].period} ${first/1e9:.2f}B → "
            f"{data_points[-1].period} ${last/1e9:.2f}B "
            f"({pct_change:+.1f}%)"
        ),
    }

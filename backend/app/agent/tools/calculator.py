"""
FinancialCalculatorTool
Extracts numbers from retrieved context and computes standard financial ratios.
"""

import re
import logging

logger = logging.getLogger(__name__)

MULTIPLIERS = {
    "billion": 1e9, "b": 1e9,
    "million": 1e6, "m": 1e6,
    "thousand": 1e3, "k": 1e3,
}


def _parse_number(text: str) -> float | None:
    """Parse financial number strings like '$1.2B', '45,678 million'."""
    text = text.strip().replace(",", "")
    match = re.search(
        r"[\$]?([\d]+(?:\.[\d]+)?)\s*(billion|million|thousand|b|m|k)?",
        text, re.IGNORECASE,
    )
    if not match:
        return None
    value = float(match.group(1))
    suffix = (match.group(2) or "").lower()
    return value * MULTIPLIERS.get(suffix, 1.0)


def _extract_numbers_from_context(context: str, label: str) -> list[float]:
    """Find all numbers associated with a label in context text."""
    pattern = rf"{re.escape(label)}[:\s]*[\$]?([\d,\.]+\s*(?:billion|million|b|m|k)?)"
    matches = re.findall(pattern, context, re.IGNORECASE)
    results = []
    for m in matches:
        val = _parse_number(m)
        if val is not None:
            results.append(val)
    return results


def calculate_financial_metrics(context: str, metric: str) -> dict:
    """
    Compute financial ratios from extracted context.

    Supported metrics:
    - revenue_growth: YoY revenue change %
    - gross_margin: (revenue - cogs) / revenue
    - net_margin: net_income / revenue
    - roe: net_income / shareholders_equity
    - eps_growth: YoY EPS change %
    - debt_to_equity: total_debt / shareholders_equity
    """
    metric = metric.lower().strip()
    result = {"metric": metric, "value": None, "unit": "%", "explanation": ""}

    if metric == "revenue_growth":
        revenues = _extract_numbers_from_context(context, "revenue")
        if len(revenues) >= 2:
            growth = (revenues[0] - revenues[1]) / revenues[1] * 100
            result["value"] = round(growth, 2)
            result["explanation"] = (
                f"Revenue grew from ${revenues[1]/1e9:.2f}B to ${revenues[0]/1e9:.2f}B"
            )

    elif metric == "gross_margin":
        revenues = _extract_numbers_from_context(context, "revenue")
        cogs = (_extract_numbers_from_context(context, "cost of goods") or
                _extract_numbers_from_context(context, "cost of revenue"))
        if revenues and cogs:
            margin = (revenues[0] - cogs[0]) / revenues[0] * 100
            result["value"] = round(margin, 2)
            result["explanation"] = f"Gross margin = (Revenue − COGS) / Revenue"

    elif metric == "net_margin":
        revenues = _extract_numbers_from_context(context, "revenue")
        net = (_extract_numbers_from_context(context, "net income") or
               _extract_numbers_from_context(context, "net earnings"))
        if revenues and net:
            margin = net[0] / revenues[0] * 100
            result["value"] = round(margin, 2)
            result["explanation"] = "Net margin = Net Income / Revenue"

    elif metric == "roe":
        net = _extract_numbers_from_context(context, "net income")
        equity = (_extract_numbers_from_context(context, "shareholders equity") or
                  _extract_numbers_from_context(context, "stockholders equity"))
        if net and equity:
            roe = net[0] / equity[0] * 100
            result["value"] = round(roe, 2)
            result["explanation"] = "ROE = Net Income / Shareholders Equity"

    elif metric == "eps_growth":
        eps_vals = _extract_numbers_from_context(context, "earnings per share")
        if len(eps_vals) >= 2:
            growth = (eps_vals[0] - eps_vals[1]) / abs(eps_vals[1]) * 100
            result["value"] = round(growth, 2)
            result["explanation"] = f"EPS: ${eps_vals[1]:.2f} → ${eps_vals[0]:.2f}"

    elif metric == "debt_to_equity":
        debt = _extract_numbers_from_context(context, "total debt")
        equity = (_extract_numbers_from_context(context, "shareholders equity") or
                  _extract_numbers_from_context(context, "stockholders equity"))
        if debt and equity:
            ratio = debt[0] / equity[0]
            result["value"] = round(ratio, 3)
            result["unit"] = "ratio"
            result["explanation"] = "Debt-to-Equity = Total Debt / Shareholders Equity"

    if result["value"] is None:
        result["explanation"] = (
            f"Could not compute {metric}: required numbers not found in context. "
            f"Try searching for the specific values first."
        )

    return result

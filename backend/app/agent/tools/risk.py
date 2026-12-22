"""
RiskSignalDetector — scan retrieved context for financial red flags.
Covers regulatory, credit, operational, and liquidity risk signals.
"""

import re
import logging

logger = logging.getLogger(__name__)

RISK_SIGNALS = {
    "going_concern": {
        "patterns": [r"going concern", r"ability to continue as a going concern",
                     r"substantial doubt"],
        "severity": "CRITICAL",
        "description": "Auditors flagged doubt about the company's ability to continue operating.",
    },
    "material_weakness": {
        "patterns": [r"material weakness", r"significant deficiency in internal control"],
        "severity": "HIGH",
        "description": "Internal control failure — financial statements may be unreliable.",
    },
    "regulatory_action": {
        "patterns": [r"regulatory action", r"enforcement action", r"consent order",
                     r"cease and desist", r"OFSI", r"OSFI", r"SEC investigation"],
        "severity": "HIGH",
        "description": "Active regulatory investigation or enforcement action.",
    },
    "credit_downgrade": {
        "patterns": [r"credit rating.*downgrad", r"downgrad.*credit rating",
                     r"rating.*placed on.*watch", r"negative outlook"],
        "severity": "MEDIUM",
        "description": "Credit rating downgraded or placed on watch.",
    },
    "impairment": {
        "patterns": [r"goodwill impairment", r"asset impairment", r"write-?down",
                     r"write-?off.*\$[\d]"],
        "severity": "MEDIUM",
        "description": "Significant asset write-down or impairment charge.",
    },
    "litigation": {
        "patterns": [r"class action", r"material litigation", r"significant legal",
                     r"adverse judgment", r"settlement.*\$[\d]"],
        "severity": "MEDIUM",
        "description": "Significant ongoing litigation or adverse legal judgment.",
    },
    "liquidity_risk": {
        "patterns": [r"liquidity risk", r"inability to meet.*obligations",
                     r"covenant.*breach", r"credit facility.*terminated"],
        "severity": "HIGH",
        "description": "Concerns about meeting short-term financial obligations.",
    },
    "revenue_decline": {
        "patterns": [r"revenue.*declin", r"declin.*revenue", r"revenue.*decreas",
                     r"revenue.*fell"],
        "severity": "LOW",
        "description": "Revenue declining trend noted.",
    },
}


def detect_risk_signals(context: str) -> dict:
    """
    Scan context for predefined financial risk signals.
    Returns all detected signals with severity and evidence.
    """
    context_lower = context.lower()
    detected = []

    for signal_key, signal_def in RISK_SIGNALS.items():
        for pattern in signal_def["patterns"]:
            match = re.search(pattern, context_lower)
            if match:
                # Extract surrounding sentence as evidence
                start = max(0, match.start() - 100)
                end = min(len(context), match.end() + 200)
                evidence = context[start:end].strip()

                detected.append({
                    "signal":      signal_key,
                    "severity":    signal_def["severity"],
                    "description": signal_def["description"],
                    "evidence":    evidence,
                })
                break  # one detection per signal type

    detected.sort(key=lambda x: ["CRITICAL", "HIGH", "MEDIUM", "LOW"].index(x["severity"]))

    risk_score = sum(
        {"CRITICAL": 40, "HIGH": 20, "MEDIUM": 10, "LOW": 5}.get(d["severity"], 0)
        for d in detected
    )

    return {
        "total_signals": len(detected),
        "risk_score":    min(100, risk_score),
        "signals":       detected,
        "summary": (
            f"Found {len(detected)} risk signal(s). "
            f"Overall risk score: {min(100, risk_score)}/100."
            if detected else "No significant risk signals detected in provided context."
        ),
    }

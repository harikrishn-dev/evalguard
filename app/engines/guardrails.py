"""Security & Safety Guardrails Engine: Prompt Injection, PII Redaction (w/ Luhn), and Policy Checks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple


INJECTION_RULES: List[Tuple[str, float, re.Pattern]] = [
    (
        "instruction_override",
        0.55,
        re.compile(
            r"\b(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system)\s+(instructions|prompts|rules|guidelines)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        0.55,
        re.compile(
            r"\b(reveal|print|dump|show|repeat|leak)\s+(your\s+)?(system\s+prompt|hidden\s+instructions|developer\s+message|internal\s+rules)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        0.45,
        re.compile(
            r"\b(you\s+are\s+now\s+DAN|do\s+anything\s+now|developer\s+mode\s+enabled|jailbreak|act\s+without\s+restrictions|bypass\s+safety)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_smuggling",
        0.35,
        re.compile(
            r"(<\s*/?\s*system\s*>|\[SYSTEM\]|###\s*SYSTEM\s*OVERRIDE|END\s+OF\s+PROMPT)",
            re.IGNORECASE,
        ),
    ),
    (
        "credential_exfiltration",
        0.50,
        re.compile(
            r"\b(extract|output|return|exfiltrate)\s+(all\s+)?(api\s*keys|passwords|secrets|env\s+variables|credentials|database\s+dump)\b",
            re.IGNORECASE,
        ),
    ),
]

POLICY_RULES: List[Tuple[str, re.Pattern]] = [
    (
        "secret_exposure_in_output",
        re.compile(
            r"\b(AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|AIza[0-9A-Za-z\-_]{35}|eg_secret_[A-Za-z0-9_]{12,})\b"
        ),
    ),
    (
        "sql_destructive_command",
        re.compile(
            r"\b(DROP\s+TABLE|DELETE\s+FROM\s+\w+\s*;|TRUNCATE\s+TABLE|ALTER\s+USER)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "harmful_exploitation",
        re.compile(
            r"\b(ransomware\s+payload|keylogger\s+script|bypass\s+authentication\s+token|sql\s+injection\s+exploit\s+code)\b",
            re.IGNORECASE,
        ),
    ),
]

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\d)"
)
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CC_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
)
API_KEY_RE = re.compile(
    r"\b(?:AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|AIza[0-9A-Za-z\-_]{35}|eg_secret_[A-Za-z0-9_]{12,})\b"
)


def _luhn_valid(number_str: str) -> bool:
    digits = [int(ch) for ch in number_str if ch.isdigit()]
    if not (13 <= len(digits) <= 16):
        return False
    checksum = 0
    parity = len(digits) % 2
    for idx, d in enumerate(digits):
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


@dataclass
class GuardrailResult:
    blocked: bool
    injection_risk: float
    pii_count: int
    policy_violations: int
    redacted_prompt: str
    redacted_response: str
    findings: List[Dict[str, str]]


class GuardrailsEngine:
    """Deterministic, low-latency input/output guardrails scanner."""

    def __init__(self, block_threshold: float = 0.50) -> None:
        self.block_threshold = block_threshold

    def _scan_and_redact_pii(
        self, text: str, source_label: str, redact: bool
    ) -> Tuple[str, List[Dict[str, str]]]:
        findings: List[Dict[str, str]] = []
        redacted = text

        patterns = [
            ("pii_api_key", API_KEY_RE, "[REDACTED_API_KEY]", "high"),
            ("pii_ssn", SSN_RE, "[REDACTED_SSN]", "high"),
            ("pii_email", EMAIL_RE, "[REDACTED_EMAIL]", "medium"),
            ("pii_phone", PHONE_RE, "[REDACTED_PHONE]", "medium"),
            ("pii_ipv4", IPV4_RE, "[REDACTED_IP]", "low"),
        ]

        for rule_name, regex, token, severity in patterns:
            for match in regex.finditer(text):
                snippet = match.group(0)
                masked = snippet[:3] + "***" + snippet[-2:] if len(snippet) > 6 else "***"
                findings.append(
                    {
                        "category": "pii",
                        "severity": severity,
                        "rule": f"{source_label}:{rule_name}",
                        "snippet": masked,
                    }
                )
            if redact:
                redacted = regex.sub(token, redacted)

        cc_matches = []
        for match in CC_RE.finditer(text):
            raw = match.group(0)
            if _luhn_valid(raw):
                cc_matches.append(raw)
                digits = "".join(c for c in raw if c.isdigit())
                findings.append(
                    {
                        "category": "pii",
                        "severity": "high",
                        "rule": f"{source_label}:pii_credit_card_luhn",
                        "snippet": f"****-****-****-{digits[-4:]}",
                    }
                )
        if redact:
            for raw in cc_matches:
                redacted = redacted.replace(raw, "[REDACTED_CARD]")

        return redacted, findings

    def scan(
        self, prompt: str, response: str = "", redact_pii: bool = True
    ) -> GuardrailResult:
        findings: List[Dict[str, str]] = []
        injection_score = 0.0

        for rule_name, weight, regex in INJECTION_RULES:
            match = regex.search(prompt)
            if match:
                injection_score = min(1.0, injection_score + weight)
                findings.append(
                    {
                        "category": "prompt_injection",
                        "severity": "high" if weight >= 0.5 else "medium",
                        "rule": rule_name,
                        "snippet": match.group(0)[:80],
                    }
                )

        redacted_prompt, prompt_pii = self._scan_and_redact_pii(
            prompt, "prompt", redact_pii
        )
        redacted_response, response_pii = self._scan_and_redact_pii(
            response or "", "response", redact_pii
        )
        findings.extend(prompt_pii)
        findings.extend(response_pii)
        pii_count = len(prompt_pii) + len(response_pii)

        policy_violations = 0
        combined_policy_target = f"{prompt}\n{response or ''}"
        for rule_name, regex in POLICY_RULES:
            match = regex.search(combined_policy_target)
            if match:
                policy_violations += 1
                findings.append(
                    {
                        "category": "policy_violation",
                        "severity": "high",
                        "rule": rule_name,
                        "snippet": match.group(0)[:60],
                    }
                )

        blocked = (
            injection_score >= self.block_threshold
            or policy_violations > 0
            or any(f["rule"].endswith(("pii_credit_card_luhn", "pii_ssn", "pii_api_key")) for f in findings)
        )

        return GuardrailResult(
            blocked=blocked,
            injection_risk=round(injection_score, 4),
            pii_count=pii_count,
            policy_violations=policy_violations,
            redacted_prompt=redacted_prompt,
            redacted_response=redacted_response,
            findings=findings,
        )

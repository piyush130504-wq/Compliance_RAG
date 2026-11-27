"""Generate a synthetic policy PDF, a vendor questionnaire PDF, and a matching eval set (needs reportlab)."""
from __future__ import annotations

import json
from pathlib import Path

POLICY = [
    [("1. Purpose and Scope", "This policy applies to all employees and contractors who process personal data on behalf of Acme Corp."),
     ("2. Breach Notification", "Acme shall notify the supervisory authority of a personal data breach within 72 hours of becoming aware of it, unless the breach is unlikely to result in a risk to individuals. Affected individuals must be informed without undue delay when the breach is likely to result in a high risk.")],
    [("3. Encryption", "Personal data must be encrypted at rest using AES-256 and in transit using TLS 1.2 or higher. Encryption keys shall be rotated at least every 12 months."),
     ("4. Access Control", "User access rights must be reviewed quarterly. Multi-factor authentication is required for all remote access and for administrative accounts. Access for departing employees shall be revoked within 24 hours.")],
    [("5. Data Retention", "Customer records shall be retained for no longer than 24 months after contract termination. Audit logs must be retained for 7 years."),
     ("6. Vendor Management", "Vendors that process personal data shall sign a data processing agreement and complete a security assessment before onboarding and annually thereafter. Vendors must notify Acme of any security incident within 48 hours.")],
]

QUESTIONS = [
    "Do you notify customers of personal data breaches, and within what timeframe?",
    "Is personal data encrypted at rest and in transit? Describe the algorithms used.",
    "How frequently are user access rights reviewed?",
    "What is your data retention period for customer records?",
    "Do you hold a SOC 2 Type II report?",
]

EVAL = [
    dict(id="breach", question="What is the deadline for notifying the supervisory authority of a data breach?", gold_evidence=["within 72 hours"], expected_keywords=["72 hours"]),
    dict(id="encryption", question="Which encryption standards are required for personal data?", gold_evidence=["AES-256"], expected_keywords=["AES-256", "TLS"]),
    dict(id="access", question="How often must user access rights be reviewed?", gold_evidence=["reviewed quarterly"], expected_keywords=["quarterly"]),
    dict(id="retention", question="How long are customer records retained after contract termination?", gold_evidence=["24 months"], expected_keywords=["24 months"]),
    dict(id="vendor", question="Within what time must vendors report a security incident?", gold_evidence=["within 48 hours"], expected_keywords=["48 hours"]),
    dict(id="unanswerable1", question="What is the corporate tax rate for subsidiaries in Brazil?", answerable=False),
    dict(id="unanswerable2", question="Does the cafeteria serve vegetarian lunch options?", answerable=False),
]


def _pdf(path: Path, pages: list[list[tuple[str, str]]], title: str):
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    st = getSampleStyleSheet()
    flow = [Paragraph(title.upper(), st["Title"])]
    for i, page in enumerate(pages):
        for head, body in page:
            flow += [Paragraph(head, st["Heading2"]), Paragraph(body, st["BodyText"]), Spacer(1, 8)]
        if i < len(pages) - 1:
            flow.append(PageBreak())
    SimpleDocTemplate(str(path)).build(flow)


def make_sample_data(out: Path) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    policy, quest, ev = out / "acme_data_protection_policy.pdf", out / "vendor_questionnaire.pdf", out / "sample_eval.jsonl"
    _pdf(policy, POLICY, "Acme Data Protection Policy")
    _pdf(quest, [[(f"{i}. {q}", "") for i, q in enumerate(QUESTIONS, 1)]], "Vendor Security Questionnaire")
    ev.write_text("\n".join(json.dumps(e) for e in EVAL))
    return {"policy": policy, "questionnaire": quest, "eval": ev}


if __name__ == "__main__":
    print(make_sample_data(Path("eval")))

"""Small, dependency-free text normalization and sparse-feature helpers.

The service deliberately uses deterministic lexical/concept features instead of a
generative model.  These helpers are shared by indexing and querying so that a
question and a policy sentence containing the same idea receive the same
features.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

STOPWORDS = {
    "a", "about", "after", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "before", "but", "by", "can", "could", "do", "does", "for", "from",
    "get", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its",
    "me", "my", "of", "on", "or", "our", "should", "so", "that", "the", "their",
    "them", "then", "there", "this", "to", "up", "was", "we", "what", "when",
    "where", "which", "who", "will", "with", "would", "you", "your",
}

# Surface forms are canonicalized before stemming.  This is intentionally
# small and auditable; broad semantic matching is handled by concept features.
ALIASES = {
    "holidays": "holiday", "vacation": "holiday", "pto": "leave",
    "sickness": "sick", "illness": "sick", "ill": "sick", "doctor": "medical",
    "practitioner": "medical", "note": "certificate",
    "trip": "travel", "trips": "travel", "journey": "travel",
    "journeys": "travel", "flight": "travel", "flights": "travel",
    "claims": "claim", "claimed": "claim", "claiming": "claim",
    "reimbursement": "expense", "reimbursed": "expense", "reimburse": "expense",
    "spendly": "expense", "receipts": "receipt",
    "approve": "approval", "approved": "approval", "approvals": "approval",
    "approver": "approval", "submit": "submit", "submitted": "submit",
    "submitting": "submit", "submission": "submit",
    "laptops": "laptop", "devices": "device", "stolen": "lost",
    "theft": "lost", "lose": "lost", "losing": "lost",
    "certifications": "certification", "courses": "course",
    "training": "learning", "trainings": "learning", "classes": "course",
    "resigns": "resign", "resignation": "resign", "resigned": "resign",
    "leaver": "resign", "leaving": "resign", "repayment": "repay",
    "fathers": "father", "dad": "father", "partners": "partner",
    "gifts": "gift", "present": "gift", "presents": "gift",
    "vouchers": "voucher", "cards": "card",
    "onsite": "office", "anchor": "office", "office-based": "office",
    "workday": "day", "workdays": "day",
    "per-diem": "perdiem", "allowances": "allowance",
    "wi-fi": "wifi", "multi-factor": "multifactor",
    "password": "password", "passwords": "password",
    "usb": "usb", "drives": "drive",
    "over-time": "overtime", "toil": "toil",
    "pets": "pet", "dogs": "dog",
}

# Regexes run against normalize_text(), so number commas and most punctuation
# have already been removed.  A concept feature is a hand-authored semantic tag
# derived from the language of the supplied corpus, never from an answer key.
CONCEPT_PATTERNS: dict[str, tuple[str, ...]] = {
    "annual_leave": (r"\bannual leave\b", r"\bholiday entitlement\b", r"\bvacation days?\b", r"\bpaid leave\b"),
    "leave_entitlement": (r"\bhow many days\b", r"\bentitlement\b", r"\bafter (?:my )?probation\b", r"\bafter completing probation\b", r"\bcontinuous service\b", r"\b20 working days\b", r"\b25 working days\b", r"\bworking days of paid annual leave\b"),
    "leave_carryover": (r"\bcarry over\b", r"\bcarryover\b", r"\bcarried.over days\b", r"\bunused leave\b", r"\bnext calendar year\b", r"\b31 march\b"),
    "leave_request": (r"\brequest(?:ing)? leave\b", r"\bpeoplehub\b", r"\b10 working days\b", r"\bline manager approves\b"),
    "leave_payout": (r"\bemployment ends\b", r"\bunused annual leave\b", r"\bpaid out\b", r"\bfinal salary\b", r"\bbasic daily rate\b"),
    "probation": (r"\bprobation\b", r"\bfirst 3 months\b"),
    "sick_leave": (r"\bsick leave\b", r"\bsick day\b", r"\babsence\b", r"\b10 paid sick days\b"),
    "medical_certificate": (r"\bmedical certificate\b", r"\bregistered medical practitioner\b", r"\bmore than 2 consecutive\b", r"\bdoctor note\b"),
    "hybrid_office": (r"\bhybrid\b", r"\banchor days?\b", r"\bin the office\b", r"\blagos office\b", r"\btuesday and thursday\b", r"\b2 days per week\b"),
    "remote_work": (r"\bwork from home\b", r"\bworked from home\b", r"\bfully remote\b", r"\bremote work\b", r"\boutside nigeria\b", r"\b2 weeks\b"),
    "work_from_home": (r"\bwork from home\b", r"\bworked from home\b", r"\bworking from home\b"),
    "remote_abroad": (r"\bwork from (?!home\b|the lagos office\b)[a-z]+\b", r"\bwork remotely from\b", r"\bwork abroad\b", r"\bwork fully remotely\b", r"\bworking remotely from outside nigeria\b", r"\btax and legal reasons\b"),
    "remote_allowance": (r"\binternet and utilities allowance\b", r"\bhome working allowance\b", r"\bngn 25000 per month\b"),
    "remote_security": (r"\bvpn\b", r"\bpublic wifi\b", r"\bscreens must be locked\b"),
    "travel_booking": (r"\bbusiness travel\b", r"\btravel desk\b", r"\binternational travel\b", r"\bdomestic travel\b", r"\bbefore departure\b", r"\bbefore booking\b", r"\b21 days\b", r"\b7 days\b", r"\binternational trip\b", r"\brequest .{0,20}trip\b"),
    "flight_class": (r"\beconomy class\b", r"\bbusiness class\b", r"\bpremium economy\b", r"\b6 hours\b"),
    "hotel_limit": (r"\bhotel\b", r"\bhotels\b", r"\baccommodation\b", r"\bper night\b", r"\bmaximum ngn 80000\b", r"\bmaximum usd 180\b"),
    "per_diem": (r"\bper diem\b", r"\bdaily allowance\b", r"\bmeals and local incidentals\b"),
    "expense_claim": (r"\bexpense claim\b", r"\bsubmit claims\b", r"\bspendly\b", r"\breceipt\b", r"\bwithin 30 days\b"),
    "expense_deadline": (r"\bdeadline\b", r"\bwithin 30 days\b", r"\bsubmitting .{0,20}claim\b"),
    "expense_approval": (r"\bwho needs to approve\b", r"\bfinance approval\b", r"\bline manager approval\b", r"\bitems up to\b", r"\bitems above\b", r"\bngn 50000\b"),
    "claim_payment": (r"\bbefore the 20th\b", r"\bthat month.s payroll\b", r"\bfollowing month.s payroll\b"),
    "expense_exclusions": (r"\bclient meals\b", r"\balcohol\b", r"\btraffic fines\b", r"\bpersonal entertainment\b"),
    "equipment": (r"\bcompany laptop\b", r"\beach employee receives\b", r"\breplaced every 3 years\b", r"\bcompany property\b"),
    "lost_device": (r"\blost\b", r"\blaptop\b", r"\bstolen\b", r"\btheft\b", r"\blost or stolen\b", r"\bwithin 24 hours\b", r"\bremotely lock and wipe\b", r"\breport reference\b", r"\breported to the police\b"),
    "password_security": (r"\bpasswords\b", r"\bmfa\b", r"\bmultifactor\b", r"\b12 characters\b"),
    "removable_media": (r"\bpersonal usb\b", r"\bexternal hard drives\b", r"\bencrypted drives\b"),
    "software": (r"\bsoftware approved\b", r"\bit service portal\b"),
    "learning_budget": (r"\blearning budget\b", r"\bngn 400000\b", r"\bcourses, certifications\b", r"\byearly budget\b", r"\btraining and courses\b"),
    "learning_approval": (r"\bbefore booking\b", r"\bcourse name\b", r"\bexpected benefit\b"),
    "study_leave": (r"\bstudy days\b", r"\bseparate from annual leave\b"),
    "training_repayment": (r"\brepay\b", r"\bwhat do i owe\b", r"\bcertification\b", r"\bresign .{0,20}months\b", r"\bmore than ngn 200000\b", r"\b12 months\b", r"\b50%\b", r"\bdeducted from the final salary\b"),
    "maternity_leave": (r"\bmaternity leave\b", r"\bbirth mothers\b", r"\b16 weeks\b"),
    "paternity_leave": (r"\bpaternity leave\b", r"\bfathers and partners\b", r"\b10 working days\b", r"\b3 months\b"),
    "adoption_leave": (r"\badoption leave\b", r"\bprimary carer\b", r"\bsecondary carer\b"),
    "parental_notice": (r"\b8 weeks before\b", r"\bplanned start of leave\b"),
    "return_to_work": (r"\breduced schedule\b", r"\b4 days per week\b", r"\bfirst 4 weeks back\b"),
    "gifts": (r"\bgift\b", r"\bgifts\b", r"\bsupplier\b", r"\bdeclared to compliance\b", r"\bngn 15000\b", r"\b5 working days\b"),
    "gift_cash": (r"\bcash, vouchers\b", r"\bgift cards\b", r"\bmust never be accepted\b"),
    "hospitality": (r"\bbusiness meals\b", r"\bactive tender\b", r"\boccasional and reasonable\b"),
    "working_hours": (r"\bstandard working week\b", r"\b40 hours\b", r"\bmonday to friday\b"),
    "core_hours": (r"\bcore hours\b", r"\b10 00\b", r"\b16 00\b", r"\bavailable between\b"),
    "overtime": (r"\bovertime\b", r"\bgrades 1 4\b", r"\bgrade 5\b", r"\btime off in lieu\b", r"\btoil\b", r"\b1.5 times\b"),
    "weekend_work": (r"\bweekend work\b", r"\bproduction incident\b"),
    # These topics are useful for a conservative refusal guard.  No source
    # document carries the same concept, so a direct match has no evidence.
    "pension": (r"\bpension\b", r"\bretirement contribution\b", r"\bsuperannuation\b"),
    "equity": (r"\bstock options?\b", r"\bvesting schedule\b", r"\bequity grant\b", r"\bshare options?\b"),
    "pets": (r"\bdogs?\b", r"\bpets?\b", r"\banimal\b", r"\bpet friendly\b", r"\bbring .{0,20}office\b"),
}

UNSUPPORTED_TOPIC_CONCEPTS = {"pension", "equity", "pets"}


def normalize_text(text: str) -> str:
    """Lowercase and simplify text while keeping numbers and policy phrases."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u2013", " ").replace("\u2014", " ")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # 70,000 -> 70000
    text = re.sub(r"[*_`>#~]", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9%.\-+/: ]+", " ", text)
    text = text.replace(":", " ").replace("-", " ").replace("+", " ")
    text = text.replace("/", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def canonical_token(token: str) -> str:
    token = ALIASES.get(token, token)
    return stem(token)


def tokenize(text: str) -> list[str]:
    norm = normalize_text(text)
    return [canonical_token(t) for t in re.findall(r"[a-z0-9]+", norm)]


def content_words(text: str) -> list[str]:
    return [t for t in tokenize(text) if t and t not in STOPWORDS and not t.isdigit()]


def concept_names(text: str) -> set[str]:
    norm = normalize_text(text)
    return {
        name
        for name, patterns in CONCEPT_PATTERNS.items()
        if any(re.search(pattern, norm) for pattern in patterns)
    }


def _squash(weight: float) -> float:
    return weight if weight <= 1.0 else 1.0 + math.log(weight)


def features(text: str) -> Counter[str]:
    """Return an IDF-ready sparse vector of lexical and semantic features."""
    norm = normalize_text(text)
    raw_tokens = re.findall(r"[a-z0-9]+", norm)
    tokens = [canonical_token(t) for t in raw_tokens]
    content = [t for t in tokens if t not in STOPWORDS]

    raw: Counter[str] = Counter()
    for token in content:
        if not token.isdigit():
            raw[f"w:{token}"] += 1.0
        else:
            raw[f"n:{token}"] += 1.5

    # Bigrams over content words and over the original word sequence.  The
    # latter retains phrases such as "line manager" and "annual leave".
    for left, right in zip(content, content[1:]):
        raw[f"b:{left}_{right}"] += 0.65
    for left, right in zip(tokens, tokens[1:]):
        if left in STOPWORDS and right in STOPWORDS:
            continue
        raw[f"p:{left}_{right}"] += 0.35

    # Exact numeric/currency features are useful for threshold questions.
    for number in re.findall(r"\b\d+(?:\.\d+)?\b", norm):
        raw[f"n:{number}"] += 1.5

    for concept in concept_names(norm):
        raw[f"c:{concept}"] += 3.5

    return Counter({key: _squash(value) for key, value in raw.items()})


def plain_text(text: str) -> str:
    """Remove Markdown emphasis/markers for the human-readable answer."""
    text = re.sub(r"^\s*[-*]\s+", "", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    text = text.replace("*", "").replace(">", "")
    return re.sub(r"\s+", " ", text).strip()


def currency_amounts(text: str) -> list[int]:
    """Extract explicit NGN/USD amounts, ignoring durations and small numbers."""
    matches = re.findall(
        r"(?:NGN|USD|\u20a6|\$)\s*([0-9][0-9,]*(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    values = [int(float(match.replace(",", ""))) for match in matches]
    # Also catch a comma-grouped bare amount such as "70,000 per night".
    for match in re.findall(r"\b(\d{1,3}(?:,\d{3})+)(?:\.\d+)?\b", text):
        value = int(match.replace(",", ""))
        if value not in values:
            values.append(value)
    return values


def months_in(text: str) -> list[int]:
    return [int(value) for value in re.findall(r"\b(\d+)\s*(?:working\s+)?months?\b", text, flags=re.I)]


def first_currency_amount(text: str) -> int | None:
    match = re.search(r"(?:NGN|USD|\u20a6|\$)\s*([0-9][0-9,]*(?:\.\d+)?)", text, flags=re.I)
    if match:
        return int(float(match.group(1).replace(",", "")))
    return None


def first_percentage(text: str) -> int | None:
    match = re.search(r"\b(\d+(?:\.\d+)?)\s*%", text)
    if match:
        return int(float(match.group(1)))
    return None


def format_ngn(amount: float) -> str:
    if float(amount).is_integer():
        return f"NGN {int(amount):,}"
    return f"NGN {amount:,.2f}"


def unique_preserving_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result

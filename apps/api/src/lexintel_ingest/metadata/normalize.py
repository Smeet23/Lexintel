"""Turn raw quoted values into typed values. Every function returns None when unsure."""

import re
from datetime import date

MONTHS = {
    name: index
    for index, names in enumerate(
        (
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sep", "sept"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ),
        start=1,
    )
    for name in names
}
MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
ORDINAL = r"(?:st|nd|rd|th)?"
DATE_PATTERN = (
    rf"(?:\d{{4}}-\d{{2}}-\d{{2}}"
    rf"|\d{{1,2}}{ORDINAL}(?:\s+day\s+of)?[\s,]+{MONTH}[\s,]+\d{{4}}"
    rf"|{MONTH}\s+\d{{1,2}}{ORDINAL},?\s+\d{{4}}"
    rf"|\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{4}})"
)
_DATE = re.compile(DATE_PATTERN, re.I)


def _safe(year, month, day):
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def parse_date(raw, *, day_first=None):
    """ISO date for a single written date. Numeric dates need day_first unless unambiguous."""
    if not raw:
        return None
    text = re.sub(r"\s+", " ", raw.strip().lower().replace(",", " "))
    if match := re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", text):
        return _safe(*map(int, match.groups()))
    if match := re.fullmatch(rf"(\d{{1,2}}){ORDINAL}(?: day of)? ({MONTH}) (\d{{4}})", text):
        return _safe(int(match[3]), MONTHS[match[2].rstrip(".")], int(match[1]))
    if match := re.fullmatch(rf"({MONTH}) (\d{{1,2}}){ORDINAL} (\d{{4}})", text):
        return _safe(int(match[3]), MONTHS[match[1].rstrip(".")], int(match[2]))
    if match := re.fullmatch(r"(\d{1,2})[./-](\d{1,2})[./-](\d{4})", text):
        first, second, year = map(int, match.groups())
        if first > 12 or (day_first and second <= 12):
            return _safe(year, second, first)
        if second > 12 or day_first is False:
            return _safe(year, first, second)
        if first == second:
            return _safe(year, first, second)
    return None


def find_date(text, *, day_first=None):
    """First parseable date inside a longer quote."""
    for match in _DATE.finditer(text or ""):
        if value := parse_date(match.group(), day_first=day_first):
            return value
    return None


CURRENCIES = (
    ("INR", r"₹|\bRs\.?|\bINR\b|\bRupees\b"),
    ("USD", r"\$|\bUSD\b|\bUS\s?Dollars?\b|\bDollars?\b"),
    ("GBP", r"£|\bGBP\b|\bPounds?\b"),
    ("EUR", r"€|\bEUR\b|\bEuros?\b"),
)
_SCALE = {
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "thousand": 1000,
}


def parse_money(raw):
    if not raw:
        return None
    currency = next((code for code, pattern in CURRENCIES if re.search(pattern, raw, re.I)), None)
    match = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(lakhs?|lacs?|crores?|million|billion|thousand)?", raw, re.I)
    if not match:
        return None
    amount = float(match[1].replace(",", ""))
    if match[2]:
        amount *= _SCALE[match[2].lower()]
    if amount == int(amount):
        amount = int(amount)
    return {"amount": amount, "currency": currency}


NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "eighteen": 18,
    "twenty": 20,
    "thirty": 30,
    "forty-five": 45,
    "sixty": 60,
    "ninety": 90,
}
UNITS = {"day": "days", "week": "weeks", "month": "months", "year": "years"}


def parse_duration(raw):
    if not raw:
        return None
    text = raw.lower()
    match = re.search(r"(\d+|" + "|".join(NUMBER_WORDS) + r")\s*(?:\([^)]{1,20}\)\s*)?(day|week|month|year)s?\b", text)
    if not match:
        match = re.search(
            r"(?:\(\s*)?(\d+)\s*\)?\s*(?:calendar\s+|working\s+|business\s+)?(day|week|month|year)s?\b", text
        )
    if not match:
        return None
    value = int(match[1]) if match[1].isdigit() else NUMBER_WORDS[match[1]]
    return {"value": value, "unit": UNITS[match[2]]}


INDIAN_STATES = {
    "andhra pradesh": "AP",
    "arunachal pradesh": "AR",
    "assam": "AS",
    "bihar": "BR",
    "chhattisgarh": "CT",
    "goa": "GA",
    "gujarat": "GJ",
    "haryana": "HR",
    "himachal pradesh": "HP",
    "jharkhand": "JH",
    "karnataka": "KA",
    "kerala": "KL",
    "madhya pradesh": "MP",
    "maharashtra": "MH",
    "bombay": "MH",
    "manipur": "MN",
    "meghalaya": "ML",
    "mizoram": "MZ",
    "nagaland": "NL",
    "odisha": "OR",
    "orissa": "OR",
    "punjab": "PB",
    "rajasthan": "RJ",
    "sikkim": "SK",
    "tamil nadu": "TN",
    "madras": "TN",
    "telangana": "TG",
    "tripura": "TR",
    "uttar pradesh": "UP",
    "allahabad": "UP",
    "uttarakhand": "UT",
    "west bengal": "WB",
    "calcutta": "WB",
    "delhi": "DL",
    "jammu": "JK",
    "kashmir": "JK",
}
_STATE = re.compile(r"\b(" + "|".join(sorted(INDIAN_STATES, key=len, reverse=True)) + r")\b", re.I)


def jurisdiction_from(text):
    """Jurisdiction code from the name of a court, government or governing law; None if not recognizable."""
    if not text:
        return None
    lowered = text.lower()
    if "supreme court of india" in lowered or re.search(r"\blaws? of (?:the republic of )?india\b", lowered):
        return "IN"
    indian = re.search(
        r"\bhigh court\b|\bgovernment of\b|\bdistrict court\b|\bsessions\b|\bcivil judge\b|"
        r"\bconsumer\b|\bindia\b|\bsachivalaya\b|\bgandhinagar\b",
        lowered,
    )
    if indian and (state := _STATE.search(lowered)):
        return "IN-" + INDIAN_STATES[state[1].lower()]
    if indian and "india" in lowered:
        return "IN"
    if re.search(r"\bunited states\b|\bU\.S\.\b|\bstate of (?:new york|california|delaware|texas)\b", text, re.I):
        return "US"
    if re.search(r"\bengland and wales\b|\bunited kingdom\b", lowered):
        return "GB"
    return None


def detect_language(text):
    sample = text[:20000]
    letters = [c for c in sample if c.isalpha()]
    if not letters:
        return None
    counts = {"hi": sum("ऀ" <= c <= "ॿ" for c in letters), "gu": sum("઀" <= c <= "૿" for c in letters)}
    latin = sum(c.isascii() for c in letters)
    best = max(counts, key=counts.get)
    if counts[best] > latin:
        return best
    return "en" if latin / len(letters) > 0.6 else None


def has_number(identifier):
    """Whether a case or document number is actually filled in (not 'No. ____ of 2024')."""
    stripped = re.sub(r"(?:\bof\b|/)\s*(?:19|20)\d\d\b|\b(?:19|20)\d\d\s*:", "", identifier or "", flags=re.I)
    return bool(re.search(r"\d", stripped))


def normalize_value(value_type, raw, *, day_first=None):
    """Typed value for a raw string, or None if it cannot be normalized."""
    raw = (raw or "").strip()
    if not raw:
        return None
    if value_type == "date":
        return parse_date(raw, day_first=day_first) or find_date(raw, day_first=day_first)
    if value_type == "money":
        return parse_money(raw)
    if value_type == "duration":
        return parse_duration(raw)
    return re.sub(r"\s+", " ", raw).strip(" ,;:")

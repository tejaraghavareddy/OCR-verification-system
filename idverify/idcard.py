"""ID card reading: OCR of the printed fields plus extraction of the portrait.

The OCR engine is RapidOCR (ONNX Runtime). Its three models are packaged inside
the wheel, so ``RapidOCR()`` never reaches out to the network.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field as dc_field
from typing import Optional

import cv2
import numpy as np

from . import config
from .face import DetectedFace, FaceEngine, FaceError
from .util import load_image, today_iso as _today_iso

# --------------------------------------------------------------------------- #
# OCR engine (lazy, shared - it is stateless and costs ~0.5s to construct)
# --------------------------------------------------------------------------- #
_ocr_engine = None


def get_ocr():
    """Return the shared RapidOCR instance, constructing it on first use."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr import RapidOCR

        _ocr_engine = RapidOCR()
    return _ocr_engine


# --------------------------------------------------------------------------- #
# Field labels
# --------------------------------------------------------------------------- #
# Most-specific rules first: "DATE OF BIRTH" must win over the generic "NAME"
# family, and "ID NUMBER" must win over a bare "ID".
# Alternatives are written longest-first and the matcher appends a
# "not followed by a letter or digit" guard, so `NO` inside `NUMBER` backtracks
# to the full word instead of silently leaving `BER:` behind as the value.
LABEL_RULES: list[tuple[str, list[str]]] = [
    ("date_of_birth", [
        r"DATE\s*OF\s*BIRTH", r"BIRTH\s*DATE", r"\bDOB\b", r"BORN\s*ON",
        r"YEAR\s*OF\s*BIRTH",
    ]),
    ("date_of_expiry", [
        r"DATE\s*OF\s*EXPIR[A-Z]*", r"EXPIRY\s*DATE", r"EXPIR[A-Z]*",
        r"VALID\s*(THRU|THROUGH|UNTIL|UPTO|UP\s*TO)", r"REPLACE\s*BY", r"\bEXP\b",
    ]),
    ("id_number", [
        r"ID\s*(CARD\s*)?(NUMBER|NUMB|NUM|NO|N|#)",
        r"IDENTITY\s*(CARD\s*)?(NUMBER|NO)[A-Z]*",
        r"NATIONAL\s*ID(\s*(NUMBER|NO))?", r"\bNID\b",
        r"CITIZEN[A-Z]*\s*(NUMBER|NO|#)",
        r"PASSPORT\s*(NUMBER|NO|#)",
        r"DOCUMENT\s*(NUMBER|NO)",
        r"PERMANENT\s*ACCOUNT\s*(NUMBER|NO)",
        r"\bPAN\s*(NO|NUMBER|CARD)?\b",
        r"AADHAAR\s*(NO|NUMBER|CARD|ID|UID)?", r"AADHAR\s*(NO|NUMBER|CARD|ID)?",
        r"UNIQUE\s*IDENTIFICATION\s*(NUMBER|NO|ID)", r"\bUIDAI?\b",
        r"EPIC\s*(NO|NUMBER)?", r"ELECTOR[A-Z'’]*\s*(ID|NO|NUMBER)",
        r"VOTER\s*(ID|CARD)?\s*(NO|NUMBER)?",
        r"(DRIVING\s*)?LICEN[CS]E\s*(NO|NUMBER|#)", r"\bDL\s*(NO|NUMBER|#)",
        r"\bDLN\b",
        r"STUDENT\s*(ID|NO|NUMBER)",
        r"(REGISTRATION|REG|ENROL?MENT|ROLL|ADMISSION|EMPLOYEE)\s*(NO|NUMBER|ID|#)",
        r"\bUSN\b", r"\bSSN\b", r"\bID\b",
    ]),
    ("full_name", [
        r"FULL\s*NAME", r"ELECTOR[A-Z'’]*\s*NAME", r"STUDENT\s*NAME",
        r"CANDIDATE\s*NAME", r"EMPLOYEE\s*NAME", r"HOLDER\s*NAME",
        r"NAME", r"SURNAME", r"GIVEN\s*NAME", r"HOLDER", r"BEARER",
    ]),
    ("sex", [r"\bSEX\b", r"GENDER"]),
    ("nationality", [r"NATIONALITY", r"COUNTRY\s*OF\s*CITIZENSHIP"]),
]

FIELD_LABELS = {
    "full_name": "Name",
    "id_number": "ID number",
    "date_of_birth": "Date of birth",
    "date_of_expiry": "Date of expiry",
    "sex": "Sex",
    "nationality": "Nationality",
}

MONTHS = {
    "JAN": 1, "JANUARY": 1, "FEB": 2, "FEBRUARY": 2, "MAR": 3, "MARCH": 3,
    "APR": 4, "APRIL": 4, "MAY": 5, "JUN": 6, "JUNE": 6, "JUL": 7, "JULY": 7,
    "AUG": 8, "AUGUST": 8, "SEP": 9, "SEPT": 9, "SEPTEMBER": 9, "OCT": 10,
    "OCTOBER": 10, "NOV": 11, "NOVEMBER": 11, "DEC": 12, "DECEMBER": 12,
}

# OCR engines routinely swap glyphs inside numeric fields.
_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "S": "5", "B": "8", "G": "6", "Z": "2"})


def _fix_digits(token: str) -> str:
    return token.translate(_DIGIT_FIX)


def parse_date(text: str) -> Optional[str]:
    """Parse a printed date into ``YYYY-MM-DD``; ``None`` when unparseable.

    Day-first is assumed for all-numeric dates (the common convention on
    national ID cards); an unambiguous day/month pair overrides that.
    """
    if not text:
        return None
    raw = re.sub(r"\s+", " ", text).strip().upper()

    # 1961-08-04 / 1961.08.04
    m = re.search(r"\b(19\d{2}|20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})\b", raw)
    if m:
        return _iso(int(m.group(1)), int(m.group(2)), int(m.group(3)))

    # Digits are matched loosely so an OCR glyph swap ("O4" for "04") still
    # parses; month names stay strict so "AUG" is never mangled.
    day = r"[0-9OIlSBGZol]{1,2}"

    # 04 AUG 1961  |  04-AUG-61
    m = re.search(
        r"\b(" + day + r")[-\s/](" + "|".join(MONTHS) + r")\.?[-\s/,]+(\d{2,4})\b",
        raw,
    )
    if m:
        return _iso(_year(m.group(3)), MONTHS[m.group(2)], int(_fix_digits(m.group(1))))

    # AUG 04, 1961
    m = re.search(
        r"\b(" + "|".join(MONTHS) + r")\.?[-\s/]+(" + day + r"),?[-\s/]+(\d{2,4})\b",
        raw,
    )
    if m:
        return _iso(_year(m.group(3)), MONTHS[m.group(1)], int(_fix_digits(m.group(2))))

    # 04/08/1961 or 04-08-61
    m = re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})\b", raw)
    if m:
        first = int(_fix_digits(m.group(1)))
        second = int(_fix_digits(m.group(2)))
        if first > 12 >= second:
            day, month = first, second
        elif second > 12 >= first:
            month, day = first, second
        else:
            day, month = first, second  # day-first
        return _iso(_year(m.group(3)), month, day)

    return None


def _year(token: str) -> int:
    token = _fix_digits(token)
    if len(token) == 2:
        value = int(token)
        return 1900 + value if value >= 26 else 2000 + value
    return int(token)


def _iso(year: int, month: int, day: int) -> Optional[str]:
    if not (1 <= month <= 12 and 1 <= day <= 31 and 1900 <= year <= 2999):
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


def is_expired(date_iso: Optional[str], today_iso: Optional[str] = None) -> Optional[bool]:
    """``True`` when the card has expired, ``None`` when it cannot be judged."""
    if not date_iso:
        return None
    today = today_iso or _today_iso()
    return date_iso < today


# --------------------------------------------------------------------------- #
# Structured results
# --------------------------------------------------------------------------- #
@dataclass
class CardFields:
    """The identity data read off the card."""

    full_name: Optional[str] = None
    id_number: Optional[str] = None
    date_of_birth: Optional[str] = None
    date_of_expiry: Optional[str] = None
    sex: Optional[str] = None
    nationality: Optional[str] = None
    raw_lines: list[str] = dc_field(default_factory=list)

    def as_dict(self) -> dict:
        return {key: getattr(self, key) for key in FIELD_LABELS}

    def missing(self) -> list[str]:
        return [
            FIELD_LABELS[key]
            for key in ("full_name", "id_number")
            if not getattr(self, key)
        ]

    def label(self, key: str) -> str:
        value = getattr(self, key)
        return value or "-"


@dataclass
class CardScan:
    """Everything one pass over a card image produced."""

    fields: CardFields
    portrait: Optional[np.ndarray] = None
    portrait_face: Optional[DetectedFace] = None
    faces: list[DetectedFace] = dc_field(default_factory=list)
    warnings: list[str] = dc_field(default_factory=list)
    elapsed: float = 0.0

    @property
    def found_portrait(self) -> bool:
        return self.portrait is not None


# --------------------------------------------------------------------------- #
# Reading order
# --------------------------------------------------------------------------- #
def _reading_order(entries: list[tuple[str, float, tuple]]) -> list[str]:
    """Sort OCR boxes into human reading order (rows top-down, then left-right)."""
    prepared = []
    for text, score, box in entries:
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        prepared.append(
            (sum(ys) / len(ys), sum(xs) / len(xs), max(ys) - min(ys), text, score)
        )
    prepared.sort(key=lambda item: (item[0], item[1]))

    rows: list[list[tuple]] = []
    for item in prepared:
        centre_y, _, height, _, _ = item
        tolerance = max(height, 8.0) * 0.6
        if rows and abs(centre_y - rows[-1][0][0]) <= tolerance:
            rows[-1].append(item)
        else:
            rows.append([item])

    ordered: list[str] = []
    for row in rows:
        for item in sorted(row, key=lambda entry: entry[1]):
            text = re.sub(r"\s+", " ", item[3]).strip()
            if text:
                ordered.append(text)
    return ordered


def _match_label(line: str) -> tuple[Optional[str], Optional[str]]:
    """Return ``(field, inline_value)`` for a label line; ``(None, None)`` if it is not one.

    ``inline_value`` is ``''`` when the value sits on the following line.
    """
    cleaned = re.sub(r"^\s*\d{1,2}[\.\)]\s*", "", line).strip()
    for field_name, patterns in LABEL_RULES:
        for pattern in patterns:
            match = re.match(
                r"\s*(?:" + pattern + r")(?![A-Za-z0-9])\s*", cleaned, re.IGNORECASE
            )
            if not match:
                continue
            tail = cleaned[match.end():]
            tail = re.sub(r"^[\s:;,\-–—#()\[\]]+\s*", "", tail).strip()
            return field_name, tail
    return None, None


def _looks_like_value(text: str) -> bool:
    """A candidate field value must contain something beyond punctuation."""
    return bool(re.search(r"[A-Za-z0-9]", text))


_ID_PATTERNS = (
    # 4471-9938-2210, DL-0420110149646, ABC1234567, A1234567, S-1001
    re.compile(r"\b(?=[A-Z0-9/\-]{6,24}\b)[A-Z]{0,3}[\- ]?\d[\d\-/]{4,20}\d\b"),
    # PAN: ABCDE1234F
    re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    # Aadhaar-style digit groups: 1234 5678 9012
    re.compile(r"\b(?=(?:\D*\d){7,})\d{2,5}(?:[ \-]\d{2,5}){2,4}\b"),
    # Any other alphanumeric token that has enough digits
    re.compile(r"\b[A-Z0-9][A-Z0-9/\-]{4,23}\b"),
)
_ALPHA_NAME = re.compile(r"^[A-Za-z][A-Za-z'’.\-]+(?:\s+[A-Za-z][A-Za-z'’.\-]+){1,}$")
_DATE_TOKEN = re.compile(r"^\d{1,2}[A-Z]{3,9}\d{2,4}$")
_NAME_NOISE = re.compile(
    r"\b(REPUBLIC|GOVERNMENT|GOVT|INDIA|IDENTITY|IDENTIFICATION|AUTHORITY|"
    r"AADHAAR|AADHAR|UIDAI|ELECTION|COMMISSION|DEPARTMENT|CARD|LICEN[CS]E|"
    r"PASSPORT|UNIQUE|PERMANENT|ACCOUNT|INCOME|TAX|SIGNATURE)\b",
    re.IGNORECASE,
)


def _is_date_token(token: str) -> bool:
    return bool(parse_date(token) or _DATE_TOKEN.match(token.upper()))


def _id_from_line(line: str) -> Optional[str]:
    """Find an ID-number token in one OCR line (used when no label was read)."""
    for index, pattern in enumerate(_ID_PATTERNS):
        for match in pattern.finditer(line):
            token = match.group(0)
            digits = sum(ch.isdigit() for ch in token)
            need = 8 if index == 2 else 4
            if digits < need or _is_date_token(token):
                continue
            return token
    return None


def _looks_like_id(text: str) -> bool:
    """True when a line can plausibly be an ID number (not a name or a date)."""
    if not text or not _looks_like_value(text):
        return False
    compact = re.sub(r"[\s\-/.#]+", "", text)
    if not (4 <= len(compact) <= 32) or not any(ch.isdigit() for ch in compact):
        return False
    if _is_date_token(text.strip()):
        return False
    long_words = [
        word for word in re.split(r"\s+", text.strip())
        if len(word) >= 4 and word.isalpha()
    ]
    return not long_words


_FIELD_WEIGHTS = {
    "id_number": 5,
    "full_name": 4,
    "date_of_birth": 3,
    "date_of_expiry": 3,
    "sex": 1,
    "nationality": 1,
}


def _field_score(fields: CardFields, labelled: set[str]) -> int:
    """Rank one OCR pass: labelled fields beat fallback guesses."""
    score = 0
    for key, weight in _FIELD_WEIGHTS.items():
        if getattr(fields, key):
            score += weight + (6 if key in labelled else 0)
    return score


def _enhanced_for_ocr(img: np.ndarray) -> np.ndarray:
    """Enlarged, contrast-boosted copy of the card for a second OCR attempt."""
    height, width = img.shape[:2]
    longest = max(height, width, 1)
    out = img
    if longest < 1600:
        factor = min(2.5, 1600.0 / longest)
        if factor > 1.05:
            out = cv2.resize(
                out, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC
            )
    try:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lightness, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        lightness = clahe.apply(lightness)
        out = cv2.cvtColor(
            cv2.merge((lightness, a_channel, b_channel)), cv2.COLOR_LAB2BGR
        )
    except cv2.error:
        pass
    return out


class CardReader:
    """OCR + portrait extraction for a single ID card image."""

    def __init__(self, face_engine: Optional[FaceEngine] = None, ocr=None) -> None:
        self.face_engine = face_engine or FaceEngine()
        self._ocr = ocr

    def _run_ocr(self, image: np.ndarray):
        engine = self._ocr or get_ocr()
        return engine(image)

    @staticmethod
    def _ocr_entries(result) -> list[tuple[str, float, tuple]]:
        """Turn a RapidOCR result into ``(text, score, box)`` entries."""
        entries: list[tuple[str, float, tuple]] = []
        if result is None:
            return entries
        boxes = result.boxes if result.boxes is not None else []
        texts = result.txts or []
        scores = result.scores or []
        for index, text in enumerate(texts):
            score = float(scores[index]) if index < len(scores) else 1.0
            if score < config.OCR_MIN_LINE_SCORE or not str(text).strip():
                continue
            box = boxes[index] if index < len(boxes) else None
            if box is None:
                box = (
                    (0, index * 10), (1, index * 10),
                    (1, index * 10 + 8), (0, index * 10 + 8),
                )
            entries.append((str(text), score, box))
        return entries

    @staticmethod
    def _ocr_views(img: np.ndarray):
        """Yield the card image plus fallback views, best first.

        The first pass is the image as given, which is enough for a clear,
        upright card. If the important fields are still missing, later passes
        try an enlarged, contrast-boosted copy and the other three
        orientations (portrait photos and upside-down phones are common).
        """
        height, width = img.shape[:2]
        yield img
        if height > width:
            yield cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            yield cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        yield _enhanced_for_ocr(img)
        yield cv2.rotate(img, cv2.ROTATE_180)
        if height <= width:
            yield cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            yield cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

    # ------------------------------------------------------------------ #
    def scan(self, image) -> CardScan:
        started = time.time()
        img = load_image(image)
        warnings: list[str] = []

        best: Optional[tuple[int, np.ndarray, list, CardFields]] = None
        for view in self._ocr_views(img):
            entries = self._ocr_entries(self._run_ocr(view))
            lines = _reading_order(entries)
            fields, labelled = self._parse_fields(lines)
            fields.raw_lines = lines
            score = _field_score(fields, labelled)
            if best is None or score > best[0]:
                best = (score, view, entries, fields)
            if "id_number" in labelled and "full_name" in labelled:
                break

        if best is None:
            best = (0, img, [], CardFields())
        _, view, entries, fields = best
        lines = fields.raw_lines

        if not lines:
            warnings.append("No text could be read from the card.")
        if not fields.id_number:
            warnings.append("ID number could not be read.")
        if not fields.full_name:
            warnings.append("Name could not be read.")
        low_confidence = [score for _, score, _ in entries if score < config.OCR_MIN_SCORE]
        if entries and len(low_confidence) > len(entries) / 2:
            warnings.append("OCR confidence is low; check the captured image.")

        portrait, portrait_face, faces = self._extract_portrait(view, warnings)

        return CardScan(
            fields=fields,
            portrait=portrait,
            portrait_face=portrait_face,
            faces=faces,
            warnings=warnings,
            elapsed=time.time() - started,
        )

    # ------------------------------------------------------------------ #
    def _parse_fields(self, lines: list[str]) -> tuple[CardFields, set[str]]:
        """Extract fields and the set of fields that came from a printed label."""
        fields = CardFields()
        values: dict[str, str] = {}
        labelled: set[str] = set()
        pending: Optional[str] = None
        consumed: set[str] = set()

        for line in lines:
            label, inline = _match_label(line)
            if label is not None:
                usable = bool(inline) and _looks_like_value(inline)
                if usable and label == "id_number":
                    usable = _looks_like_id(inline)
                if usable:
                    if label not in values:
                        values[label] = inline
                        labelled.add(label)
                        consumed.add(line)
                    pending = None
                else:
                    pending = label
                continue
            if pending and _looks_like_value(line):
                if pending == "id_number" and not _looks_like_id(line):
                    pending = None
                    continue
                if pending not in values:
                    values[pending] = line
                    labelled.add(pending)
                    consumed.add(line)
                pending = None

        for key in ("date_of_birth", "date_of_expiry", "id_number", "full_name", "sex", "nationality"):
            if key not in values:
                fallback = self._fallback_for(key, lines, consumed)
                if fallback:
                    values[key] = fallback
                    consumed.add(fallback)

        fields.full_name = _clean_name(values.get("full_name"))
        fields.id_number = _clean_id(values.get("id_number"))
        fields.date_of_birth = parse_date(values.get("date_of_birth", ""))
        fields.date_of_expiry = parse_date(values.get("date_of_expiry", ""))
        sex = values.get("sex")
        fields.sex = sex[:12] if sex else None
        fields.nationality = values.get("nationality")
        return fields, labelled

    def _extract_fields(self, lines: list[str]) -> CardFields:
        fields, _ = self._parse_fields(lines)
        return fields

    @staticmethod
    def _fallback_for(key: str, lines: list[str], consumed: set[str]) -> Optional[str]:
        candidates = [line for line in lines if line not in consumed]
        if key == "id_number":
            for line in candidates:
                if _match_label(line)[0] is not None:
                    continue
                token = _id_from_line(line)
                if token:
                    return token
            return None
        if key in ("date_of_birth", "date_of_expiry"):
            for line in candidates:
                if _match_label(line)[0] is not None:
                    continue
                if parse_date(line):
                    return line
            return None
        if key == "full_name":
            for line in candidates:
                if _match_label(line)[0] is not None:
                    continue
                if _NAME_NOISE.search(line):
                    continue
                if _ALPHA_NAME.match(line) and not parse_date(line):
                    return line
            return None
        return None

    # ------------------------------------------------------------------ #
    def _extract_portrait(
        self, img: np.ndarray, warnings: list[str]
    ) -> tuple[Optional[np.ndarray], Optional[DetectedFace], list[DetectedFace]]:
        try:
            faces = self.face_engine.detect(img)
        except FaceError:
            faces = []
        if not faces:
            warnings.append("No portrait found on the card image.")
            return None, None, []

        usable = [f for f in faces if min(f.w, f.h) >= config.MIN_CARD_FACE_PX]
        pool = usable or faces
        # Highest detection score wins (the printed portrait is the clear,
        # frontal face); area breaks ties.
        portrait_face = max(pool, key=lambda f: (f.score, f.area))
        portrait = self.face_engine.crop(img, portrait_face)
        if len(faces) > 1:
            warnings.append(
                f"{len(faces)} faces visible in the card image; the clearest one was "
                f"used as the printed portrait. Confirm it in the preview."
            )
        return portrait, portrait_face, faces


def _clean_name(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    text = re.sub(r"\s+", " ", value).strip(" .,:;-")
    text = re.sub(r"^[^A-Za-z]+", "", text)
    return text or None


def _clean_id(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    text = re.sub(r"\s+", " ", value).strip(" .,:;,-#")
    digits = sum(ch.isdigit() for ch in text)
    letters = sum(ch.isalpha() for ch in text)
    # OCR engines swap O/0, I/1, S/5 and so on. Fix them only when the
    # value is almost all digits, so real letter prefixes (S-1001) stay.
    if digits >= 4 and digits >= 6 * max(letters, 1):
        text = _fix_digits(text)
    text = re.sub(r"\s+", "", text).strip(" .,:;-").upper()
    return text or None
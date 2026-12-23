"""QR code reading and student-data parsing.

The QR code on a student card usually holds the student ID number, and often
the name and the dates as well. This module reads that payload with OpenCV's
built-in QR decoder (no extra package, no network) and turns it into the same
field names the rest of the app uses.

Supported payload shapes:

* JSON:            ``{"id_number": "S-1001", "full_name": "Asha Rao"}``
* URL with query:  ``https://school.example/id?id_number=S-1001&name=Asha+Rao``
* key=value pairs: ``id_number=S-1001; name=Asha Rao``
* plain ID:        ``S-1001``
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field as dc_field
from typing import Optional
from urllib.parse import parse_qsl, urlsplit

import cv2
import numpy as np

from .idcard import parse_date
from .util import load_image


class QRCodeError(RuntimeError):
    """The image could not be read or held no usable QR code."""


# --------------------------------------------------------------------------- #
# Payload
# --------------------------------------------------------------------------- #
@dataclass
class QRPayload:
    """The student data carried by one QR code."""

    raw: str
    id_number: Optional[str] = None
    full_name: Optional[str] = None
    date_of_birth: Optional[str] = None
    date_of_expiry: Optional[str] = None
    extra: dict[str, str] = dc_field(default_factory=dict)

    def label(self, key: str) -> str:
        value = getattr(self, key, None)
        return value or "-"

    def missing(self) -> list[str]:
        return [
            label
            for key, label in (
                ("id_number", "ID number"),
                ("full_name", "Name"),
            )
            if not getattr(self, key)
        ]

    def as_dict(self) -> dict:
        return {
            "raw": self.raw,
            "id_number": self.id_number,
            "full_name": self.full_name,
            "date_of_birth": self.date_of_birth,
            "date_of_expiry": self.date_of_expiry,
            "extra": dict(self.extra),
        }


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #
def decode_qr(image) -> list[str]:
    """Return every QR payload found in the image; empty list when there is none.

    Small or slightly blurred codes are retried once on an upscaled copy, which
    is what usually makes a phone-photo of a card readable.
    """
    img = load_image(image)
    payloads = _decode_once(img)
    if payloads:
        return payloads
    bigger = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    return _decode_once(bigger)


def _decode_with(detector, img: np.ndarray) -> list[str]:
    try:
        ok, decoded, _points, _ = detector.detectAndDecodeMulti(img)
        if ok and decoded:
            found = [str(text).strip() for text in decoded if str(text).strip()]
            if found:
                return found
    except cv2.error:
        pass
    try:
        text, _points, _ = detector.detectAndDecode(img)
        if text and text.strip():
            return [text.strip()]
    except cv2.error:
        pass
    return []


def _decode_once(img: np.ndarray) -> list[str]:
    detectors = [cv2.QRCodeDetector()]
    aruco = getattr(cv2, "QRCodeDetectorAruco", None)
    if aruco is not None:
        try:
            detectors.append(aruco())
        except Exception:
            pass
    for detector in detectors:
        found = _decode_with(detector, img)
        if found:
            return found
    return []


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
_ID_KEYS = (
    "id_number", "id_no", "idno", "id", "student_id", "studentid",
    "student_number", "roll_no", "roll_number", "registration_number",
    "reg_no", "enrollment_no", "enrolment_no", "matric_no",
    "matriculation_number", "admission_no", "admission_number",
)
_NAME_KEYS = (
    "full_name", "name", "student_name", "student", "holder", "bearer",
    "display_name",
)
_DOB_KEYS = (
    "date_of_birth", "dob", "birth_date", "birthdate", "born", "birthday",
)
_EXPIRY_KEYS = (
    "date_of_expiry", "expiry", "expiry_date", "expires", "valid_until",
    "valid_thru", "valid_through", "valid_to",
)

_PLAIN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-_/.]{2,}$")


def _norm_key(key: str) -> str:
    return re.sub(r"[\s\-]+", "_", str(key).strip().lower())


def _pick(data: dict[str, str], keys: tuple[str, ...]) -> Optional[str]:
    for key in keys:
        value = data.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _clean_name(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    text = re.sub(r"\s+", " ", value).strip(" .,:;-")
    return text or None


def _clean_id(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    text = re.sub(r"\s+", "", value).strip(" .,:;-").upper()
    return text or None


def _as_pairs(raw: str) -> dict[str, str]:
    """Parse ``a=1&b=2``, ``a=1; b=2`` or ``a: 1`` lines into a flat dict."""
    pairs: dict[str, str] = {}
    for chunk in re.split(r"[&;\n\r]+", raw):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" in chunk:
            key, _, value = chunk.partition("=")
        elif ":" in chunk:
            key, _, value = chunk.partition(":")
        else:
            continue
        key = _norm_key(key)
        value = value.strip().strip('"').strip("'")
        if key and value:
            pairs.setdefault(key, value)
    return pairs


def parse_payload(raw: str) -> QRPayload:
    """Turn one decoded QR string into a :class:`QRPayload`.

    Never raises: an unrecognised payload keeps ``raw`` and leaves the fields
    empty, so the caller can report exactly what the code held.
    """
    text = (raw or "").strip()
    payload = QRPayload(raw=text)
    if not text:
        return payload

    data: dict[str, str] = {}

    # 1. JSON object
    if text.startswith("{"):
        try:
            loaded = json.loads(text)
        except ValueError:
            loaded = None
        if isinstance(loaded, dict):
            for key, value in loaded.items():
                if isinstance(value, (str, int, float)):
                    data[_norm_key(key)] = str(value).strip()

    # 2. URL with a query string
    if not data and ("?" in text or "://" in text):
        try:
            query = urlsplit(text).query
        except ValueError:
            query = ""
        if query:
            for key, value in parse_qsl(query, keep_blank_values=False):
                data.setdefault(_norm_key(key), value.strip())

    # 3. key=value pairs
    if not data:
        data = _as_pairs(text)

    payload.id_number = _clean_id(_pick(data, _ID_KEYS))
    payload.full_name = _clean_name(_pick(data, _NAME_KEYS))

    dob_raw = _pick(data, _DOB_KEYS)
    if dob_raw:
        payload.date_of_birth = parse_date(dob_raw)
        if not payload.date_of_birth:
            payload.extra["date_of_birth_raw"] = dob_raw

    expiry_raw = _pick(data, _EXPIRY_KEYS)
    if expiry_raw:
        payload.date_of_expiry = parse_date(expiry_raw)
        if not payload.date_of_expiry:
            payload.extra["date_of_expiry_raw"] = expiry_raw

    # 4. A bare ID number
    if not payload.id_number and not data and _PLAIN_ID.match(text):
        payload.id_number = _clean_id(text)

    for key, value in data.items():
        if key not in _ID_KEYS + _NAME_KEYS + _DOB_KEYS + _EXPIRY_KEYS:
            payload.extra.setdefault(key, value)

    return payload


# --------------------------------------------------------------------------- #
# Comparison helpers
# --------------------------------------------------------------------------- #
def same_name(left: Optional[str], right: Optional[str]) -> Optional[bool]:
    """``True``/``False`` when both names exist, ``None`` when one is missing."""
    if not left or not right:
        return None
    def norm(value: str) -> str:
        value = re.sub(r"[^A-Za-z0-9 ]+", " ", value).lower()
        return re.sub(r"\s+", " ", value).strip()
    return norm(left) == norm(right)


def same_id(left: Optional[str], right: Optional[str]) -> Optional[bool]:
    if not left or not right:
        return None
    def norm(value: str) -> str:
        return re.sub(r"[^A-Za-z0-9]+", "", value).upper()
    return norm(left) == norm(right)

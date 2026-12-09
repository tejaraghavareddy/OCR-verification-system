"""QR code reading and student-data checks."""

from __future__ import annotations

import numpy as np
import pytest

from idverify.qrcode import decode_qr, parse_payload, same_id, same_name

cv2 = pytest.importorskip("cv2")


def make_qr(text: str, path):
    """Render ``text`` as a QR code PNG and return the path."""
    encoder = cv2.QRCodeEncoder_create()
    code = encoder.encode(text)
    code = cv2.copyMakeBorder(code, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    code = cv2.resize(code, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(path), code)
    return path


def add_student(system, **overrides):
    from idverify.store import Person

    values = dict(
        id_number="S-1001",
        full_name="Asha Rao",
        date_of_birth="2000-01-01",
        date_of_expiry="2030-12-31",
        embedding=np.zeros(128, dtype=np.float32),
    )
    values.update(overrides)
    return system.store.upsert_person(Person(**values))


# --------------------------------------------------------------------------- #
# Decoding and parsing
# --------------------------------------------------------------------------- #
def test_decode_json_payload(tmp_path):
    path = make_qr(
        '{"id_number": "S-1001", "full_name": "Asha Rao", '
        '"date_of_birth": "2000-01-01", "date_of_expiry": "2030-12-31"}',
        tmp_path / "qr.png",
    )
    codes = decode_qr(path)
    assert len(codes) == 1
    payload = parse_payload(codes[0])
    assert payload.id_number == "S-1001"
    assert payload.full_name == "Asha Rao"
    assert payload.date_of_birth == "2000-01-01"
    assert payload.date_of_expiry == "2030-12-31"


def test_decode_plain_id(tmp_path):
    path = make_qr("S-1001", tmp_path / "qr.png")
    payload = parse_payload(decode_qr(path)[0])
    assert payload.id_number == "S-1001"
    assert payload.full_name is None


def test_parse_url_payload():
    payload = parse_payload(
        "https://school.example/verify?id_number=S-1001&name=Asha+Rao"
    )
    assert payload.id_number == "S-1001"
    assert payload.full_name == "Asha Rao"


def test_parse_key_value_payload():
    payload = parse_payload("id_number=S-1001; name=Asha Rao; dob=01 JAN 2000")
    assert payload.id_number == "S-1001"
    assert payload.full_name == "Asha Rao"
    assert payload.date_of_birth == "2000-01-01"


def test_parse_unreadable_payload_keeps_raw():
    payload = parse_payload("hello world")
    assert payload.raw == "hello world"
    assert payload.id_number is None


def test_decode_blank_image_returns_nothing(tmp_path):
    blank = np.full((300, 300, 3), 255, dtype=np.uint8)
    path = tmp_path / "blank.png"
    cv2.imwrite(str(path), blank)
    assert decode_qr(path) == []


def test_comparison_helpers():
    assert same_id("s-1001", "S1001") is True
    assert same_id("S-1001", "S-2002") is False
    assert same_id(None, "S-1001") is None
    assert same_name("Asha  Rao", "asha rao") is True
    assert same_name("Asha Rao", "Bina Rao") is False


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
def test_qr_matches_record(system, tmp_path):
    add_student(system)
    path = make_qr(
        '{"id_number": "S-1001", "full_name": "Asha Rao", '
        '"date_of_birth": "2000-01-01"}',
        tmp_path / "qr.png",
    )
    result = system.verify_qr(path)
    assert result.verdict == "VERIFIED"
    assert "Name" in result.matched
    assert result.person is not None


def test_qr_name_mismatch_rejected(system, tmp_path):
    add_student(system)
    path = make_qr(
        '{"id_number": "S-1001", "full_name": "Someone Else"}',
        tmp_path / "qr.png",
    )
    result = system.verify_qr(path)
    assert result.verdict == "REJECTED"
    assert any("Name mismatch" in reason for reason in result.reasons)


def test_qr_unknown_id_needs_review(system, tmp_path):
    path = make_qr('{"id_number": "S-9999", "full_name": "Asha Rao"}', tmp_path / "qr.png")
    result = system.verify_qr(path)
    assert result.verdict == "REVIEW"
    assert result.person is None


def test_qr_missing_code_rejected(system, tmp_path):
    blank = np.full((300, 300, 3), 255, dtype=np.uint8)
    path = tmp_path / "blank.png"
    cv2.imwrite(str(path), blank)
    result = system.verify_qr(path)
    assert result.verdict == "REJECTED"
    assert any("No QR code" in reason for reason in result.reasons)


def test_qr_expired_rejected(system, tmp_path):
    add_student(system, date_of_expiry="2001-01-01")
    path = make_qr('{"id_number": "S-1001", "full_name": "Asha Rao"}', tmp_path / "qr.png")
    result = system.verify_qr(path)
    assert result.verdict == "REJECTED"
    assert any("expired" in reason.lower() for reason in result.reasons)


def test_qr_cross_check_with_card(system, tmp_path, make_card):
    add_student(system, full_name="Sample Student", date_of_birth="2000-01-01")
    card = make_card("card.png", id_number="S-1001")
    path = make_qr(
        '{"id_number": "S-1001", "full_name": "Sample Student"}',
        tmp_path / "qr.png",
    )
    result = system.verify_qr(path, card)
    assert result.verdict == "VERIFIED"
    assert result.card_fields is not None
    assert "Card name" in result.matched


def test_qr_card_mismatch_rejected(system, tmp_path, make_card):
    add_student(system, full_name="Sample Student", date_of_birth="2000-01-01")
    card = make_card("card.png", id_number="S-1001")
    path = make_qr(
        '{"id_number": "S-1001", "full_name": "Different Person"}',
        tmp_path / "qr.png",
    )
    result = system.verify_qr(path, card)
    assert result.verdict == "REJECTED"


def test_qr_attempt_is_logged(system, tmp_path):
    add_student(system)
    path = make_qr('{"id_number": "S-1001", "full_name": "Asha Rao"}', tmp_path / "qr.png")
    system.verify_qr(path)
    entries = system.history(10)
    assert entries and entries[0].source == "qr"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli_qr_exit_codes(tmp_path, system):
    from idverify.cli import main

    add_student(system)
    home = str(system.home)
    good = make_qr('{"id_number": "S-1001", "full_name": "Asha Rao"}', tmp_path / "good.png")
    bad = make_qr('{"id_number": "S-1001", "full_name": "Other"}', tmp_path / "bad.png")
    assert main(["--home", home, "qr", "--image", str(good)]) == 0
    assert main(["--home", home, "qr", "--image", str(bad)]) == 1
    assert main(["--home", home, "qr"]) == 3

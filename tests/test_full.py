"""Broad coverage tests: utilities, camera, face engine, engine rules, store
migration, QR/date edge cases, attendance capture flow and every CLI command."""

from __future__ import annotations

import csv
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest

from idverify import config, util
from idverify.attend import _live_session
from idverify.camera import Camera, CameraError
from idverify.engine import (
    QRVerificationResult,
    REJECTED,
    REVIEW,
    VERIFIED,
    EnrollError,
    IdentitySystem,
    VerificationResult,
)
from idverify.face import (
    FaceEngine,
    FaceError,
    FaceQualityError,
    ModelMissingError,
)
from idverify.idcard import (
    CardFields,
    CardReader,
    _clean_id,
    _match_label,
    is_expired,
    parse_date,
)
from idverify.qrcode import decode_qr, parse_payload
from idverify.store import (
    AttendanceLog,
    Person,
    Store,
    VerificationLog,
)
from tests.conftest import BIDEN, OBAMA

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_qr(text: str, path) -> Path:
    encoder = cv2.QRCodeEncoder_create()
    code = encoder.encode(text)
    code = cv2.copyMakeBorder(code, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    code = cv2.resize(code, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(path), code)
    return Path(path)


def blank_png(path) -> Path:
    image = np.full((300, 300, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(path), image)
    return Path(path)


def corrupt_png(tmp_path) -> Path:
    path = tmp_path / "corrupt.png"
    path.write_bytes(b"this is not an image")
    return path


def add_student(store: Store, **overrides) -> Person:
    values = dict(
        id_number="S-1001",
        full_name="Asha Rao",
        date_of_birth="2000-01-01",
        date_of_expiry="2030-12-31",
        embedding=np.zeros(128, dtype=np.float32),
    )
    values.update(overrides)
    return store.upsert_person(Person(**values))


def attendance_row(**overrides) -> AttendanceLog:
    values = dict(
        created_at=util.now_iso(),
        result="VERIFIED",
        id_number="S-1001",
        full_name="Asha Rao",
        enrolled=True,
        live_vs_card=0.9,
        live_vs_enrolled=0.91,
        card_expired=False,
        reasons=["ok"],
        warnings=[],
    )
    values.update(overrides)
    return AttendanceLog(**values)


class FakeCapture:
    """An OpenCV capture that never opens."""

    def __init__(self, *args, **kwargs) -> None:
        self.released = False

    def isOpened(self) -> bool:
        return False

    def release(self) -> None:
        self.released = True


class FakeCamera:
    """Camera stand-in that returns prepared frames for the attend flow."""

    def __init__(self, frames) -> None:
        self._frames = list(frames)
        self.reads = 0

    def read(self):
        self.reads += 1
        return self._frames.pop(0)


class FakeSystem:
    """Engine stand-in that returns a preset verification result."""

    def __init__(self, store: Store, result: VerificationResult) -> None:
        self.store = store
        self._result = result
        self.verify_calls = 0

    def verify(self, card_image, live_image) -> VerificationResult:
        self.verify_calls += 1
        return self._result

    def enroll(self, card_image, live_image):
        raise AssertionError("enroll must not be called here")


# --------------------------------------------------------------------------- #
# util.py
# --------------------------------------------------------------------------- #
def test_util_today_and_now_iso():
    assert util.today_iso() == datetime.now(timezone.utc).strftime("%Y-%m-%d")
    parsed = datetime.fromisoformat(util.now_iso())
    assert parsed.tzinfo is not None
    assert parsed.microsecond == 0


def test_util_image_io_round_trip(tmp_path):
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    image[:, :, 0] = 200
    target = tmp_path / "фото тест.png"  # non-ASCII path
    assert util.save_image(target, image) == target
    loaded = util.load_image(target)
    assert loaded.shape == (40, 60, 3)
    assert int(loaded[0, 0, 0]) == 200

    # Grayscale and BGRA are normalised to 3-channel BGR.
    gray = util.load_image(np.full((10, 12), 128, dtype=np.uint8))
    assert gray.shape == (10, 12, 3)
    bgra = util.load_image(np.zeros((10, 12, 4), dtype=np.uint8))
    assert bgra.shape == (10, 12, 3)

    # Arrays pass through unchanged.
    assert util.load_image(image) is image


def test_util_image_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        util.load_image(tmp_path / "missing.png")
    with pytest.raises(ValueError):
        util.load_image(corrupt_png(tmp_path))


def test_util_ensure_dir(tmp_path):
    target = tmp_path / "a" / "b"
    assert util.ensure_dir(target) == target
    assert target.is_dir()


# --------------------------------------------------------------------------- #
# camera.py
# --------------------------------------------------------------------------- #
def test_camera_without_device_raises_clean_error(monkeypatch):
    monkeypatch.setattr("idverify.camera.cv2.VideoCapture", FakeCapture)
    cam = Camera(0)
    assert cam.is_open is False
    with pytest.raises(CameraError):
        cam.open()
    with pytest.raises(CameraError):
        cam.read()
    assert cam.stream_frame() is None
    cam.stop_stream()
    cam.release()
    cam.release()  # idempotent


def test_camera_stream_helpers_without_device(monkeypatch):
    monkeypatch.setattr("idverify.camera.cv2.VideoCapture", FakeCapture)
    cam = Camera(0)
    with pytest.raises(CameraError):
        cam.start_stream()
    with pytest.raises(CameraError):
        with cam:
            pass


# --------------------------------------------------------------------------- #
# config.py
# --------------------------------------------------------------------------- #
def test_config_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv(config.ENV_HOME, str(tmp_path / "data"))
    assert config.home_dir() == tmp_path / "data"
    monkeypatch.setenv(config.ENV_MODELS, str(tmp_path / "models"))
    assert config.models_dir() == tmp_path / "models"
    monkeypatch.delenv(config.ENV_MODELS)
    assert config.models_dir() == ROOT / "models"


# --------------------------------------------------------------------------- #
# face.py
# --------------------------------------------------------------------------- #
def test_face_similarity_and_compare_bands(face_engine):
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([0.4, float(np.sqrt(1 - 0.16))], dtype=np.float32)  # cos = 0.4
    c = np.array([0.0, 1.0], dtype=np.float32)  # cos = 0.0
    assert face_engine.similarity(a, a) == pytest.approx(1.0)
    assert face_engine.similarity(a, c) == pytest.approx(0.0)
    assert face_engine.similarity(a, np.zeros(2, dtype=np.float32)) == 0.0
    assert face_engine.compare(a, a) == "accept"
    assert face_engine.compare(a, b) == "review"
    assert face_engine.compare(a, c) == "reject"


def test_face_best_match_and_cosine_all(face_engine):
    ref = np.array([1.0, 0.0], dtype=np.float32)
    assert face_engine.best_match(ref, []) == (-1, -1.0)
    index, score = face_engine.best_match(
        ref, [np.array([0.0, 1.0]), np.array([1.0, 0.0])]
    )
    assert index == 1 and score == pytest.approx(1.0)
    scores = face_engine.cosine_all(ref, [np.array([1.0, 0.0]), np.array([0.0, 1.0])])
    assert scores == pytest.approx([1.0, 0.0])


def test_face_liveness(face_engine, tmp_path):
    # Fewer than two frames: nothing to check, no error.
    assert face_engine.live_liveness([OBAMA]) is None

    # Two identical still frames give a confidence delta of 0 -> fail.
    still = cv2.imread(str(OBAMA))
    with pytest.raises(FaceQualityError):
        face_engine.live_liveness([still, still])

    # A frame with no face -> fail.
    empty = np.full((200, 200, 3), 255, dtype=np.uint8)
    with pytest.raises(FaceQualityError):
        face_engine.live_liveness([still, empty])


def test_face_missing_models(monkeypatch, tmp_path):
    monkeypatch.setenv(config.ENV_MODELS, str(tmp_path / "no-models"))
    with pytest.raises(ModelMissingError):
        FaceEngine()


def test_face_embedding_quality_and_crop(face_engine):
    embedded = face_engine.embed(OBAMA)
    assert embedded.detection_score >= config.MIN_DETECTION_SCORE
    assert embedded.face_count == 1
    cropped = face_engine.crop(OBAMA, embedded.face)
    assert cropped.size > 0
    assert face_engine.detect(cropped)
    with pytest.raises(FaceError):
        face_engine.embed(np.full((200, 200, 3), 255, dtype=np.uint8))


# --------------------------------------------------------------------------- #
# idcard.py
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "text,expected",
    [
        ("1 JAN 2026", "2026-01-01"),
        ("01-JAN-25", "2025-01-01"),
        ("01 JAN 30", "1930-01-01"),  # two-digit year >= 26 -> 19xx
        ("JANUARY 5, 2000", "2000-01-05"),
        ("2000.02.03", "2000-02-03"),
    ],
)
def test_parse_date_variants(text, expected):
    assert parse_date(text) == expected


def test_is_expired_boundaries():
    assert is_expired("2026-12-19", today_iso="2026-12-19") is False
    assert is_expired("2026-12-18", today_iso="2026-12-19") is True
    assert is_expired("2026-12-20", today_iso="2026-12-19") is False


def test_card_fields_helpers():
    empty = CardFields()
    assert empty.missing() == ["Name", "ID number"]
    assert empty.label("full_name") == "-"
    full = CardFields(full_name="A B", id_number="S-1", date_of_birth="2000-01-01")
    assert full.missing() == []
    assert full.label("full_name") == "A B"
    assert full.as_dict()["id_number"] == "S-1"


@pytest.mark.parametrize(
    "line,field",
    [
        ("AADHAAR NO: 1234 5678 9012", "id_number"),
        ("Aadhaar Number:", "id_number"),
        ("EPIC NO:", "id_number"),
        ("DL NO:", "id_number"),
        ("Permanent Account Number:", "id_number"),
        ("PASSPORT NO:", "id_number"),
        ("Elector's Name: Asha Rao", "full_name"),
    ],
)
def test_match_common_id_labels(line, field):
    assert _match_label(line)[0] == field


def test_clean_id_fixes_ocr_digit_swaps():
    assert _clean_id("4471-9938-221O") == "4471-9938-2210"
    assert _clean_id("s-1001") == "S-1001"
    assert _clean_id("1234 5678 9012") == "123456789012"
    assert _clean_id("") is None


def test_parse_fields_reads_aadhaar_style_card(face_engine):
    fields, _ = CardReader(face_engine)._parse_fields(
        [
            "GOVERNMENT OF INDIA",
            "Asha Rao",
            "DOB: 01/01/2000",
            "Aadhaar No. 1234 5678 9012",
            "Male",
        ]
    )
    assert fields.full_name == "Asha Rao"
    assert fields.id_number == "123456789012"
    assert fields.date_of_birth == "2000-01-01"


def test_parse_fields_reads_voter_and_pan_cards(face_engine):
    reader = CardReader(face_engine)
    voter, _ = reader._parse_fields(
        ["Elector's Name: Asha Rao", "EPIC No. ABC1234567"]
    )
    assert voter.full_name == "Asha Rao"
    assert voter.id_number == "ABC1234567"

    pan, _ = reader._parse_fields(
        ["Name: Asha Rao", "Permanent Account Number", "ABCDE1234F"]
    )
    assert pan.id_number == "ABCDE1234F"


def test_id_label_rejects_name_like_value(face_engine):
    fields, _ = CardReader(face_engine)._parse_fields(
        ["ID NUMBER:", "BARACK H. OBAMA", "NAME: Asha Rao"]
    )
    assert fields.full_name == "Asha Rao"
    assert fields.id_number is None


def test_scan_retries_other_views_when_fields_missing(face_engine, card_image):
    from types import SimpleNamespace

    class RetryOCR:
        def __init__(self):
            self.calls = 0

        def __call__(self, image):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(
                    txts=("4471-9938-2210", "ID NUMBER:"),
                    scores=(0.99, 0.99),
                    boxes=None,
                )
            return SimpleNamespace(
                txts=(
                    "NAME:", "Sample Student",
                    "ID NUMBER:", "4471-9938-2210",
                    "DATE OF BIRTH:", "01 JAN 2000",
                    "DATE OF EXPIRY:", "31 DEC 2030",
                ),
                scores=(0.99,) * 8,
                boxes=None,
            )

    ocr = RetryOCR()
    scan = CardReader(face_engine, ocr=ocr).scan(card_image)
    assert ocr.calls >= 2
    assert scan.fields.id_number == "4471-9938-2210"
    assert scan.fields.full_name == "Sample Student"


# --------------------------------------------------------------------------- #
# qrcode.py / engine QR rules
# --------------------------------------------------------------------------- #
def test_qr_parse_edges():
    payload = parse_payload("id: S-1001\nname: Asha Rao\ndob: not a date")
    assert payload.id_number == "S-1001"
    assert payload.full_name == "Asha Rao"
    assert payload.date_of_birth is None
    assert payload.extra["date_of_birth_raw"] == "not a date"
    assert payload.missing() == []
    assert payload.label("date_of_expiry") == "-"
    assert payload.as_dict()["id_number"] == "S-1001"

    assert parse_payload("").id_number is None
    assert parse_payload("AB").id_number is None  # too short for a plain ID
    assert parse_payload("https://example.test/no-query").id_number is None
    assert parse_payload("{not json").id_number is None


def test_qr_decode_multiple_codes_warns(system, tmp_path):
    add_student(system.store)
    add_student(system.store, id_number="S-2002", full_name="Other")
    first = cv2.imread(str(make_qr('{"id_number": "S-1001", "full_name": "Asha Rao"}', tmp_path / "a.png")))
    second = cv2.imread(str(make_qr('{"id_number": "S-2002", "full_name": "Other"}', tmp_path / "b.png")))
    height = max(first.shape[0], second.shape[0])
    canvas = np.full((height, first.shape[1] + second.shape[1], 3), 255, dtype=np.uint8)
    canvas[: first.shape[0], : first.shape[1]] = first
    canvas[: second.shape[0], first.shape[1]:] = second
    combined = tmp_path / "both.png"
    cv2.imwrite(str(combined), canvas)

    assert len(decode_qr(combined)) == 2
    result = system.verify_qr(combined)
    assert any("QR codes found" in warning for warning in result.warnings)
    # Detector order is not fixed; both codes point at matching records.
    assert result.verdict == VERIFIED


def test_qr_id_only_payload_warns_about_name(system, tmp_path):
    add_student(system.store)
    path = make_qr("S-1001", tmp_path / "id.png")
    result = system.verify_qr(path)
    assert result.verdict == VERIFIED
    assert "ID number" in result.matched
    assert any("no name" in warning for warning in result.warnings)


def test_qr_without_id_is_rejected(system, tmp_path):
    path = make_qr("hello world", tmp_path / "bad.png")
    result = system.verify_qr(path)
    assert result.verdict == REJECTED
    assert any("does not contain a student ID" in reason for reason in result.reasons)


def test_qr_record_without_dob_skips_comparison(system, tmp_path):
    add_student(system.store, date_of_birth=None)
    path = make_qr(
        '{"id_number": "S-1001", "full_name": "Asha Rao", "dob": "01 JAN 2000"}',
        tmp_path / "dob.png",
    )
    result = system.verify_qr(path)
    assert result.verdict == VERIFIED
    assert any("no date of birth" in warning for warning in result.warnings)


def test_decode_qr_falls_back_to_aruco_detector(tmp_path):
    # The standard detector misses this valid version-5 code at this size;
    # the Aruco fallback must still read it.
    text = '{"id_number": "S-1001", "full_name": "Asha Rao", "dob": "02 JAN 2000"}'
    path = make_qr(text, tmp_path / "aruco.png")
    assert decode_qr(path) == [text]


def test_qr_dob_mismatch_rejected(system, tmp_path):
    add_student(system.store)
    path = make_qr(
        '{"id_number": "S-1001", "full_name": "Asha Rao", "dob": "02 JAN 2000"}',
        tmp_path / "dob.png",
    )
    result = system.verify_qr(path)
    assert result.verdict == REJECTED
    assert any("Date of birth mismatch" in reason for reason in result.reasons)


def test_qr_result_helpers(system, tmp_path):
    add_student(system.store)
    path = make_qr('{"id_number": "S-1001", "full_name": "Asha Rao"}', tmp_path / "qr.png")
    result = system.verify_qr(path)
    assert result.ok is True
    assert result.basis == "QR code + local record"
    data = result.as_dict()
    assert data["verdict"] == VERIFIED
    assert data["id_number"] == "S-1001"
    assert data["qr"]["full_name"] == "Asha Rao"
    empty = QRVerificationResult(verdict=REJECTED)
    assert empty.ok is False
    assert empty.as_dict()["qr"] is None


# --------------------------------------------------------------------------- #
# engine.py
# --------------------------------------------------------------------------- #
def test_engine_decide_bands():
    live = object()
    assert IdentitySystem._decide(None, 0.9, 0.9, False) == REJECTED
    assert IdentitySystem._decide(live, 0.9, 0.9, True) == REJECTED
    assert IdentitySystem._decide(live, None, None, False) == REVIEW
    assert IdentitySystem._decide(live, 0.2, None, False) == REJECTED
    assert IdentitySystem._decide(live, 0.9, 0.35, False) == REVIEW
    assert IdentitySystem._decide(live, 0.9, 0.9, False) == VERIFIED


def test_verification_result_helpers():
    result = VerificationResult(verdict=VERIFIED, card_fields=CardFields())
    assert result.ok is True
    assert result.basis.startswith("card portrait only")
    assert result.primary_score is None
    data = result.as_dict()
    assert data["verdict"] == VERIFIED and data["reasons"] == []


def test_enroll_twice_updates_record(system, card_image):
    first = system.enroll(card_image, OBAMA)
    second = system.enroll(card_image, OBAMA)
    assert first.updated is False
    assert second.updated is True
    assert system.count_persons() == 1


def test_enroll_refuses_card_without_id(system, tmp_path):
    card = blank_png(tmp_path / "blank.png")
    with pytest.raises(EnrollError):
        system.enroll(card, OBAMA)
    assert system.count_persons() == 0


def test_verify_live_without_face_is_rejected(system, card_image, tmp_path):
    result = system.verify(card_image, blank_png(tmp_path / "blank.png"))
    assert result.verdict == REJECTED
    assert any("No face" in reason for reason in result.reasons)
    assert result.ok is False


def test_verify_log_contains_details(system, card_image):
    system.verify(card_image, OBAMA)
    entry = system.history()[0]
    assert entry.result == VERIFIED
    assert entry.id_number == "TEST-001-ENROLL"
    assert entry.full_name == "Sample Student"
    assert entry.card_expired is False
    assert entry.source == "face"
    assert entry.reasons


def test_store_migrates_old_database(tmp_path):
    home = tmp_path / "old-home"
    home.mkdir()
    conn = sqlite3.connect(home / "idverify.db")
    conn.executescript(
        """
        CREATE TABLE verifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            result TEXT NOT NULL,
            id_number TEXT,
            full_name TEXT,
            enrolled INTEGER NOT NULL DEFAULT 0,
            live_vs_card REAL,
            live_vs_enrolled REAL,
            card_expired INTEGER,
            reasons TEXT,
            warnings TEXT,
            person_id INTEGER
        );
        INSERT INTO verifications (created_at, result, id_number, full_name, enrolled,
                                   reasons, warnings)
        VALUES ('2026-01-01T00:00:00+00:00', 'VERIFIED', 'OLD-1', 'Old Person', 0,
                '[]', '[]');
        """
    )
    conn.commit()
    conn.close()

    store = Store(home)
    entries = store.recent_verifications()
    assert len(entries) == 1
    assert entries[0].source == "face"
    assert entries[0].id_number == "OLD-1"
    assert store.today_attendances() == []  # table was created by the schema

    store.log_verification(
        VerificationLog(
            created_at=util.now_iso(),
            result=REVIEW,
            id_number="NEW-1",
            full_name=None,
            enrolled=False,
            live_vs_card=None,
            live_vs_enrolled=None,
            card_expired=None,
            source="qr",
        )
    )
    assert store.recent_verifications()[0].source == "qr"
    store.close()

    # Opening again must not fail (migration is idempotent).
    Store(home).close()


# --------------------------------------------------------------------------- #
# attend.py
# --------------------------------------------------------------------------- #
def test_attend_capture_verified(system, card_image, monkeypatch, tmp_path):
    monkeypatch.setattr("builtins.input", lambda *a: "")
    frames = [util.load_image(card_image), util.load_image(OBAMA)]
    cam = FakeCamera(frames)
    code = _live_session(system, cam, enroll=False)
    assert code == 0
    assert cam.reads == 2
    rows = system.store.today_attendances()
    assert len(rows) == 1
    assert rows[0].result == VERIFIED
    assert rows[0].id_number == "TEST-001-ENROLL"
    assert Path(rows[0].card_path).is_file()
    assert Path(rows[0].face_path).is_file()


def test_attend_capture_enroll_flag(system, card_image, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *a: "")
    cam = FakeCamera([util.load_image(card_image), util.load_image(OBAMA)])
    assert _live_session(system, cam, enroll=True) == 0
    assert system.count_persons() == 1


def test_attend_capture_impostor_rejected(system, card_image, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *a: "")
    cam = FakeCamera([util.load_image(card_image), util.load_image(BIDEN)])
    assert _live_session(system, cam, enroll=False) == 1
    assert system.store.today_attendances()[0].result == REJECTED


def test_attend_capture_quit(monkeypatch, tmp_path):
    monkeypatch.setattr("builtins.input", lambda *a: "q")
    store = Store(tmp_path / "home")
    cam = FakeCamera([])
    system = FakeSystem(
        store,
        VerificationResult(verdict=VERIFIED, card_fields=CardFields()),
    )
    assert _live_session(system, cam, enroll=False) == 0
    assert cam.reads == 0
    assert store.today_attendances() == []


def test_attend_capture_review_exit_code(monkeypatch, tmp_path):
    monkeypatch.setattr("builtins.input", lambda *a: "")
    store = Store(tmp_path / "home")
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    cam = FakeCamera([frame, frame])
    system = FakeSystem(
        store,
        VerificationResult(
            verdict=REVIEW,
            card_fields=CardFields(id_number="S-1", full_name="A B"),
            reasons=["uncertain"],
            created_at=util.now_iso(),
        ),
    )
    assert _live_session(system, cam, enroll=False) == 2
    assert store.today_attendances()[0].result == REVIEW


# --------------------------------------------------------------------------- #
# CLI commands (cli.main)
# --------------------------------------------------------------------------- #
def test_cli_attend_list_export_clear(tmp_path, capsys):
    from idverify.cli import main

    home = tmp_path / "attend-home"
    store = Store(home)
    store.log_attendance(attendance_row(full_name="Rao, Asha"))
    store.close()

    assert main(["--home", str(home), "attend", "--list"]) == 0
    out = capsys.readouterr().out
    assert "S-1001" in out and "VERIFIED" in out

    export = tmp_path / "out" / "register.csv"
    assert main(["--home", str(home), "attend", "--export", str(export)]) == 0
    assert export.is_file()
    with open(export, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0][0] == "time" and rows[1][2] == "Rao, Asha"
    assert rows[1][4] == "0.9"  # score preserved as a number

    assert main(["--home", str(home), "attend", "--clear"]) == 0
    assert "Cleared 1" in capsys.readouterr().out
    assert main(["--home", str(home), "attend", "--list"]) == 0
    assert "No attendance recorded" in capsys.readouterr().out


def test_attend_standalone_export_only(tmp_path):
    from idverify.attend import main as attend_main

    home = tmp_path / "solo-home"
    store = Store(home)
    store.log_attendance(attendance_row())
    store.close()

    export = tmp_path / "solo.csv"
    assert attend_main(["--home", str(home), "--export", str(export)]) == 0
    assert export.is_file()
    assert "S-1001" in export.read_text(encoding="utf-8")


def test_attend_standalone_relative_home(tmp_path, monkeypatch):
    from idverify.attend import main as attend_main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(config.ENV_HOME, str(tmp_path / "default-home"))
    assert attend_main(["--home", "custom-home", "--clear"]) == 0
    assert (tmp_path / "custom-home" / "idverify.db").is_file()
    assert not (tmp_path / "default-home" / "custom-home").exists()


def test_cli_attend_missing_camera(tmp_path, capsys):
    from idverify.cli import main

    assert main(["--home", str(tmp_path / "cam-home"), "attend"]) == 3
    assert "error:" in capsys.readouterr().err


def test_cli_verify_and_qr_camera_error(monkeypatch, tmp_path, card_image, capsys):
    from idverify.cli import main

    monkeypatch.setattr("idverify.camera.cv2.VideoCapture", FakeCapture)
    home = str(tmp_path / "cam-cli")
    args = ["--home", home, "verify", "--card", str(card_image), "--face", "x", "--camera", "0"]
    assert main(args) == 3
    assert "error:" in capsys.readouterr().err
    assert main(["--home", home, "qr", "--camera", "0"]) == 3
    assert "error:" in capsys.readouterr().err


def test_cli_qr_exit_codes_and_card_crosscheck(
    system, card_image, tmp_path, capsys
):
    from idverify.cli import main

    add_student(
        system.store,
        id_number="TEST-001-ENROLL",
        full_name="Sample Student",
        date_of_birth="2000-01-01",
    )
    home = str(system.home)

    good = make_qr(
        '{"id_number": "TEST-001-ENROLL", "full_name": "Sample Student"}',
        tmp_path / "good.png",
    )
    wrong_name = make_qr(
        '{"id_number": "TEST-001-ENROLL", "full_name": "Other Person"}',
        tmp_path / "wrong.png",
    )
    unknown = make_qr('{"id_number": "NEW-9999"}', tmp_path / "unknown.png")
    blank = blank_png(tmp_path / "blank.png")

    assert main(["--home", home, "qr", "--image", str(good), "--card", str(card_image)]) == 0
    assert "VERIFIED" in capsys.readouterr().out

    assert main(["--home", home, "qr", "--image", str(wrong_name), "--card", str(card_image)]) == 1
    assert main(["--home", home, "qr", "--image", str(wrong_name)]) == 1
    assert main(["--home", home, "qr", "--image", str(unknown)]) == 2
    assert "REVIEW" in capsys.readouterr().out
    assert main(["--home", home, "qr", "--image", str(blank)]) == 1
    assert main(["--home", home, "qr"]) == 3
    assert main(["--home", home, "qr", "--image", str(tmp_path / "missing.png")]) == 3
    assert main(["--home", home, "qr", "--image", str(corrupt_png(tmp_path))]) == 3

    assert system.store.recent_verifications()[0].source in {"qr", "face"}


def test_cli_enroll_and_scan_errors(tmp_path, card_image, capsys):
    from idverify.cli import main

    home = str(tmp_path / "err-home")
    bad = corrupt_png(tmp_path)
    assert main(["--home", home, "scan", "--card", str(bad)]) == 3
    assert main(["--home", home, "scan", "--card", str(tmp_path / "nope.png")]) == 3
    assert main(["--home", home, "enroll", "--card", str(card_image), "--face", str(BIDEN)]) == 3
    assert "error:" in capsys.readouterr().err
    assert main(["--home", home, "enroll", "--card", str(bad), "--face", str(OBAMA)]) == 3


def test_cli_forget_and_empty_outputs(tmp_path, card_image, capsys):
    from idverify.cli import main

    home = str(tmp_path / "forget-home")
    assert main(["--home", home, "history"]) == 0
    assert "No verifications recorded yet." in capsys.readouterr().out
    assert main(["--home", home, "list"]) == 0
    assert "No identities enrolled yet." in capsys.readouterr().out

    assert main(["--home", home, "enroll", "--card", str(card_image), "--face", str(OBAMA)]) == 0
    assert main(["--home", home, "forget", "--id", "TEST-001-ENROLL"]) == 0
    assert "Removed TEST-001-ENROLL." in capsys.readouterr().out
    assert main(["--home", home, "forget", "--id", "TEST-001-ENROLL"]) == 1
    assert "No enrolled identity" in capsys.readouterr().err


def test_cli_version_and_help(capsys):
    from idverify import __version__
    from idverify.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for command in ("scan", "enroll", "verify", "qr", "history", "list", "forget", "attend", "gui"):
        assert command in help_text


# --------------------------------------------------------------------------- #
# main.py entry point (subprocess)
# --------------------------------------------------------------------------- #
def test_main_py_entry_point(tmp_path):
    python = sys.executable
    main_py = str(ROOT / "main.py")

    help_run = subprocess.run(
        [python, main_py, "--help"], capture_output=True, text=True, cwd=ROOT
    )
    assert help_run.returncode == 0
    assert "attend" in help_run.stdout and "qr" in help_run.stdout

    home = str(tmp_path / "entry-home")
    list_run = subprocess.run(
        [python, main_py, "--home", home, "attend", "--list"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert list_run.returncode == 0
    assert "No attendance recorded today." in list_run.stdout

    bad_run = subprocess.run(
        [python, main_py, "--home", home, "scan", "--card", str(tmp_path / "nope.png")],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert bad_run.returncode == 3

    # The attend module can also be run on its own.
    solo_run = subprocess.run(
        [python, "-m", "idverify.attend", "--home", home, "--list"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert solo_run.returncode == 0
    assert "No attendance recorded today." in solo_run.stdout

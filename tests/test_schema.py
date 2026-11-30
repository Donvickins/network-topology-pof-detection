"""Unit tests for core/utils/schema.py."""

import base64
import io
import struct
import zlib
from datetime import datetime
from uuid import UUID

import pytest
from PIL import Image
from pydantic import ValidationError

from core.utils import schema
from core.utils.schema import ErrorResponse, POFDTO, POFOUT


def png_bytes(width=1, height=1, color="white"):
    """Build a real PNG in memory and return its bytes."""
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def png_base64(width=1, height=1, color="white"):
    """Build a real PNG in memory and return it as base64."""
    return base64.b64encode(png_bytes(width, height, color)).decode()


def valid_payload(**overrides):
    payload = {
        "site_id": "SITE_01",
        "order_id": "ORDER-01",
        "image_base64": png_base64(),
    }
    payload.update(overrides)
    return payload


def validation_error(payload):
    """Run POFDTO validation and return the first error."""
    with pytest.raises(ValidationError) as exc_info:
        POFDTO(**payload)
    return exc_info.value.errors()[0]


# --- POFDTO.image_base64 -----------------------------------------------------


def test_accepts_valid_payload():
    payload = valid_payload()

    dto = POFDTO(**payload)

    assert dto.site_id == payload["site_id"]
    assert dto.order_id == payload["order_id"]
    assert dto.image_base64 == payload["image_base64"]


@pytest.mark.parametrize("image_base64", ["", "   ", "\n"])
def test_rejects_empty_image(image_base64):
    error = validation_error(valid_payload(image_base64=image_base64))

    assert error["type"] == "EMPTY_FIELD"
    assert error["msg"] == "field is empty"
    assert error["loc"] == ("image_base64",)


@pytest.mark.parametrize("image_base64", ["not base64!", "%%%%"])
def test_rejects_invalid_base64(image_base64):
    error = validation_error(valid_payload(image_base64=image_base64))

    assert error["type"] == "INVALID_IMAGE"
    assert error["msg"] == "invalid base64 image"
    assert error["loc"] == ("image_base64",)


def test_rejects_base64_that_is_not_an_image():
    not_an_image = base64.b64encode(b"this is not an image").decode()

    error = validation_error(valid_payload(image_base64=not_an_image))

    assert error["type"] == "INVALID_IMAGE"
    assert error["msg"] == "invalid base64 image"
    assert error["loc"] == ("image_base64",)


def test_accepts_image_at_size_limit(monkeypatch):
    monkeypatch.setattr(schema, name="MAX_IMAGE_PIXELS", value=100)

    dto = POFDTO(**valid_payload(image_base64=png_base64(10, 10)))

    assert dto.site_id == "SITE_01"


def test_accepts_wide_image_within_pixel_limit(monkeypatch):
    monkeypatch.setattr(schema, name="MAX_IMAGE_PIXELS", value=100)

    dto = POFDTO(**valid_payload(image_base64=png_base64(20, 5)))

    assert dto.site_id == "SITE_01"


def test_rejects_image_over_size_limit(monkeypatch):
    monkeypatch.setattr(schema, name="MAX_IMAGE_PIXELS", value=100)

    error = validation_error(valid_payload(image_base64=png_base64(11, 10)))

    assert error["type"] == "IMAGE_TOO_LARGE"
    assert error["msg"] == "image dimensions exceed allowed limit"
    assert error["loc"] == ("image_base64",)


def test_accepts_padded_and_mime_wrapped_base64():
    image = png_base64(40, 40)
    wrapped = image[:76] + "\n" + image[76:]

    dto = POFDTO(**valid_payload(image_base64=f" \n{wrapped}\t "))

    assert dto.image_base64 == image


def test_rejects_non_ascii_base64():
    image = png_base64()

    error = validation_error(valid_payload(image_base64=image[:10] + "\u00e9" + image[10:]))

    assert error["type"] == "INVALID_IMAGE"
    assert error["msg"] == "invalid base64 image"


def test_rejects_truncated_png():
    truncated = base64.b64encode(png_bytes(40, 40)[:100]).decode()

    error = validation_error(valid_payload(image_base64=truncated))

    assert error["type"] == "INVALID_IMAGE"
    assert error["msg"] == "invalid base64 image"


def test_rejects_malformed_image_as_invalid_not_too_large():
    ppm = b"P6\n2 2\n0\n" + b"\x00" * 12

    error = validation_error(valid_payload(image_base64=base64.b64encode(ppm).decode()))

    assert error["type"] == "INVALID_IMAGE"
    assert error["msg"] == "invalid base64 image"


def test_rejects_decompression_bomb_as_too_large():
    image = bytearray(png_bytes())
    ihdr = image.find(b"IHDR")
    struct.pack_into(">II", image, ihdr + 4, 60000, 60000)
    struct.pack_into(">I", image, ihdr + 17, zlib.crc32(bytes(image[ihdr:ihdr + 17])) & 0xFFFFFFFF)

    error = validation_error(valid_payload(image_base64=base64.b64encode(bytes(image)).decode()))

    assert error["type"] == "IMAGE_TOO_LARGE"
    assert error["msg"] == "image dimensions exceed allowed limit"


def test_rejects_payload_over_limit(monkeypatch):
    monkeypatch.setattr(schema, name="MAX_PAYLOAD_SIZE_MB", value=1)
    over_limit = "A" * (1024 * 1024 + 1)

    error = validation_error(valid_payload(image_base64=over_limit))

    assert error["type"] == "PAYLOAD_TOO_LARGE"
    assert error["msg"] == "payload size exceeds allowed limit"


# --- POFDTO.site_id / POFDTO.order_id ----------------------------------------


@pytest.mark.parametrize("field", ["site_id", "order_id"])
@pytest.mark.parametrize("value", ["A", "SITE_01", "site-01", "A" * 64])
def test_accepts_valid_ids(field, value):
    dto = POFDTO(**valid_payload(**{field: value}))

    assert getattr(dto, field) == value


@pytest.mark.parametrize("field", ["site_id", "order_id"])
@pytest.mark.parametrize("value", ["", "   "])
def test_rejects_empty_ids(field, value):
    error = validation_error(valid_payload(**{field: value}))

    assert error["type"] == "EMPTY_FIELD"
    assert error["msg"] == "id must not be empty"
    assert error["loc"] == (field,)


@pytest.mark.parametrize("field", ["site_id", "order_id"])
@pytest.mark.parametrize(
    "value",
    ["bad id", "bad.id", "bad/id", "bad@id", "A" * 65],
)
def test_rejects_invalid_ids(field, value):
    error = validation_error(valid_payload(**{field: value}))

    assert error["type"] == "INVALID_ID"
    assert error["msg"] == "invalid ID format"
    assert error["loc"] == (field,)


# --- POFOUT ------------------------------------------------------------------


class FakeDateTime:
    """Replacement for schema.datetime with a controllable value."""

    current = datetime(2026, 1, 1, 10, 0, 0)

    @classmethod
    def now(cls):
        return cls.current


def test_poofout_initializes_timestamps_and_task_id(monkeypatch):
    monkeypatch.setattr(schema, name="datetime", value=FakeDateTime)
    FakeDateTime.current = datetime(2026, 1, 1, 10, 0, 0)

    out = POFOUT(site_id="SITE1", order_id="ORDER1", pof="SITE2", certainty=95)

    assert out.created_at == "2026-01-01 10:00:00"
    assert out.modified_at == out.created_at
    assert isinstance(out.task_id, UUID)
    assert out.task_id.version == 4
    assert out.certainty == 95.0


def test_poofout_revalidation_updates_modified_at(monkeypatch):
    monkeypatch.setattr(schema, name="datetime", value=FakeDateTime)
    FakeDateTime.current = datetime(2026, 1, 1, 10, 0, 0)
    original = POFOUT(site_id="SITE1", order_id="ORDER1", pof="SITE2", certainty=1)

    FakeDateTime.current = datetime(2026, 1, 1, 10, 5, 0)
    updated = POFOUT.model_validate(original)

    assert updated.created_at == "2026-01-01 10:00:00"
    assert updated.modified_at == "2026-01-01 10:05:00"
    assert updated.task_id == original.task_id


def test_poofout_instances_get_unique_task_ids(monkeypatch):
    monkeypatch.setattr(schema, name="datetime", value=FakeDateTime)
    FakeDateTime.current = datetime(2026, 1, 1, 10, 0, 0)

    first = POFOUT(site_id="SITE1", order_id="ORDER1", pof="SITE2", certainty=1)
    second = POFOUT(site_id="SITE1", order_id="ORDER1", pof="SITE2", certainty=1)

    assert first.task_id != second.task_id


# --- ErrorResponse -----------------------------------------------------------


def test_error_response_defaults():
    response = ErrorResponse(message="bad request")

    assert response.status == "error"
    assert response.details is None

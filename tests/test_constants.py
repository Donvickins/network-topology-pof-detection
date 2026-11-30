"""Tests for server limit derivation in core/utils/constants.py."""

import logging

from core.utils import constants


def test_payload_limit_is_below_body_limit():
    assert constants.MAX_PAYLOAD_SIZE_MB < constants.MAX_BODY_SIZE_MB


def test_pixel_limit_matches_payload_limit():
    assert constants.MAX_IMAGE_PIXELS == constants.MAX_PAYLOAD_SIZE_MB * 1024 * 1024 // 4


def test_pixel_limit_accepts_1080p_and_1440p():
    assert 1920 * 1080 <= constants.MAX_IMAGE_PIXELS
    assert 2560 * 1440 <= constants.MAX_IMAGE_PIXELS


def test_pixel_limit_rejects_4k():
    assert 3840 * 2160 > constants.MAX_IMAGE_PIXELS


def test_resolve_payload_limit_keeps_valid_pair():
    assert constants.resolve_payload_limit(10, 15) == 10


def test_resolve_payload_limit_clamps_and_warns(caplog):
    with caplog.at_level(logging.WARNING):
        resolved = constants.resolve_payload_limit(20, 15)

    assert resolved == 14
    assert "max_payload_size_mb" in caplog.text

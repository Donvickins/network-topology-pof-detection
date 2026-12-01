"""Tests for the YOLO class vocabulary in core/utils/node_type_config.py."""

import pytest

from core.utils.node_type_config import validate_class_names
from core.utils.paths import get_base_path

CLASSES_FILE = get_base_path() / 'workspace' / 'classes.txt'


def test_trained_class_names_are_valid():
    validate_class_names(CLASSES_FILE.read_text().splitlines())


@pytest.mark.parametrize(
    'name',
    [
        'Router',  # no color
        'Router_',  # empty color
        '_Red',  # empty type
        'Router_Pink',  # unknown color
        'Firewall_Red',  # unknown type
        'Router_Red_Extra',  # more than one separator
        '',
    ],
)
def test_unknown_class_name_raises(name):
    with pytest.raises(ValueError, match='Unknown YOLO class names'):
        validate_class_names(['RTN_Yellow', name])


def test_error_lists_every_unknown_name():
    with pytest.raises(ValueError) as exc_info:
        validate_class_names(['RTN_Yellow', 'Router_Pink', 'Firewall_Red'])

    message = str(exc_info.value)
    assert 'Router_Pink' in message
    assert 'Firewall_Red' in message
    assert 'RTN_Yellow' not in message

"""

This contains data mapping for the node type to be expected from the network topology image and its color map
These two are combined to create node_feature matrix for the graph neural network
"""

from collections.abc import Iterable

NODE_TYPE = ['ATN', 'RTN', 'Router', 'Switch', 'HubSite']

LINK_TYPE = 'Link'

CLASS_TYPES = [*NODE_TYPE, LINK_TYPE]

COLOR_MAP = {'Red': [1, 0, 0, 0, 0, 0], 'Green': [0, 1, 0, 0, 0, 0], 'Blue': [0, 0, 1, 0, 0, 0],
             'Yellow': [0, 0, 0, 1, 0, 0], 'Orange': [0, 0, 0, 0, 1, 0], 'Gray': [0, 0, 0, 0, 0, 1]}


def validate_class_names(names: Iterable[str]) -> None:
    """
    Checks that every YOLO class name is a known '<type>_<color>' pair.

    TYPE_MAP and COLOR_MAP are indexed directly by the parts of a class name, so an
    unknown name would raise KeyError during a request. This validates the model's
    class list once, when the model is loaded.

    Args:
        names (Iterable[str]): Class names from the loaded YOLO model.

    Raises:
        ValueError: If any name is not '<type>_<color>' with a known type and color.
    """
    invalid = sorted(name for name in names if not _is_known_class_name(name))
    if invalid:
        raise ValueError(
            f'Unknown YOLO class names: {", ".join(invalid)}. '
            f'Expected "<type>_<color>" where type is one of {CLASS_TYPES} '
            f'and color is one of {list(COLOR_MAP)}'
        )


def _is_known_class_name(name: str) -> bool:
    parts = name.split('_')
    return len(parts) == 2 and parts[0] in CLASS_TYPES and parts[1] in COLOR_MAP

from enum import Enum
from typing import NamedTuple, TypedDict

import numpy as np
from torch import Tensor


class OCR(Enum):
    OCR_EMPTY = 'No text was extracted'
    TESSERACT_NOT_INSTALLED = 'Tesseract is not installed or not in your PATH'
    TESSERACT_ERROR = 'Tesseract failed to process image'


class IMAGE(Enum):
    OUT_OF_BOUNDS = 'Site id is out of bounds or invalid'
    EMPTY_INPUT_IMAGE = 'Image is empty or invalid'
    EMPTY_CROPED_IMAGE = 'Cropped site id image is empty'
    INVALID_FILE_PATH = 'File path is invalid or does not exist'


class VALIDATION(Enum):
    EMPTY_FIELD = 'field is empty'
    INVALID_IMAGE = 'invalid base64 image'
    IMAGE_TOO_LARGE = 'image dimensions exceed allowed limit'
    INVALID_ID = 'invalid ID format'
    PAYLOAD_TOO_LARGE = 'payload size exceeds allowed limit'


class TextResult(NamedTuple):
    text: str | None
    code: OCR | None
    error: str | None


class CropSiteIdResult(NamedTuple):
    site_id_image: np.ndarray | None
    code: IMAGE | None
    error: str | None


class SiteIdResult(NamedTuple):
    site_id: str | None
    code: OCR | IMAGE | None
    error: str | None


class DownIdMatchResult(NamedTuple):
    score: float
    id: str | None


class NodeData(NamedTuple):
    x: Tensor
    node_centers: np.ndarray
    node_ids: list[str]


class EdgeData(NamedTuple):
    edge_index: Tensor
    edge_attr: Tensor


class DetectedNode(TypedDict):
    id: str
    type: str
    color: str
    center: list[float | int]


class DetectedEdge(TypedDict):
    color: str
    endpoints: list[tuple[float, float]]

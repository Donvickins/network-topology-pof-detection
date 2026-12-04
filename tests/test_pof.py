"""Tests for core/utils/pof.py."""

from typing import cast

import numpy as np
import pytest
import torch
from ultralytics import YOLO

from core.gnn.model import GNN
from core.utils import pof as pof_module
from core.utils.exception_handler import (
    InvalidImageException,
    NoSiteId,
    SiteIdNotFoundInImage,
)
from core.utils.pof import interpret_pof_predictions, load_gnn_model, pof, prep_models
from core.utils.types import DetectedEdge, DetectedNode

SAMPLE_NODES: list[DetectedNode] = [
    {"id": "ABC123", "type": "ATN", "color": "Red", "center": [0.0, 0.0]},
    {"id": "ABC124", "type": "ATN", "color": "Red", "center": [10.0, 0.0]},
]
SAMPLE_EDGES: list[DetectedEdge] = [
    DetectedEdge(color="Red", endpoints=[(0.0, 0.0), (10.0, 0.0)]),
]


class _Boxes:
    cls = torch.tensor([0.0, 0.0])


class _Detection:
    boxes = _Boxes()
    names = {0: "ATN_Red"}


class _Detector:
    """Minimal YOLO stand-in for pof()."""

    def predict(self, **kwargs):
        return [_Detection()]


class _NoBoxesDetection:
    boxes = None
    names = {0: "ATN_Red"}


class _NoBoxesDetector:
    def predict(self, **kwargs):
        return [_NoBoxesDetection()]


class _PrepYOLO:
    """Minimal YOLO stand-in for prep_models()."""

    names = {0: "ATN_Red"}

    def __init__(self, path):
        self.path = path

    def to(self, device):
        return self

    def eval(self):
        return self


def _fake_gnn(
        x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.tensor([0.0, 5.0]), torch.tensor([5.0])


def _yolo() -> YOLO:
    return cast(YOLO, cast(object, _Detector()))


def _gnn() -> GNN:
    return cast(GNN, _fake_gnn)


# --- interpret_pof_predictions ----------------------------------------------


def test_interpret_pof_predictions_returns_indeterminate():
    site, probability = interpret_pof_predictions(
        pof_logits=torch.tensor([0.0, 1.0]),
        has_pof_logit=torch.tensor([-10.0]),
        node_ids=["A", "B"],
    )

    assert site == "indeterminate"
    assert probability == pytest.approx(torch.sigmoid(torch.tensor(-10.0)).item())


def test_interpret_pof_predictions_picks_highest_logit():
    result = interpret_pof_predictions(
        torch.tensor([0.0, 2.0, 1.0]),
        torch.tensor([10.0]),
        ["A", "B", "C"],
    )

    assert result == ("B", pytest.approx(torch.sigmoid(torch.tensor(2.0)).item()))


# --- load_gnn_model ----------------------------------------------------------


def test_load_gnn_model_raises_for_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_gnn_model(tmp_path / "missing.pt", 12, 4, 6)


def test_load_gnn_model_loads_saved_state_dict(tmp_path):
    source = GNN(in_channels=12, hidden_channels=4, num_edge_features=6)
    checkpoint = tmp_path / "gnn.pt"
    torch.save(source.state_dict(), checkpoint)

    loaded = load_gnn_model(checkpoint, 12, 4, 6)

    assert isinstance(loaded, GNN)
    assert loaded.training is False
    for key, value in source.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)


# --- prep_models -------------------------------------------------------------


def test_prep_models_returns_none_when_files_are_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(pof_module.utils, name="get_base_path", value=lambda: tmp_path)

    assert prep_models("yolo.pt", "gnn.pt") is None


def test_prep_models_returns_none_when_loading_fails(monkeypatch, tmp_path):
    (tmp_path / "yolo.pt").touch()
    (tmp_path / "gnn.pt").touch()

    def broken_yolo(path):
        raise RuntimeError("cannot load")

    monkeypatch.setattr(pof_module.utils, name="get_base_path", value=lambda: tmp_path)
    monkeypatch.setattr(pof_module, name="YOLO", value=broken_yolo)

    assert prep_models("yolo.pt", "gnn.pt") is None


def test_prep_models_loads_both_models(monkeypatch, tmp_path):
    (tmp_path / "yolo.pt").touch()
    (tmp_path / "gnn.pt").touch()
    fake_gnn = GNN(in_channels=12, hidden_channels=4, num_edge_features=6)
    seen: dict[str, list[str]] = {}

    def record_names(names):
        seen["names"] = list(names)

    monkeypatch.setattr(pof_module.utils, name="get_base_path", value=lambda: tmp_path)
    monkeypatch.setattr(pof_module, name="YOLO", value=_PrepYOLO)
    monkeypatch.setattr(pof_module, name="validate_class_names", value=record_names)
    monkeypatch.setattr(pof_module, name="load_gnn_model", value=lambda **kwargs: fake_gnn)

    models = prep_models("yolo.pt", "gnn.pt")

    assert models is not None
    yolo, gnn = models
    assert cast(_PrepYOLO, cast(object, yolo)).path == tmp_path / "yolo.pt"
    assert gnn is fake_gnn
    assert seen["names"] == ["ATN_Red"]


# --- pof ---------------------------------------------------------------------


def test_pof_rejects_empty_image():
    with pytest.raises(InvalidImageException):
        pof(b"", "ABC123", _yolo(), _gnn())


def test_pof_rejects_empty_down_id():
    with pytest.raises(NoSiteId):
        pof(b"image", "", _yolo(), _gnn())


def test_pof_rejects_invalid_image_bytes():
    with pytest.raises(InvalidImageException):
        pof(b"not-an-image", "ABC123", _yolo(), _gnn())


def test_pof_rejects_result_without_boxes(monkeypatch):
    monkeypatch.setattr(
        pof_module.utils,
        name="decode_image",
        value=lambda raw: np.zeros((10, 10, 3), dtype=np.uint8),
    )

    with pytest.raises(InvalidImageException):
        pof(b"unused", "ABC123", cast(YOLO, cast(object, _NoBoxesDetector())), _gnn())


def test_pof_rejects_result_without_nodes(monkeypatch):
    monkeypatch.setattr(
        pof_module.utils,
        name="decode_image",
        value=lambda raw: np.zeros((10, 10, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        pof_module.utils,
        name="extract_data_from_yolo",
        value=lambda yolo_data, image: ([], []),
    )

    with pytest.raises(InvalidImageException):
        pof(b"unused", "ABC123", _yolo(), _gnn())


def test_pof_rejects_unknown_down_id(monkeypatch):
    monkeypatch.setattr(
        pof_module.utils,
        name="decode_image",
        value=lambda raw: np.zeros((10, 10, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        pof_module.utils,
        name="extract_data_from_yolo",
        value=lambda yolo_data, image: (SAMPLE_NODES, SAMPLE_EDGES),
    )
    monkeypatch.setattr(pof_module.utils, name="FUZZY_PERCENTAGE", value=100)
    monkeypatch.setattr(pof_module.utils, name="MAX_DIST_THRESH", value=50)

    with pytest.raises(SiteIdNotFoundInImage):
        pof(b"unused", "NOPE", _yolo(), _gnn())


def test_pof_returns_the_gnn_prediction(monkeypatch):
    monkeypatch.setattr(
        pof_module.utils,
        name="decode_image",
        value=lambda raw: np.zeros((10, 10, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(
        pof_module.utils,
        name="extract_data_from_yolo",
        value=lambda yolo_data, image: (SAMPLE_NODES, SAMPLE_EDGES),
    )
    monkeypatch.setattr(pof_module.utils, name="FUZZY_PERCENTAGE", value=80)
    monkeypatch.setattr(pof_module.utils, name="MAX_DIST_THRESH", value=50)

    site, probability = pof(b"unused", "ABC123", _yolo(), _gnn())

    assert site == "ABC124"
    assert probability == pytest.approx(torch.sigmoid(torch.tensor(5.0)).item())

"""Checks for the project environment."""

from __future__ import annotations

import sys

import cv2
import numpy as np
import torch
import ultralytics
import yaml


def test_python_is_3_12() -> None:
    assert sys.version_info[:2] == (3, 12)


def test_yaml_imports() -> None:
    assert yaml.__version__


def test_numpy_imports() -> None:
    assert np.__version__


def test_opencv_imports() -> None:
    assert cv2.__version__


def test_ultralytics_imports() -> None:
    assert ultralytics.__version__


def test_torch_is_cpu_only() -> None:
    assert torch.version.cuda is None
    assert not torch.cuda.is_available()

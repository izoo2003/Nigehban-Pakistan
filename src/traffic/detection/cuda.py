"""CUDA checks for TensorRT export and GPU benchmarks."""

from __future__ import annotations

CUDA_MISSING = (
    "This step needs an NVIDIA GPU with CUDA. This machine has none. "
    "Run the matching free Colab GPU notebook: "
    "notebooks/phase5_tensorrt_colab.ipynb or notebooks/phase5_load_test_colab.ipynb. "
    "Do not rent a paid GPU: the spending cap is $0."
)


def cuda_available() -> bool:
    """Return True when PyTorch can see a CUDA device."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def require_cuda() -> str:
    """Return the GPU name, or raise if TensorRT cannot run here."""
    if not cuda_available():
        raise RuntimeError(CUDA_MISSING)
    import torch

    return str(torch.cuda.get_device_name(0))

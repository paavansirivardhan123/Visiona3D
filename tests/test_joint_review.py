"""Regression checks from independent review of the GPU training path."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from notebooks.visiona_mtl import loss as L


@pytest.mark.parametrize("shape,size", [
    ((2, 3, 5, 7), (10, 14)),
    ((1, 2, 9, 13), (4, 6)),
    ((2, 1, 3, 11), (8, 5)),
    ((1, 2, 1, 5), (7, 3)),
    ((1, 2, 5, 1), (3, 7)),
    ((1, 1, 1, 1), (4, 6)),
    ((1, 2, 5, 7), (1, 1)),
    ((1, 2, 5, 7), (5, 7)),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_deterministic_bilinear_matches_native_values_and_gradients(shape, size, dtype):
    generator = torch.Generator().manual_seed(41)
    expected_input = torch.randn(shape, dtype=dtype, generator=generator, requires_grad=True)
    actual_input = expected_input.detach().clone().requires_grad_(True)
    expected = F.interpolate(expected_input, size=size, mode="bilinear", align_corners=False)
    actual = L._deterministic_bilinear_resize(actual_input, size)
    gradient = torch.randn(expected.shape, dtype=dtype, generator=generator)
    expected.backward(gradient)
    actual.backward(gradient)
    tolerance = 2e-6 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(actual_input.grad, expected_input.grad, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_deterministic_bilinear_retains_low_precision_dtype_and_finite_gradients(dtype):
    x = torch.arange(15, dtype=dtype).reshape(1, 1, 3, 5).requires_grad_(True)
    actual = L._deterministic_bilinear_resize(x, (8, 12))
    expected = F.interpolate(x.float(), size=(8, 12), mode="bilinear", align_corners=False).to(dtype)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected)
    actual.float().square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad)


def test_cpu_resize_keeps_native_interpolation(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("CPU interpolation must use the existing native implementation")

    monkeypatch.setattr(L, "_deterministic_bilinear_resize", unexpected)
    x = torch.zeros(1, 2, 4, 5, requires_grad=True)
    assert L.resize_semantic_logits(x, (8, 10)).shape == (1, 2, 8, 10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU preflight runs on Colab/Kaggle")
def test_strict_deterministic_cuda_semantic_loss_backward():
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        main = torch.randn(2, 8, 4, 6, device="cuda", requires_grad=True)
        auxiliary = torch.randn(2, 8, 2, 3, device="cuda", requires_grad=True)
        target = torch.zeros((2, 32, 48), dtype=torch.uint8, device="cuda")
        supervision = torch.ones((2, 8), dtype=torch.bool, device="cuda")
        total, _ = L.semantic_loss((main, auxiliary), target, supervision)
        total.backward()
        assert torch.isfinite(main.grad).all()
        assert torch.isfinite(auxiliary.grad).all()
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)

"""Native CUDA four-slot CT kernel.

Compatible with the original package's packed weights and corrected bias.
Requires a CUDA toolkit containing nvcc, a C++ compiler, and Ninja.

This implementation needs GPU validation before use in reported experiments.
"""

from functools import lru_cache
from pathlib import Path
import argparse
import importlib
import os
import statistics

import torch


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load

    return load(
        name="scope_ct_four_slot_v1",
        sources=[str(Path(__file__).with_suffix(".cu"))],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "--fmad=false",
            "--ptxas-options=-v",
            "-lineinfo",
        ],
        verbose=os.environ.get("SCOPE_BUILD_VERBOSE", "0") == "1",
    )


@torch.inference_mode()
def linear(x, packed, scales, bias, stages=4):
    """Apply the fixed four-slot pipeline.

    `stages` is accepted for compatibility with the original CTLinear API.
    It does not change this kernel's fixed four-slot schedule.
    """
    if x.ndim < 1:
        raise ValueError("input must have at least one dimension")
    if not x.is_cuda or x.dtype != torch.float16:
        raise ValueError("native kernel requires FP16 CUDA activations")

    shape = tuple(x.shape[:-1])
    k = x.shape[-1]

    if k == 0:
        raise ValueError("input dimension must be positive")

    flat = x.contiguous().reshape(-1, k)

    result = extension().linear(
        flat,
        packed.contiguous(),
        scales.contiguous(),
        bias.contiguous(),
    )
    return result.reshape(*shape, packed.shape[0])


def install():
    """Route the existing package's CTLinear calls to the native kernel.

    Existing calibration, replacement, and optional projection fusion are reused.
    No existing source files are edited.
    """
    kernels = importlib.import_module("scope.kernels")
    kernels.linear = linear


@torch.inference_mode()
def self_test():
    from .core import CTLinear
    from .model import FusedGroup

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    torch.manual_seed(42)

    # Exercise one group, multiple groups, ring reuse, partial output tiles,
    # decode, prefill, and partial final token tiles.
    for k in (128, 256, 640):
        for outputs in (1, 7, 19):
            layer = torch.nn.Linear(
                k, outputs, device="cuda", dtype=torch.float16
            )
            correction = torch.randn(
                outputs, device="cuda", dtype=torch.float32
            ) * 0.01

            ct = CTLinear.from_linear(
                layer, correction=correction, backend="torch"
            )

            for tokens in (1, 2, 5):
                x = torch.randn(
                    tokens, k, device="cuda", dtype=torch.float16
                )

                # All-zero activation group.
                x[0, :128] = 0

                expected = ct(x)
                actual = linear(x, ct.packed, ct.scales, ct.bias)

                torch.testing.assert_close(
                    actual, expected, rtol=2e-3, atol=2e-3
                )

    # All-zero weight group.
    layer = torch.nn.Linear(
        640, 7, device="cuda", dtype=torch.float16
    )
    layer.weight[:, 128:256].zero_()
    ct = CTLinear.from_linear(layer, backend="torch")
    x = torch.randn(5, 640, device="cuda", dtype=torch.float16)

    torch.testing.assert_close(
        linear(x, ct.packed, ct.scales, ct.bias),
        ct(x),
        rtol=2e-3,
        atol=2e-3,
    )

    # Shared-input fusion with unequal output widths.
    layers = [
        CTLinear.from_linear(
            torch.nn.Linear(
                640, width, device="cuda", dtype=torch.float16
            ),
            backend="torch",
        )
        for width in (7, 5, 3)
    ]
    group = FusedGroup(layers)
    expected = torch.cat([layer(x) for layer in layers], dim=-1)

    actual = linear(
        x,
        group.linear.packed,
        group.linear.scales,
        group.linear.bias,
    )
    torch.testing.assert_close(
        actual, expected, rtol=2e-3, atol=2e-3
    )

    # Nondefault stream: the extension must use the current PyTorch stream.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    with torch.cuda.stream(stream):
        actual = linear(x, ct.packed, ct.scales, ct.bias)

    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(
        actual, ct(x), rtol=2e-3, atol=2e-3
    )

    torch.cuda.synchronize()
    print("PASS: native CUDA pipeline correctness tests")


@torch.inference_mode()
def benchmark():
    """Synthetic single-projection timing, excluding packing and compilation."""
    from .core import CTLinear

    k, outputs = 4096, 4096
    layer = torch.nn.Linear(
        k, outputs, bias=False, device="cuda", dtype=torch.float16
    )
    ct = CTLinear.from_linear(layer, backend="torch")
    x = torch.randn(1, k, device="cuda", dtype=torch.float16)

    expected = ct(x)
    actual = linear(x, ct.packed, ct.scales, ct.bias)
    torch.testing.assert_close(
        actual, expected, rtol=2e-3, atol=2e-3
    )

    def measure(fn):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()

        samples = []
        for _ in range(5):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()
            for _ in range(100):
                fn()
            end.record()
            end.synchronize()

            samples.append(start.elapsed_time(end) * 1000 / 100)

        return statistics.median(samples), samples

    fp16, fp16_trials = measure(lambda: layer(x))
    ct_time, ct_trials = measure(
        lambda: linear(x, ct.packed, ct.scales, ct.bias)
    )

    print(
        {
            "gpu": torch.cuda.get_device_name(),
            "shape": [1, k, outputs],
            "fp16_median_us": fp16,
            "ct_median_us": ct_time,
            "fp16_trials_us": fp16_trials,
            "ct_trials_us": ct_trials,
            "speedup": fp16 / ct_time,
            "scope": "synthetic single-projection timing",
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    self_test()

    if args.benchmark:
        benchmark()

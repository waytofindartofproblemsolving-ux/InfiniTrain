"""Compare the BUILD_TEST exporter against independent PyTorch view graphs."""

import argparse
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from torch.nn import functional as F


def references(dtype):
    def values(*shape, offset=0):
        index = torch.arange(math.prod(shape)).reshape(shape)
        return (((7 * index + offset) % 19 - 9) / 8).to(dtype).requires_grad_()

    tensors = {}

    def record(name, output, *leaves):
        tensors[name] = output
        grad = values(*output.mT.shape, offset=5).detach().to(output.dtype).mT
        output.backward(grad)
        for i, leaf in enumerate(leaves):
            tensors[f"{name}_grad{i}"] = leaf.grad

    base = values(2, 6, 4)
    view = base[:, 1:6:2].permute(0, 2, 1).narrow(1, 1, 2)
    record("views", view.reshape(4, 3).view(2, 2, 3), base)
    parts = values(2, 5, 6)
    record("parts", parts.chunk(2, 1)[1].split([2, 4], 2)[1], parts)
    row = values(1, 4)
    record("expand", row.expand(2, 3, 4), row)

    for name, shape, target in (
        ("expand_long", (1,), (131072,)),
        ("expand_multi", (1, 2, 1), (4, 2, 512)),
    ):
        x = values(*shape)
        x.expand(target).backward(torch.ones(target, dtype=dtype))
        tensors[name + "_grad"] = x.grad
    split = values(2, 5)
    record("parts_zero_width", split.split([2, 0, 3], dim=1)[2], split)
    leaf = values(2, 3)
    record("views_contiguous_leaf", leaf.contiguous(), leaf)

    data = values(3, 8).detach()
    odd = data[:, 1::2]
    tensors["cast"] = odd.to(
        torch.bfloat16 if dtype == torch.float32 else torch.float32
    )
    odd.fill_(2.5)
    tensors["fill"] = data

    x, b = values(2, 4, 3), values(2, 1, 8)
    record("pointwise", x.mT.sin() * b[:, :, 1::2], x, b)
    x, w, bias = values(3, 6), values(4, 5), values(5)
    record("linear", F.linear(x[:, 1:5], w.mT, bias), x, w, bias)
    x, w = values(4, 3), values(5, 4)
    record("mm", x.mT @ w.mT, x, w)
    x, w = values(2, 3, 6), values(2, 5, 4)
    record("bmm", torch.bmm(x[:, :, 1:5], w.mT), x, w)
    x, w, bias = values(2, 4, 3), values(8), values(4)
    record("layer_norm", F.layer_norm(x.mT, (4,), w[1::2], bias, 1e-5), x, w, bias)
    x = values(2, 4, 3)
    w = torch.ones(4, dtype=dtype, requires_grad=True)
    record("rms_norm", F.rms_norm(x.mT, (4,), w, 1e-5), x, w)
    for interleaved in (False, True):
        packed = values(2, 3, 4, 6)
        q = packed[:, :, 1:3]
        freqs = values(4, 3, 2).detach().float()[1:, None]
        cosine, sine = freqs.unbind(-1)
        left, right = (q[..., ::2], q[..., 1::2]) if interleaved else q.chunk(2, -1)
        pair = (left * cosine - right * sine, left * sine + right * cosine)
        if interleaved:
            record("rotary_interleaved", torch.stack(pair, -1).flatten(-2), packed)
        else:
            record("rotary_half", torch.cat(pair, -1), packed)
    return tensors


def compare(binary, device, precision):
    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    expected = references(dtype)
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run([binary, device, precision], cwd=directory, check=True)
        for name, tensor in expected.items():
            actual = torch.from_numpy(np.load(Path(directory) / f"{name}.npy"))
            exact = name.split("_")[0] in {"views", "parts", "expand", "cast", "fill"}
            tol = 0 if exact else (1e-5 if dtype == torch.float32 else 2e-2)
            torch.testing.assert_close(
                actual,
                tensor.detach().float(),
                atol=tol,
                rtol=tol,
                msg=lambda message: f"{device} {precision} {name}\n{message}",
            )
    print(f"{device} {precision} passed {len(expected)} tensor comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exporter", type=Path, help="Path to export_tensor_views")
    parser.add_argument("--device", choices=["cpu", "cuda", "all"], default="all")
    args = parser.parse_args()
    for backend, precision in [("cpu", "fp32"), ("cuda", "fp32"), ("cuda", "bf16")]:
        if args.device in {backend, "all"}:
            compare(args.exporter.resolve(), backend, precision)

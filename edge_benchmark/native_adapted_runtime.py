"""Load existing adapted integer weights into native GPU linear kernels."""

from __future__ import annotations

import torch
from torch import nn


def _pack_awq_columns(values: torch.Tensor) -> torch.Tensor:
    values = values.to(torch.int32).contiguous()
    if values.shape[1] % 8:
        raise ValueError("AWQ output dimension must be divisible by eight")
    order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=values.device)
    groups = values.reshape(values.shape[0], -1, 8)[:, :, order]
    shifts = torch.arange(0, 32, 4, device=values.device, dtype=torch.int32)
    return (groups << shifts).sum(dim=-1).to(torch.int32).contiguous()


def native_omniquant_linear(packed, scales, zeros, group_size: int, device, bias=None):
    from .runtime_compat import apply_runtime_compatibility_patches

    apply_runtime_compatibility_patches()
    from awq.modules.linear import gemm

    if gemm.awq_ext is None and not gemm.TRITON_AVAILABLE:
        raise RuntimeError("OmniQuant native W4 inference requires an AWQ CUDA or Triton kernel")
    WQLinear_GEMM = gemm.WQLinear_GEMM

    out_features, half_inputs = packed.shape
    inputs = half_inputs * 2
    integers = torch.empty((out_features, inputs), dtype=torch.uint8)
    integers[:, 0::2] = packed & 15
    integers[:, 1::2] = packed >> 4
    layer = WQLinear_GEMM(4, group_size, inputs, out_features, bias is not None, dev=device)
    layer.qweight = _pack_awq_columns(integers.T).to(device)
    layer.qzeros = _pack_awq_columns(zeros.T).to(device)
    layer.scales = scales.T.contiguous().to(device=device, dtype=torch.float16)
    if bias is not None:
        layer.bias = bias.detach().to(device=device, dtype=torch.float16)
    layer.eval()
    return layer


def native_smoothquant_linear(quantized, scales, device, bias=None):
    import bitsandbytes as bnb

    out_features, inputs = quantized.shape
    # Meta initialization avoids allocating an extra full FP16 weight matrix.
    layer = bnb.nn.Linear8bitLt(inputs, out_features, bias=bias is not None,
                               has_fp16_weights=False, threshold=0.0, device="meta")
    data = quantized.contiguous().to(device=device, dtype=torch.int8)
    maximum = (scales.reshape(-1).float() * 127.0).to(device)
    layer.weight = bnb.nn.Int8Params(data, requires_grad=False, has_fp16_weights=False,
                                   CB=data, SCB=maximum)
    if bias is not None:
        layer.bias = nn.Parameter(bias.detach().to(device=device, dtype=torch.float16), requires_grad=False)
    layer.eval()
    return layer


class InputScaledNativeLinear(nn.Module):
    def __init__(self, linear, input_scale):
        super().__init__()
        self.linear = linear
        self.register_buffer("input_scale", input_scale)

    def forward(self, values):
        return self.linear(values / self.input_scale)

    @property
    def weight(self):
        return self.linear.weight

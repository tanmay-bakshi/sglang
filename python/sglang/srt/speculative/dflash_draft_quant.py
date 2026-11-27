"""Lossless draft-only quantization for DFLASH draft model and draft LM head.

Because DFLASH target verification always executes against the unmodified BF16
target lm_head and target transformer, quantizing ONLY the draft model (fc,
5 draft decoder layers, fused context-KV projection) and a draft-only sharded
copy of lm_head is 100% mathematically lossless under speculative verification.

Controlled by env var SGLANG_DFLASH_DRAFT_QUANT:
  - "fp8"   (default): per-row W8A8 FP8 (e4m3fn) via sgl_per_token_quant_fp8 +
                       sgl_kernel.fp8_scaled_mm (~1.55-2.09x faster, rel_l2 ~0.037).
  - "nvfp4"          : W4A4 NVFP4 via flashinfer.fp4_quantize + mm_fp4(cute-dsl)
                       (~2.0-2.5x faster, rel_l2 ~0.134).
  - "none" / "0"     : disabled (original BF16 draft path).
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import torch.nn as nn

from sglang.srt.distributed import tensor_model_parallel_all_reduce

logger = logging.getLogger(__name__)


def get_dflash_draft_quant_mode() -> str:
    raw = os.environ.get("SGLANG_DFLASH_DRAFT_QUANT", "fp8").strip().lower()
    if raw in ("", "0", "false", "none", "off", "bf16"):
        return "none"
    if raw in ("fp8", "w8a8", "fp8_per_row"):
        return "fp8"
    if raw in ("nvfp4", "fp4"):
        return "nvfp4"
    logger.warning(
        "Unknown SGLANG_DFLASH_DRAFT_QUANT=%r; falling back to none.", raw
    )
    return "none"


def _quantize_weight_fp8_per_row(w: torch.Tensor):
    """Quantize [N, K] BF16/FP16 weight to per-row FP8 e4m3fn for fp8_scaled_mm."""
    w_f32 = w.float()
    w_max = w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    w_scale = (w_max / 448.0).contiguous()  # [N, 1] float32
    w_fp8 = (w_f32 / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return w_fp8, w_scale.view(1, -1).contiguous()


def _quantize_weight_nvfp4(w: torch.Tensor):
    """Quantize [N, K] BF16 weight to NVFP4 for flashinfer.mm_fp4(backend=cute-dsl)."""
    import flashinfer

    w_bf16 = w.to(torch.bfloat16).contiguous()
    w_gs = ((448.0 * 6.0) / w_bf16.abs().amax().float().clamp(min=1e-12)).view(1)
    w_fp4, w_sf = flashinfer.fp4_quantize(
        w_bf16,
        w_gs,
        sf_vec_size=16,
        is_sf_swizzled_layout=True,
    )
    return w_fp4, w_sf, w_gs


class QuantizedDraftLinear(nn.Module):
    """Drop-in CUDA-graph-safe quantized linear replacement for DFLASH draft layers."""

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        mode: str,
        bias: Optional[torch.Tensor] = None,
        return_tuple: bool = True,
        reduce_results: bool = False,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])
        self.mode = mode
        self.return_tuple = bool(return_tuple)
        self.reduce_results = bool(reduce_results)
        self.tp_size = int(tp_size)
        self.out_dtype = weight.dtype
        self.bias = bias.detach().clone() if bias is not None else None

        if mode == "fp8":
            from sgl_kernel import fp8_scaled_mm, sgl_per_token_quant_fp8

            self._fp8_quant = sgl_per_token_quant_fp8
            self._fp8_mm = fp8_scaled_mm
            w_fp8_nk, w_scale_row = _quantize_weight_fp8_per_row(weight)
            self.register_buffer("_w_fp8_nk", w_fp8_nk, persistent=False)
            self._w_fp8_t = self._w_fp8_nk.t()
            self.register_buffer("_w_scale_row", w_scale_row, persistent=False)
        elif mode == "nvfp4":
            import flashinfer

            self._fi = flashinfer
            w_fp4, w_sf, w_gs = _quantize_weight_nvfp4(weight)
            self.register_buffer("_w_fp4_nk", w_fp4, persistent=False)
            self.register_buffer("_w_sf", w_sf, persistent=False)
            self.register_buffer("_w_gs", w_gs, persistent=False)
            self._w_fp4_t = self._w_fp4_nk.T
            self._w_sf_t = self._w_sf.T
        else:
            raise ValueError(f"Unsupported draft quant mode: {mode!r}")

    def project(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        m = x_2d.shape[0]
        if m == 0:
            return torch.empty(
                (*orig_shape[:-1], self.out_features),
                dtype=self.out_dtype,
                device=x.device,
            )

        if self.mode == "fp8":
            x_q = torch.empty(
                (m, self.in_features), dtype=torch.float8_e4m3fn, device=x.device
            )
            x_s = torch.empty((m, 1), dtype=torch.float32, device=x.device)
            self._fp8_quant(x_2d, x_q, x_s)
            out = self._fp8_mm(
                x_q,
                self._w_fp8_t,
                x_s,
                self._w_scale_row,
                out_dtype=torch.bfloat16,
            )
        else:
            a_gs = (
                (448.0 * 6.0) / x_2d.abs().amax().float().clamp(min=1e-12)
            ).view(1)
            a_fp4, a_sf = self._fi.fp4_quantize(
                x_2d,
                a_gs,
                sf_vec_size=16,
                is_sf_swizzled_layout=True,
            )
            alpha = (1.0 / (a_gs * self._w_gs)).view(1)
            out = self._fi.mm_fp4(
                a_fp4,
                self._w_fp4_t,
                a_sf,
                self._w_sf_t,
                alpha,
                out_dtype=torch.bfloat16,
                backend="cute-dsl",
            )

        if self.reduce_results and self.tp_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        if self.bias is not None:
            out = out + self.bias
        if len(orig_shape) != 2:
            out = out.view(*orig_shape[:-1], self.out_features)
        return out

    def forward(self, x: torch.Tensor):
        out = self.project(x)
        if self.return_tuple:
            return out, None
        return out


class QuantizedDraftLMHead:
    """Draft-only quantized copy of the local sharded target lm_head weight.

    Never mutates target lm_head.weight (target verify remains 100% exact BF16).
    """

    def __init__(self, weight_slice: torch.Tensor, *, mode: str) -> None:
        self.mode = mode
        self.proj = QuantizedDraftLinear(
            weight_slice,
            mode=mode,
            bias=None,
            return_tuple=False,
            reduce_results=False,
            tp_size=1,
        )

    def __call__(self, hs: torch.Tensor) -> torch.Tensor:
        return self.proj.project(hs)


def get_dflash_draft_quant_min_elems() -> int:
    # Default 40M keeps tiny <=29M draft GEMMs (qkv/o/down/fused_kv) on PDL-fused
    # BF16 TgvGemmCuteExtKernel while quantizing heavy bandwidth-bound weights
    # (lm_head 705M, fc 173M, 5x gate_up_proj 58M -> 76% of draft weight bytes).
    raw = os.environ.get("SGLANG_DFLASH_DRAFT_QUANT_MIN_ELEMS", "40000000").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 40000000


def _can_quantize_linear(mod: nn.Module, min_elems: int = 0) -> bool:
    w = getattr(mod, "weight", None)
    if w is None or not torch.is_floating_point(w) or w.ndim != 2 or not w.is_cuda:
        return False
    n, k = int(w.shape[0]), int(w.shape[1])
    return (n % 16 == 0) and (k % 16 == 0) and n > 0 and k > 0 and (n * k >= min_elems)


def quantize_dflash_draft_model(
    draft_model: nn.Module,
    fused_kv_helper: Optional[object],
    *,
    mode: str,
    tp_rank: int = 0,
) -> int:
    """Quantize DFLASH draft linear projections in-place (draft-only; lossless under verify)."""
    if mode == "none":
        return 0

    min_elems = get_dflash_draft_quant_min_elems()
    count = 0
    # 1) draft_model.fc (32256 -> 5376, nn.Linear returning Tensor)
    fc = getattr(draft_model, "fc", None)
    if fc is not None and _can_quantize_linear(fc, min_elems):
        draft_model.fc = QuantizedDraftLinear(
            fc.weight.data,
            mode=mode,
            bias=getattr(fc, "bias", None),
            return_tuple=False,
            reduce_results=False,
            tp_size=1,
        )
        del fc
        count += 1

    # 2) fused_kv_helper.flat_kv_weight_t (5376 -> 5120 stacked across all draft layers)
    if fused_kv_helper is not None and hasattr(fused_kv_helper, "flat_kv_weight_t"):
        w_t = fused_kv_helper.flat_kv_weight_t
        if w_t is not None and torch.is_floating_point(w_t) and w_t.is_cuda:
            w_nk = w_t.t().contiguous()
            if (
                (w_nk.shape[0] % 16 == 0)
                and (w_nk.shape[1] % 16 == 0)
                and (int(w_nk.shape[0]) * int(w_nk.shape[1]) >= min_elems)
            ):
                fused_kv_helper._quantized_proj = QuantizedDraftLinear(
                    w_nk,
                    mode=mode,
                    bias=None,
                    return_tuple=False,
                    reduce_results=False,
                    tp_size=1,
                )
                fused_kv_helper._input_dtype = w_t.dtype
                fused_kv_helper.flat_kv_weight_t = None
                del w_t, w_nk
                count += 1

    # 3) All draft decoder layers' projections (qkv_proj, o_proj, gate_up_proj, down_proj)
    for layer in getattr(draft_model, "layers", []):
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            for attr, is_row in (("qkv_proj", False), ("o_proj", True)):
                mod = getattr(attn, attr, None)
                if mod is not None and _can_quantize_linear(mod, min_elems):
                    tp_sz = int(getattr(mod, "tp_size", 1))
                    red = bool(getattr(mod, "reduce_results", False)) if is_row else False
                    q_mod = QuantizedDraftLinear(
                        mod.weight.data,
                        mode=mode,
                        bias=getattr(mod, "bias", None),
                        return_tuple=True,
                        reduce_results=red,
                        tp_size=tp_sz,
                    )
                    setattr(attn, attr, q_mod)
                    del mod
                    count += 1
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            for attr, is_row in (("gate_up_proj", False), ("down_proj", True)):
                mod = getattr(mlp, attr, None)
                if mod is not None and _can_quantize_linear(mod, min_elems):
                    tp_sz = int(getattr(mod, "tp_size", 1))
                    red = bool(getattr(mod, "reduce_results", False)) if is_row else False
                    q_mod = QuantizedDraftLinear(
                        mod.weight.data,
                        mode=mode,
                        bias=getattr(mod, "bias", None),
                        return_tuple=True,
                        reduce_results=red,
                        tp_size=tp_sz,
                    )
                    setattr(mlp, attr, q_mod)
                    del mod
                    count += 1

    if count > 0:
        torch.cuda.empty_cache()
        if tp_rank == 0:
            logger.info(
                "DFLASH draft-only quantization enabled (mode=%s, projections=%d, min_elems=%d).",
                mode,
                count,
                min_elems,
            )
    return count

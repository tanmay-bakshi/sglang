import logging
import traceback

import torch
from tvm_ffi.module import Module

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils.custom_op import register_custom_op

logger = logging.getLogger(__name__)

_HEAD_DIM = 256


@cache_once
def _jit_gemma4_qkv_norm_rope_module(position_dtype: torch.dtype) -> Module:
    """Build the Gemma 4 QKV normalization, RoPE, and optional paged KV write specializations."""
    arguments = make_cpp_args(position_dtype, _HEAD_DIM, is_arch_support_pdl())
    return load_jit(
        "gemma4_qkv_norm_rope_v2",
        *arguments,
        cuda_files=["elementwise/gemma4_qkv_norm_rope.cuh"],
        cuda_wrappers=[
            (
                "gemma4_qkv_norm_rope",
                f"gemma4_qkv_norm_rope<{arguments}>",
            ),
            (
                "gemma4_qkv_norm_rope_kv_write",
                f"gemma4_qkv_norm_rope_kv_write<{arguments}>",
            ),
        ],
    )


@torch.compiler.assume_constant_result
@cache_once
def can_use_gemma4_qkv_norm_rope(
    position_dtype: torch.dtype,
    activation_dtype: torch.dtype,
    head_dim: int,
) -> bool:
    if position_dtype not in (torch.int32, torch.int64):
        return False
    if activation_dtype != torch.bfloat16 or head_dim != _HEAD_DIM:
        return False

    try:
        _jit_gemma4_qkv_norm_rope_module(position_dtype)
    except Exception:
        logger.warning(
            "Failed to build the Gemma 4 fused QKV normalization and RoPE kernel:\n%s",
            traceback.format_exc(),
        )
        return False
    return True


@register_custom_op(
    op_name="gemma4_qkv_norm_rope_out",
    mutates_args=["qkv"],
)
def gemma4_qkv_norm_rope_out(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
) -> None:
    module = _jit_gemma4_qkv_norm_rope_module(positions.dtype)
    module.gemma4_qkv_norm_rope(
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        num_q_heads,
        num_kv_heads,
        eps,
    )


def gemma4_qkv_norm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
) -> None:
    gemma4_qkv_norm_rope_out(
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        num_q_heads,
        num_kv_heads,
        eps,
    )


@register_custom_op(
    op_name="gemma4_qkv_norm_rope_kv_write_out",
    mutates_args=["qkv", "k_cache", "v_cache"],
)
def gemma4_qkv_norm_rope_kv_write_out(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out_cache_loc: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
) -> None:
    module = _jit_gemma4_qkv_norm_rope_module(positions.dtype)
    module.gemma4_qkv_norm_rope_kv_write(
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        k_cache,
        v_cache,
        out_cache_loc,
        num_q_heads,
        num_kv_heads,
        eps,
    )


def gemma4_qkv_norm_rope_kv_write(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out_cache_loc: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
) -> None:
    gemma4_qkv_norm_rope_kv_write_out(
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        k_cache,
        v_cache,
        out_cache_loc,
        num_q_heads,
        num_kv_heads,
        eps,
    )

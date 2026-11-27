"""Design C 640-dim overlapping Full-Attention KV Cache for Gemma 4 (attention_k_eq_v).

For Gemma 4 full-attention layers (head_dim=512, attention_k_eq_v=True,
partial_rotary_factor=0.25 -> 128 rotated dims [0:64, 256:320], 384 NoPE dims
[64:256, 320:512]) with uniform scalar k_norm.weight = c_L:
  - K_unscaled and V share the exact 384 unrotated (NoPE) dimensions.
  - Storing [V_r(128) | NoPE(384) | K_r(128)] in a single contiguous BF16 buffer
    [num_slots, head_num, 640] reduces Full-Attention KV HBM footprint and read
    bandwidth by 37.5% (640 vs 1024 dims per token-head).
  - Unmodified FlashInfer TRTLLM MHA prefill and decode kernels consume zero-copy
    strided 4D HND views:
        k_view = hnd_view[..., 128:640]  # [NoPE(384) | K_r(128)]
        v_view = hnd_view[...,   0:512]  # [V_r(128)  | NoPE(384)]
    with c_L folded into RadixAttention.scaling (bmm1_scale) and o_proj input
    columns statically permuted per head by [0:64, 256:320, 64:256, 320:512]
    (all 64-element aligned, preserving NVFP4 16-element quantization blocks).
"""

from __future__ import annotations

import logging
import os
from contextlib import nullcontext
from typing import List, Optional, Tuple

import numpy as np
import torch
import triton
import triton.language as tl

from sglang.srt.mem_cache.memory_pool import (
    GPU_MEMORY_TYPE_KV_CACHE,
    MHATokenToKVPool,
    maybe_detect_oob,
    unwrap_write_loc,
)

logger = logging.getLogger(__name__)


def is_gemma4_design_c_kv640_enabled(model_config, server_args) -> bool:
    """Return True when Design C 640-dim overlapping full KV cache can be activated."""
    if os.environ.get("SGLANG_GEMMA4_DESIGN_C_KV640", "1") == "0":
        return False
    if model_config is None or server_args is None:
        return False
    hf_text_cfg = getattr(model_config, "hf_text_config", None)
    if hf_text_cfg is None:
        return False
    model_type = getattr(hf_text_cfg, "model_type", "")
    if model_type not in ("gemma4_text", "gemma4"):
        return False
    if not getattr(hf_text_cfg, "attention_k_eq_v", False):
        return False
    if int(getattr(model_config, "head_dim", 0)) != 512:
        return False
    if int(getattr(model_config, "v_head_dim", 512)) != 512:
        return False
    # Check partial_rotary_factor == 0.25 on full_attention layers
    rope_params = getattr(hf_text_cfg, "rope_parameters", None) or {}
    full_rope = rope_params.get("full_attention", {}) if isinstance(rope_params, dict) else {}
    prf = float(full_rope.get("partial_rotary_factor", 1.0))
    if abs(prf - 0.25) > 1e-6:
        return False
    # Only supported when full_attention layers exist and have no cross-layer KV sharing
    if int(getattr(hf_text_cfg, "num_kv_shared_layers", 0) or 0) > 0:
        return False
    full_ids = getattr(model_config, "full_attention_layer_ids", None)
    if not full_ids:
        return False
    # Require BF16 KV cache
    kv_dtype = str(getattr(server_args, "kv_cache_dtype", "auto")).lower()
    if kv_dtype not in ("bfloat16", "auto"):
        return False
    if getattr(model_config, "dtype", None) != torch.bfloat16 and kv_dtype == "auto":
        return False
    # Require TRTLLM MHA backend for both prefill and decode
    attn_backend = getattr(server_args, "attention_backend", None)
    dec_backend = getattr(server_args, "decode_attention_backend", None)
    pre_backend = getattr(server_args, "prefill_attention_backend", None)
    if attn_backend != "trtllm_mha":
        return False
    if dec_backend not in (None, "trtllm_mha"):
        return False
    if pre_backend not in (None, "trtllm_mha"):
        return False
    # Incompatible pool layouts / modes
    if getattr(server_args, "enable_unified_memory", False):
        return False
    if getattr(server_args, "enable_page_major_kv_layout", False):
        return False
    if getattr(server_args, "disable_hybrid_swa_memory", False):
        return False
    if getattr(server_args, "enable_prefill_context_parallel", False):
        return False
    if getattr(server_args, "dcp_size", 1) != 1:
        return False
    if getattr(server_args, "disaggregation_mode", "null") != "null":
        return False
    return True


@triton.jit
def _store_kv640_from_kv_kernel(
    k_ptr,
    v_ptr,
    kv640_ptr,
    loc_ptr,
    k_stride_t,
    k_stride_h,
    v_stride_t,
    v_stride_h,
    buf_stride_t,
    buf_stride_h,
    num_tokens,
    NUM_KV_HEADS: tl.constexpr,
):
    """Scatter pre-permuted K=[NoPE(384)|K_r(128)] and V=[V_r(128)|NoPE(384)] into
    contiguous [num_slots, NUM_KV_HEADS, 640] = [V_r(128) | NoPE(384) | K_r(128)].
    """
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    if pid_t >= num_tokens:
        return
    slot = tl.load(loc_ptr + pid_t).to(tl.int64)
    if slot < 0:
        return

    dst_base = kv640_ptr + slot * buf_stride_t + pid_h * buf_stride_h
    v_base = v_ptr + pid_t * v_stride_t + pid_h * v_stride_h
    k_base = k_ptr + pid_t * k_stride_t + pid_h * k_stride_h

    # Copy V[0:512] = [V_r(128) | NoPE(384)] -> dst[0:512]
    offs_512 = tl.arange(0, 512)
    v_vals = tl.load(v_base + offs_512)
    tl.store(dst_base + offs_512, v_vals)

    # Copy K[384:512] = K_r(128) -> dst[512:640]
    offs_128 = tl.arange(0, 128)
    kr_vals = tl.load(k_base + 384 + offs_128)
    tl.store(dst_base + 512 + offs_128, kr_vals)


def store_kv640_from_kv(
    k_perm: torch.Tensor,
    v_perm: torch.Tensor,
    kv640_buf: torch.Tensor,
    loc: torch.Tensor,
) -> None:
    """Write pre-permuted contiguous K [N, H, 512] and V [N, H, 512] into kv640_buf."""
    n_tok = k_perm.shape[0]
    if n_tok == 0:
        return
    n_heads = k_perm.shape[1]
    grid = (n_tok, n_heads)
    _store_kv640_from_kv_kernel[grid](
        k_perm,
        v_perm,
        kv640_buf,
        loc,
        k_perm.stride(0),
        k_perm.stride(1),
        v_perm.stride(0),
        v_perm.stride(1),
        kv640_buf.stride(0),
        kv640_buf.stride(1),
        n_tok,
        NUM_KV_HEADS=n_heads,
        num_warps=4,
    )


class DesignCKV640TokenToKVPool(MHATokenToKVPool):
    """Single-buffer 640-dim overlapping Full-Attention KV cache pool (NHD slot-major).

    Physical storage per full layer:
        kv_buffer[l]: [size + page_size, head_num, 640] BF16 (contiguous token rows).
    Zero-copy 4D HND strided views exposed via get_kv_buffer(l):
        k_view: [num_pages, head_num, page_size, 512] = hnd[..., 128:640]
        v_view: [num_pages, head_num, page_size, 512] = hnd[...,   0:512]
    """

    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        rotary_dim: int = 128,
        **kwargs,
    ):
        assert head_dim == 512, f"DesignCKV640 expects head_dim=512, got {head_dim}"
        assert rotary_dim == 128, f"DesignCKV640 expects rotary_dim=128, got {rotary_dim}"
        assert dtype == torch.bfloat16, f"DesignCKV640 expects bfloat16, got {dtype}"
        self.is_design_c_kv640 = True
        self.rotary_dim = int(rotary_dim)
        self.kv_packed_dim = int(head_dim + rotary_dim)  # 640
        self.kv_cache_dim = int(head_num * self.kv_packed_dim)  # 1280 for nkv=2
        # Disable base HND/copy setup that assumes separate contiguous k_buffer/v_buffer
        kwargs["enable_kv_cache_copy"] = False
        kwargs["kv_cache_layout"] = "nhd"
        super().__init__(
            size=size,
            page_size=page_size,
            dtype=dtype,
            head_num=head_num,
            head_dim=head_dim,
            layer_num=layer_num,
            device=device,
            enable_memory_saver=enable_memory_saver,
            **kwargs,
        )
        # Ensure contiguous per-layer kv_buffer pointers/strides are always available for HiCache.
        self._init_data_ptrs_and_strides()

    def _slot_move_pointer_buffers(self):
        return list(self.kv_buffer)

    def _create_buffers_normal(self):
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.enable_custom_mem_pool
                else nullcontext()
            ):
                num_slots = self.size + self.page_size
                assert num_slots % self.page_size == 0
                num_pages = num_slots // self.page_size
                self.num_pages = num_pages
                self.kv_buffer: List[torch.Tensor] = [
                    torch.zeros(
                        (num_slots, self.head_num, self.kv_packed_dim),
                        dtype=self.store_dtype,
                        device=self.device,
                    )
                    for _ in range(self.layer_num)
                ]
                self.k_buffer: List[torch.Tensor] = []
                self.v_buffer: List[torch.Tensor] = []
                for buf in self.kv_buffer:
                    hnd = buf.view(
                        num_pages, self.page_size, self.head_num, self.kv_packed_dim
                    ).permute(0, 2, 1, 3)
                    self.k_buffer.append(hnd[..., self.rotary_dim : self.kv_packed_dim])
                    self.v_buffer.append(hnd[..., : self.head_dim])

    def _build_kv_buffer_descs(self):
        itemsize = self.store_dtype.itemsize
        num_slots = self.size + self.page_size
        shape = (num_slots, self.head_num, self.kv_packed_dim)
        row_bytes = int(np.prod(shape[1:])) * itemsize
        return [
            (f"kv640_{layer}", shape, row_bytes, 1)
            for layer in range(self.layer_num)
        ]

    def get_kv_size_bytes(self):
        if not getattr(self, "kv_buffer", None):
            return 0, 0
        total = sum(b.numel() * b.element_size() for b in self.kv_buffer)
        return total, 0

    def get_packed_kv_buffer(self, layer_id: int) -> torch.Tensor:
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
        return self.kv_buffer[layer_id - self.start_layer]

    def _get_key_buffer(self, layer_id: int):
        return self.k_buffer[layer_id - self.start_layer]

    def _get_value_buffer(self, layer_id: int):
        return self.v_buffer[layer_id - self.start_layer]

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        layer_id_override: Optional[int] = None,
        dcp_kv_mask: Optional[torch.Tensor] = None,
    ):
        loc, _, _ = unwrap_write_loc(loc_info)
        maybe_detect_oob(loc, 0, self.size + self.page_size, "set_kv_buffer (DesignCKV640)")
        layer_id = layer_id_override if layer_id_override is not None else layer.layer_id
        local_layer_id = layer_id - self.start_layer
        buf = self.kv_buffer[local_layer_id]
        k_3d = cache_k.reshape(-1, self.head_num, self.head_dim)
        v_3d = cache_v.reshape(-1, self.head_num, self.head_dim)
        store_kv640_from_kv(k_3d, v_3d, buf, loc)

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        if self.layer_num == 0 or tgt_loc.numel() == 0:
            return
        size_limit = self.size + self.page_size
        maybe_detect_oob(tgt_loc, 0, size_limit, "move_kv_cache tgt_loc (DesignCKV640)")
        maybe_detect_oob(src_loc, 0, size_limit, "move_kv_cache src_loc (DesignCKV640)")
        for buf in self.kv_buffer:
            buf[tgt_loc] = buf[src_loc]

    def clear(self):
        for buf in self.kv_buffer:
            buf.zero_()

    def get_cpu_copy(self, indices, mamba_indices=None):
        torch.cuda.synchronize()
        kv_cache_cpu = []
        chunk_size = self.cpu_offloading_chunk_size
        for layer_id in range(self.layer_num):
            kv_cache_cpu.append([])
            for i in range(0, len(indices), chunk_size):
                chunk_indices = indices[i : i + chunk_size]
                kv_cpu = self.kv_buffer[layer_id][chunk_indices].to(
                    "cpu", non_blocking=True
                )
                kv_cache_cpu[-1].append(kv_cpu)
        torch.cuda.synchronize()
        return kv_cache_cpu

    def load_cpu_copy(self, kv_cache_cpu, indices, mamba_indices=None):
        torch.cuda.synchronize()
        chunk_size = self.cpu_offloading_chunk_size
        for layer_id in range(self.layer_num):
            for i in range(0, len(indices), chunk_size):
                chunk_indices = indices[i : i + chunk_size]
                kv_cpu = kv_cache_cpu[layer_id][i // chunk_size]
                self.kv_buffer[layer_id][chunk_indices] = kv_cpu.to(
                    self.device, non_blocking=True
                )
        torch.cuda.synchronize()

    def get_contiguous_buf_infos(self):
        data_ptrs = [b.data_ptr() for b in self.kv_buffer]
        data_lens = [b.nbytes for b in self.kv_buffer]
        item_lens = [
            self.head_num * self.kv_packed_dim * self.store_dtype.itemsize
            for _ in range(self.layer_num)
        ]
        return data_ptrs, data_lens, item_lens


def _permute_o_proj_input_cols_design_c(o_proj, num_q_heads: int, head_dim: int = 512) -> bool:
    """Permute o_proj input columns within each local Q head from canonical [0:512]
    to Design-C V layout [0:64, 256:320, 64:256, 320:512].

    All four segments are exact multiples of 64 (4x NVFP4 16-element blocks), so
    NVFP4 packed weights (uint8, 2 vals/byte) and weight_scale (fp8, 1 scale / 16 vals)
    permute cleanly with zero block splits BEFORE process_weights_after_loading().
    """
    assert head_dim == 512
    weight = getattr(o_proj, "weight", None)
    if weight is None:
        return False

    def _perm_blocks(t: torch.Tensor, dim_per_head: int) -> torch.Tensor:
        # 4 segments in ratios [64, 64, 192, 192] / 512 = [1/8, 1/8, 3/8, 3/8]
        # Orig order: [A=0:1/8, B=1/8:4/8, C=4/8:5/8, D=5/8:8/8]
        # Dest order: [A, C, B, D]
        u = dim_per_head // 8
        assert u * 8 == dim_per_head
        v = t.view(t.shape[0], num_q_heads, dim_per_head)
        return torch.cat(
            [
                v[:, :, 0:u],
                v[:, :, 4 * u : 5 * u],
                v[:, :, u : 4 * u],
                v[:, :, 5 * u : 8 * u],
            ],
            dim=-1,
        ).reshape_as(t).contiguous()

    if weight.dtype == torch.uint8:
        # NVFP4 packed: [out, num_q_heads * 256], weight_scale: [out, num_q_heads * 32]
        if weight.shape[1] != num_q_heads * (head_dim // 2):
            return False
        weight_scale = getattr(o_proj, "weight_scale", None)
        if weight_scale is None or weight_scale.shape[1] != num_q_heads * (head_dim // 16):
            return False
        weight.data.copy_(_perm_blocks(weight.data, head_dim // 2))
        weight_scale.data.copy_(_perm_blocks(weight_scale.data, head_dim // 16))
        return True
    elif torch.is_floating_point(weight):
        if weight.shape[1] != num_q_heads * head_dim:
            return False
        weight.data.copy_(_perm_blocks(weight.data, head_dim))
        return True
    return False


def maybe_enable_gemma4_design_c_kv640(text_model, model_config=None, server_args=None) -> bool:
    """Validate Gemma 4 full-attention layers post-load and activate Design C 640-dim KV.

    Must be called at the end of load_weights(), BEFORE quant_method.process_weights_after_loading()
    swizzles NVFP4 weight_scale tensors.
    """
    if os.environ.get("SGLANG_GEMMA4_DESIGN_C_KV640", "1") == "0":
        return False
    if server_args is None:
        try:
            from sglang.srt.server_args import get_global_server_args
            server_args = get_global_server_args()
        except Exception:
            return False
    if model_config is None:
        # Reconstruct lightweight check directly from text_model.config + server_args
        cfg = getattr(text_model, "config", None)
        if cfg is None or not getattr(cfg, "attention_k_eq_v", False):
            return False
        attn_backend = getattr(server_args, "attention_backend", None)
        if attn_backend != "trtllm_mha":
            return False
        if getattr(server_args, "decode_attention_backend", None) not in (None, "trtllm_mha"):
            return False
        if getattr(server_args, "prefill_attention_backend", None) not in (None, "trtllm_mha"):
            return False
        kv_dtype = str(getattr(server_args, "kv_cache_dtype", "auto")).lower()
        if kv_dtype not in ("bfloat16", "auto"):
            return False
        if (
            getattr(server_args, "enable_unified_memory", False)
            or getattr(server_args, "enable_page_major_kv_layout", False)
            or getattr(server_args, "disable_hybrid_swa_memory", False)
            or getattr(server_args, "enable_prefill_context_parallel", False)
            or getattr(server_args, "dcp_size", 1) != 1
            or getattr(server_args, "disaggregation_mode", "null") != "null"
        ):
            return False
        if int(getattr(cfg, "num_kv_shared_layers", 0) or 0) > 0:
            return False
    else:
        if not is_gemma4_design_c_kv640_enabled(model_config, server_args):
            return False

    # Inspect all full-attention layers first; enable only if EVERY full layer qualifies.
    full_attns = []
    for layer in getattr(text_model, "layers", []):
        if not getattr(layer, "is_full_attention", False):
            continue
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            return False
        if getattr(attn, "_design_c_kv640", False):
            continue
        if (
            not getattr(attn, "use_qk_proj", False)
            or getattr(attn, "is_kv_shared_layer", False)
            or int(getattr(attn, "head_dim", 0)) != 512
            or getattr(attn.rotary_emb, "rope_angles", 0) != 64
            or not getattr(attn.rotary_emb, "is_neox_style", False)
            or attn.q_norm.scale_shift != 0.0
            or attn.k_norm.scale_shift != 0.0
            or attn.v_norm.with_scale
            or attn.q_norm.eps != attn.k_norm.eps
            or attn.q_norm.eps != attn.v_norm.eps
        ):
            return False
        k_w = attn.k_norm.weight.data.float()
        if float((k_w.max() - k_w.min()).item()) > 1e-6:
            logger.warning(
                "Design C KV640 skipped: layer %s k_norm.weight is not uniform scalar (span=%.6e).",
                attn.layer_id,
                float((k_w.max() - k_w.min()).item()),
            )
            return False
        full_attns.append((attn, float(k_w[0].item())))

    if not full_attns:
        return False

    # Apply scalar fold and o_proj column permutation atomically across all full layers.
    for attn, c_l in full_attns:
        ok = _permute_o_proj_input_cols_design_c(attn.o_proj, attn.num_heads, attn.head_dim)
        if not ok:
            raise RuntimeError(
                f"Design C KV640 failed to permute o_proj on layer {attn.layer_id} "
                f"(weight shape={tuple(attn.o_proj.weight.shape)}, dtype={attn.o_proj.weight.dtype})."
            )
        attn.attn.scaling = float(attn.attn.scaling) * c_l
        attn._design_c_kv640 = True
        attn._design_c_k_scale = c_l

    logger.info(
        "Enabled Gemma 4 Design C 640-dim overlapping Full-KV cache on %d full layers "
        "(k_norm scalar folded into bmm1_scale, o_proj input cols statically permuted).",
        len(full_attns),
    )
    return True

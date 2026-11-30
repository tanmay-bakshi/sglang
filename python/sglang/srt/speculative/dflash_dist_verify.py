"""Monotonic-softcap distributed top-k & greedy DFLASH target verify helpers.

Eliminates the full-vocab TP AllGather (131k -> 262k BF16), permute, BF16->FP32
cast, full-vocab softcap, and dense 262k target/draft probability buffers during
DFLASH target verification when no grammar/penalties/custom-logit-processor are
active and either greedy or top_k <= 128 applies.

All hot packing, unpacking, softcap, temperature, softmax, top-p renorm, compact
candidate matching, decision packing, and output finalization run in fused Triton
kernels backed by cached static scratch buffers (cutting ~75 eager PyTorch ops /
~2.8 ms CPU down to ~8 GPU ops / <0.4 ms CPU).

Mathematical exactness:
  1. Softcap f(x) = C * tanh(x / C) (C > 0) and temperature scaling x / T (T > 0)
     are strictly monotonically increasing, so top_k(f(x) / T) == top_k(x).
  2. Distributed top_k across disjoint TP vocab shards S_0, ..., S_{P-1} satisfies
     top_k(union_r S_r) == top_k(union_r top_k(S_r)).
  3. Greedy argmax packs (order_preserving_u16(bf16) << 32) | (0xFFFFFFFF - global_id)
     into a single int64 so one tiny AllGather + max reproduces the exact first-max
     lowest-vocab-id tie breaking of full-vocab torch.argmax.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import flashinfer
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from sglang.srt.speculative.dflash_utils import (
    _get_or_create_chain_verify_buffers,
    tree_speculative_sampling_target_only,
)

MAX_DIST_VERIFY_TOP_K = 128
_INV_ID_MASK = 0xFFFFFFFF

# Static scratch buffers keyed by (device_index, tp_size, bs, L, k_local).
# All tensors are consumed synchronously on the current stream within one verify call.
_DIST_VERIFY_SCRATCH: Dict[Tuple[int, int, int, int, int], Tuple[torch.Tensor, ...]] = {}
_DIST_GREEDY_SCRATCH: Dict[Tuple[int, int, int], Tuple[torch.Tensor, ...]] = {}


@triton.jit
def _pack_bf16_id_i64_kernel(
    vals_i16_ptr,
    ids_ptr,
    out_ptr,
    n_elements,
    org_vocab_start,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    u16 = tl.load(vals_i16_ptr + offs, mask=mask, other=0).to(tl.int64) & 0xFFFF
    # Normalize -0.0 (0x8000) to +0.0 (0x0000) for exact IEEE equality
    u16 = tl.where(u16 == 0x8000, 0, u16)
    is_neg = (u16 & 0x8000) != 0
    ord_u16 = tl.where(is_neg, (~u16) & 0xFFFF, u16 ^ 0x8000)
    gid = tl.load(ids_ptr + offs, mask=mask, other=0).to(tl.int64) + org_vocab_start
    inv_id = 0xFFFFFFFF - (gid & 0xFFFFFFFF)
    packed = (ord_u16 << 32) | inv_id
    tl.store(out_ptr + offs, packed, mask=mask)


@triton.jit
def _select_best_packed_id_kernel(
    packed_all_ptr,
    out_ids_ptr,
    n_elements,
    TP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    best = tl.load(packed_all_ptr + offs, mask=mask, other=0)
    for r in tl.static_range(1, TP_SIZE):
        cand = tl.load(packed_all_ptr + r * n_elements + offs, mask=mask, other=0)
        best = tl.maximum(best, cand)
    gid = 0xFFFFFFFF - (best & 0xFFFFFFFF)
    tl.store(out_ids_ptr + offs, gid, mask=mask)


@triton.jit
def _dist_topk_post_merge_compact_kernel(
    topk_packed_ptr,
    candidates_ptr,
    temps_ptr,
    top_ks_ptr,
    top_ps_ptr,
    softcap,
    topk_ids_ptr,
    compact_probs_ptr,
    compact_draft_zeros_ptr,
    compact_cands_ptr,
    K: tl.constexpr,
    L: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    HAS_PER_REQ_TOPK: tl.constexpr,
    HAS_TOP_P: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // L
    t = row % L
    j = tl.arange(0, BLOCK_K)
    mask = j < K

    p_i64 = tl.load(topk_packed_ptr + row * K + j, mask=mask, other=0)
    ord_u16 = (p_i64 >> 32) & 0xFFFF
    is_nonneg = (ord_u16 & 0x8000) != 0
    u16 = tl.where(is_nonneg, ord_u16 ^ 0x8000, (~ord_u16) & 0xFFFF)
    # BF16 bits are the upper 16 bits of IEEE-754 FP32 (exact lossless conversion).
    val_f32 = (u16.to(tl.int32) << 16).to(tl.float32, bitcast=True)
    gid = 0xFFFFFFFF - (p_i64 & 0xFFFFFFFF)
    tl.store(topk_ids_ptr + row * K + j, gid, mask=mask)

    if HAS_SOFTCAP:
        val_f32 = softcap * libdevice.tanh(val_f32 / softcap)

    temp = tl.load(temps_ptr + b).to(tl.float32)
    temp = tl.maximum(temp, 1e-6)
    val_f32 = val_f32 / temp

    if HAS_PER_REQ_TOPK:
        req_k = tl.load(top_ks_ptr + b).to(tl.int32)
        req_k = tl.maximum(1, tl.minimum(req_k, K))
        valid = j < req_k
    else:
        valid = mask

    val_f32 = tl.where(valid, val_f32, float("-inf"))
    max_v = tl.max(val_f32, axis=0)
    ex = tl.where(valid, tl.exp(val_f32 - max_v), 0.0)
    sum_ex = tl.sum(ex, axis=0)
    probs = ex / tl.maximum(sum_ex, 1e-30)

    if HAS_TOP_P:
        top_p = tl.load(top_ps_ptr + b).to(tl.float32)
        csum_incl = tl.cumsum(probs, axis=0)
        csum_excl = csum_incl - probs
        # Match FlashInfer TopPRenormProbKernel: keep all tokens with prob >= pivot
        in_prefix = valid & ((top_p >= 1.0) | (csum_excl < top_p) | (j == 0))
        pivot = tl.min(tl.where(in_prefix, probs, 2.0), axis=0)
        keep = valid & (probs >= pivot)
        probs = tl.where(keep, probs, 0.0)
        probs = probs / tl.maximum(tl.sum(probs, axis=0), 1e-30)

    out_row = compact_probs_ptr + row * (K + 1)
    tl.store(out_row + j, probs, mask=mask)
    tl.store(out_row + K + j, 0.0, mask=(j == 0))

    # Re-zero cached draft_probs buffer in the same fused kernel:
    # tree_speculative_sampling_target_only mutates draft_probs in place on rejections
    # (sgl-kernel/csrc/speculative/speculative_sampling.cuh:92).
    dz_row = compact_draft_zeros_ptr + row * (K + 1)
    tl.store(dz_row + j, tl.zeros([BLOCK_K], dtype=tl.float32), mask=mask)
    tl.store(dz_row + K + j, 0.0, mask=(j == 0))

    if t == 0:
        tl.store(compact_cands_ptr + b * L + j, K, mask=(j == 0))
    if t < L - 1:
        cand_next = tl.load(candidates_ptr + b * L + (t + 1)).to(tl.int64)
        matched_slot = tl.min(tl.where(mask & (gid == cand_next), j, K), axis=0)
        tl.store(compact_cands_ptr + b * L + (t + 1) + j, matched_slot, mask=(j == 0))


@triton.jit
def _dist_verify_pack_decision_kernel(
    accept_token_num_ptr,
    accept_index_ptr,
    predicts_ptr,
    topk_ids_ptr,
    decision_buf_ptr,
    bs,
    K: tl.constexpr,
    L: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    b = tl.arange(0, BLOCK_B)
    mask = b < bs
    al = tl.load(accept_token_num_ptr + b, mask=mask, other=0).to(tl.int64)
    al = tl.maximum(0, tl.minimum(al, L - 1))
    last_idx = tl.load(accept_index_ptr + b * L + al, mask=mask, other=0).to(tl.int64)
    slot = tl.load(predicts_ptr + last_idx, mask=mask, other=0).to(tl.int64)
    # If speculative sampling ever hits sentinel d-1 (= K), fall back to rank-0 (highest-prob), never K-1.
    slot = tl.where((slot < 0) | (slot >= K), 0, slot)
    bonus = tl.load(topk_ids_ptr + (b * L + al) * K + slot, mask=mask, other=0).to(tl.int64)
    tl.store(decision_buf_ptr + b, al, mask=mask)
    tl.store(decision_buf_ptr + bs + b, bonus, mask=mask)


@triton.jit
def _dist_verify_finalize_out_kernel(
    decision_buf_ptr,
    candidates_ptr,
    prefix_lens_ptr,
    accept_lens_out_ptr,
    commit_lens_out_ptr,
    bonus_ids_out_ptr,
    out_tokens_out_ptr,
    new_seq_lens_out_ptr,
    bs,
    L: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    b = tl.program_id(0)
    t = tl.arange(0, BLOCK_L)
    mask = t < L
    al = tl.load(decision_buf_ptr + b).to(tl.int64)
    bonus = tl.load(decision_buf_ptr + bs + b).to(tl.int64)
    pref = tl.load(prefix_lens_ptr + b).to(tl.int64)

    c_next = tl.load(candidates_ptr + b * L + (t + 1), mask=(t < L - 1), other=0).to(tl.int64)
    tok = tl.where(t == al, bonus, tl.where(t < L - 1, c_next, 0))
    tl.store(out_tokens_out_ptr + b * L + t, tok, mask=mask)

    is0 = t == 0
    tl.store(accept_lens_out_ptr + b + t, al.to(tl.int32), mask=is0)
    tl.store(commit_lens_out_ptr + b + t, (al + 1).to(tl.int32), mask=is0)
    tl.store(bonus_ids_out_ptr + b + t, bonus, mask=is0)
    tl.store(new_seq_lens_out_ptr + b + t, pref + al + 1, mask=is0)


def pack_bf16_and_id_to_i64_into(
    vals_bf16: torch.Tensor,
    ids: torch.Tensor,
    org_vocab_start: int,
    out_i64: torch.Tensor,
) -> torch.Tensor:
    """Single-kernel Triton pack of BF16 values + local/global IDs into order-preserving int64."""
    v = vals_bf16 if vals_bf16.is_contiguous() else vals_bf16.contiguous()
    idx = ids if ids.is_contiguous() else ids.contiguous()
    n = int(v.numel())
    if n == 0:
        return out_i64
    block = 256 if n >= 256 else max(32, triton.next_power_of_2(n))
    grid = (triton.cdiv(n, block),)
    _pack_bf16_id_i64_kernel[grid](
        v.view(torch.int16),
        idx,
        out_i64,
        n,
        int(org_vocab_start),
        BLOCK=block,
        num_warps=4 if block >= 128 else 2,
    )
    return out_i64


def pack_bf16_and_id_to_i64(
    vals_bf16: torch.Tensor, global_ids: torch.Tensor
) -> torch.Tensor:
    """Pack BF16 values and int64 global vocab IDs into order-preserving int64 keys."""
    out = torch.empty(vals_bf16.shape, dtype=torch.int64, device=vals_bf16.device)
    return pack_bf16_and_id_to_i64_into(vals_bf16, global_ids, 0, out)


def unpack_i64_to_bf16_and_id(
    packed: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inverse of pack_bf16_and_id_to_i64 -> (vals_bf16, global_ids_i64)."""
    ord_u16 = (packed >> 32) & 0xFFFF
    is_nonneg = (ord_u16 & 0x8000) != 0
    u16 = torch.where(is_nonneg, ord_u16 ^ 0x8000, (~ord_u16) & 0xFFFF)
    vals_bf16 = u16.to(torch.uint16).view(torch.bfloat16)
    global_ids = _INV_ID_MASK - (packed & _INV_ID_MASK)
    return vals_bf16, global_ids


def select_best_packed_id_into(
    packed_all: torch.Tensor,
    tp_size: int,
    out_ids: torch.Tensor,
) -> torch.Tensor:
    """Single-kernel Triton max-over-TP-ranks + global ID unpack into out_ids."""
    n = int(out_ids.numel())
    if n == 0:
        return out_ids
    block = 256 if n >= 256 else max(32, triton.next_power_of_2(n))
    grid = (triton.cdiv(n, block),)
    _select_best_packed_id_kernel[grid](
        packed_all,
        out_ids,
        n,
        TP_SIZE=int(tp_size),
        BLOCK=block,
        num_warps=4 if block >= 128 else 2,
    )
    return out_ids


def _get_greedy_scratch(device: torch.device, tp_size: int, n: int):
    key = (int(device.index or 0), int(tp_size), int(n))
    bufs = _DIST_GREEDY_SCRATCH.get(key)
    if bufs is None:
        packed_local = torch.empty((n,), dtype=torch.int64, device=device)
        packed_all = torch.empty((tp_size * n,), dtype=torch.int64, device=device)
        out_ids = torch.empty((n,), dtype=torch.int64, device=device)
        bufs = (packed_local, packed_all, out_ids)
        _DIST_GREEDY_SCRATCH[key] = bufs
    return bufs


def dist_greedy_argmax_bf16(
    *,
    local_logits: torch.Tensor,
    org_vocab_start: int,
    tp_group,
) -> torch.Tensor:
    """Distributed greedy argmax over sharded BF16 logits using 1 packed int64 AllGather."""
    local_max, local_arg = torch.max(local_logits, dim=-1)
    if tp_group is None or int(tp_group.world_size) <= 1:
        return (local_arg + org_vocab_start) if org_vocab_start else local_arg

    n = int(local_max.shape[0])
    tp_size = int(tp_group.world_size)
    packed_local, packed_all, out_ids = _get_greedy_scratch(
        local_logits.device, tp_size, n
    )
    pack_bf16_and_id_to_i64_into(local_max, local_arg, org_vocab_start, packed_local)
    tp_group.all_gather_into_tensor(packed_all, packed_local)
    return select_best_packed_id_into(packed_all, tp_size, out_ids)


def _get_dist_verify_scratch(
    device: torch.device, tp_size: int, bs: int, draft_token_num: int, k_local: int
):
    key = (
        int(device.index or 0),
        int(tp_size),
        int(bs),
        int(draft_token_num),
        int(k_local),
    )
    bufs = _DIST_VERIFY_SCRATCH.get(key)
    if bufs is None:
        num_rows = bs * draft_token_num
        packed_local = torch.empty((num_rows, k_local), dtype=torch.int64, device=device)
        packed_all = torch.empty(
            (tp_size, num_rows, k_local), dtype=torch.int64, device=device
        )
        topk_ids = torch.empty(
            (bs, draft_token_num, k_local), dtype=torch.int64, device=device
        )
        compact_probs = torch.empty(
            (bs, draft_token_num, k_local + 1), dtype=torch.float32, device=device
        )
        compact_draft_zeros = torch.zeros(
            (bs, draft_token_num, k_local + 1), dtype=torch.float32, device=device
        )
        compact_cands = torch.empty(
            (bs, draft_token_num), dtype=torch.int64, device=device
        )
        decision_buf = torch.empty((2, bs), dtype=torch.int64, device=device)
        uniform_flat = torch.empty(
            (bs * (draft_token_num + 1),), dtype=torch.float32, device=device
        )
        bufs = (
            packed_local,
            packed_all,
            topk_ids,
            compact_probs,
            compact_draft_zeros,
            compact_cands,
            decision_buf,
            uniform_flat,
        )
        _DIST_VERIFY_SCRATCH[key] = bufs
    return bufs


def dist_topk_sampling_verify_to_decision(
    *,
    local_logits: torch.Tensor,
    candidates: torch.Tensor,
    sampling_info: Any,
    org_vocab_start: int,
    tp_group,
    final_logit_softcapping: float = 0.0,
    max_top_k: int,
    uniform_top_k_value: Optional[int] = None,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
    uniform_samples: Optional[torch.Tensor] = None,
    uniform_samples_for_final_sampling: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused distributed top-k DFLASH verify returning static [2, bs] int64 (accept_len, bonus).

    Caller broadcasts the returned [2, bs] buffer across decision_group (if world_size > 1)
    and then calls finalize_dist_verify_outputs() to populate the ring-buffered outputs.
    """
    bs, draft_token_num = candidates.shape
    num_rows = bs * draft_token_num
    device = local_logits.device
    k_local = int(max_top_k)
    assert 0 < k_local <= MAX_DIST_VERIFY_TOP_K

    tp_size = int(tp_group.world_size) if tp_group is not None else 1
    (
        packed_local,
        packed_all,
        topk_ids,
        compact_probs,
        compact_draft_zeros,
        compact_cands,
        decision_buf,
        uniform_flat,
    ) = _get_dist_verify_scratch(device, tp_size, bs, draft_token_num, k_local)

    # 1) Fast local FlashInfer top-k on [M, local_vocab] BF16 (~14-35 us)
    local_vals, local_idx = flashinfer.top_k(local_logits, k_local)
    pack_bf16_and_id_to_i64_into(local_vals, local_idx, org_vocab_start, packed_local)

    # 2) Single packed int64 AllGather + merge top-k (<= 256 elements/row)
    if tp_size > 1:
        tp_group.all_gather_into_tensor(packed_all.view(-1), packed_local.view(-1))
        merged_packed = packed_all.permute(1, 0, 2).reshape(num_rows, tp_size * k_local)
        topk_packed = torch.topk(
            merged_packed, k=k_local, dim=-1, largest=True, sorted=True
        ).values
    else:
        topk_packed = torch.sort(packed_local, dim=-1, descending=True).values

    # 3) Single fused Triton kernel: unpack + softcap + temp + per-req top_k + softmax
    #    + top_p renorm + compact_probs (with zero sentinel col K) + compact_cands match!
    has_softcap = bool(final_logit_softcapping and final_logit_softcapping > 0.0)
    has_per_req_topk = (
        uniform_top_k_value is None or int(uniform_top_k_value) != k_local
    )
    has_top_p = bool(getattr(sampling_info, "need_top_p_sampling", False))
    temps_1d = sampling_info.temperatures.view(-1)
    if not temps_1d.is_contiguous():
        temps_1d = temps_1d.contiguous()
    top_ks_1d = sampling_info.top_ks.view(-1) if has_per_req_topk else temps_1d
    top_ps_1d = sampling_info.top_ps.view(-1) if has_top_p else temps_1d
    cand_c = candidates if candidates.is_contiguous() else candidates.contiguous()

    block_k = triton.next_power_of_2(k_local)
    _dist_topk_post_merge_compact_kernel[(num_rows,)](
        topk_packed,
        cand_c,
        temps_1d,
        top_ks_1d,
        top_ps_1d,
        float(final_logit_softcapping or 0.0),
        topk_ids,
        compact_probs,
        compact_draft_zeros,
        compact_cands,
        K=k_local,
        L=int(draft_token_num),
        BLOCK_K=block_k,
        HAS_SOFTCAP=has_softcap,
        HAS_PER_REQ_TOPK=has_per_req_topk,
        HAS_TOP_P=has_top_p,
        num_warps=4 if block_k >= 128 else 2,
    )

    # 4) Single RNG draw into contiguous static flat buffer -> 2 contiguous views
    if uniform_samples is None and uniform_samples_for_final_sampling is None:
        uniform_flat.uniform_()
        u_chain = uniform_flat[:num_rows].view(bs, draft_token_num)
        u_final = uniform_flat[num_rows:]
    else:
        u_chain = (
            uniform_samples.to(device=device, dtype=torch.float32)
            if uniform_samples is not None
            else torch.rand((bs, draft_token_num), dtype=torch.float32, device=device)
        )
        u_final = (
            uniform_samples_for_final_sampling.to(device=device, dtype=torch.float32)
            if uniform_samples_for_final_sampling is not None
            else torch.rand((bs,), dtype=torch.float32, device=device)
        )

    (
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        predicts,
        accept_index,
        accept_token_num,
    ) = _get_or_create_chain_verify_buffers(
        bs=bs,
        draft_token_num=draft_token_num,
        device=device,
    )

    tree_speculative_sampling_target_only(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=compact_cands,
        retrive_index=retrieve_index,
        retrive_next_token=retrieve_next_token,
        retrive_next_sibling=retrieve_next_sibling,
        uniform_samples=u_chain,
        uniform_samples_for_final_sampling=u_final,
        target_probs=compact_probs,
        draft_probs=compact_draft_zeros,
        threshold_single=float(threshold_single),
        threshold_acc=max(float(threshold_acc), 1e-9),
        deterministic=True,
    )

    # 5) Single Triton kernel packs (accept_len, bonus_global_id) directly into [2, bs] int64
    block_b = max(32, triton.next_power_of_2(bs))
    _dist_verify_pack_decision_kernel[(1,)](
        accept_token_num,
        accept_index,
        predicts,
        topk_ids,
        decision_buf,
        bs,
        K=k_local,
        L=int(draft_token_num),
        BLOCK_B=block_b,
        num_warps=2,
    )
    return decision_buf


def finalize_dist_verify_outputs(
    *,
    decision_buf: torch.Tensor,
    candidates: torch.Tensor,
    prefix_lens: torch.Tensor,
    accept_lens_out: torch.Tensor,
    commit_lens_out: torch.Tensor,
    bonus_ids_out: torch.Tensor,
    out_tokens_out: torch.Tensor,
    new_seq_lens_out: torch.Tensor,
) -> None:
    """Single-kernel Triton finalization of agreed (accept_len, bonus) into ring buffers."""
    bs, draft_token_num = candidates.shape
    if bs == 0:
        return
    cand_c = candidates if candidates.is_contiguous() else candidates.contiguous()
    block_l = triton.next_power_of_2(int(draft_token_num))
    _dist_verify_finalize_out_kernel[(bs,)](
        decision_buf,
        cand_c,
        prefix_lens,
        accept_lens_out,
        commit_lens_out,
        bonus_ids_out,
        out_tokens_out,
        new_seq_lens_out,
        bs,
        L=int(draft_token_num),
        BLOCK_L=block_l,
        num_warps=1,
    )


def dist_topk_sampling_verify(
    *,
    local_logits: torch.Tensor,
    candidates: torch.Tensor,
    sampling_info: Any,
    org_vocab_start: int,
    tp_group,
    final_logit_softcapping: float = 0.0,
    max_top_k: int,
    uniform_top_k_value: Optional[int] = None,
    threshold_single: Optional[float] = None,
    threshold_acc: Optional[float] = None,
    uniform_samples: Optional[torch.Tensor] = None,
    uniform_samples_for_final_sampling: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convenience wrapper returning (accept_len_i32, bonus_i64)."""
    if threshold_single is None or threshold_acc is None:
        from sglang.srt.runtime_context import get_spec

        spec = get_spec()
        if threshold_single is None:
            threshold_single = spec.speculative_accept_threshold_single
        if threshold_acc is None:
            threshold_acc = spec.speculative_accept_threshold_acc
    decision_buf = dist_topk_sampling_verify_to_decision(
        local_logits=local_logits,
        candidates=candidates,
        sampling_info=sampling_info,
        org_vocab_start=org_vocab_start,
        tp_group=tp_group,
        final_logit_softcapping=final_logit_softcapping,
        max_top_k=max_top_k,
        uniform_top_k_value=uniform_top_k_value,
        threshold_single=float(threshold_single),
        threshold_acc=float(threshold_acc),
        uniform_samples=uniform_samples,
        uniform_samples_for_final_sampling=uniform_samples_for_final_sampling,
    )
    return decision_buf[0].to(torch.int32).clone(), decision_buf[1].clone()

"""Single-load Blackwell (SM100/SM103) CuTe-DSL kernel for Gemma 4 Design C 640-dim Full Attention.

Exploits exact algebraic equivalence between Gemma 4 Design C (k_eq_v, H=512, rotary=128):
  Stored KV [num_pages, page_size=64, 2_kv_heads, 640] = [V_r(128) | NoPE(384) | K_r(128)]
  Q_latent = [0_{128} | Q_nope(384)]  (dim 512)
  Q_rope   = [Q_r(128)]               (dim 128)
  S = Q_latent @ KV[..., 0:512]^T + Q_rope @ KV[..., 512:640]^T  (exact Gemma 4 score)
  O = softmax(S * scale) @ KV[..., 0:512]                        (exact permuted output for o_proj)

Packs (q_len_per_req, gqa_group_size=8) into the 128-row tcgen05 MMA M dimension:
  - Target verify (q_len=16, gqa=8): 16 * 8 = 128 rows (100% tile utilization, exact causal mask)
  - Pure decode  (q_len=1,  gqa=8):  1 * 8 =   8 rows (exact causal mask)
Zero-copy over existing DesignCKV640TokenToKVPool [num_pages, 64, 2, 640] (100% HiCache compatible).
"""


from dataclasses import dataclass
import functools
import math
from types import SimpleNamespace
from typing import Optional, Tuple, Type

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.cute.nvgpu.tcgen05 as tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
import cutlass.pipeline as pipeline
from cutlass.pipeline import (
    PipelineConsumer,
    PipelineProducer,
    pipeline_init_arrive,
    pipeline_init_wait,
)
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Int32, Int64
from cutlass.base_dsl.arch import Arch
from cutlass.cutlass_dsl import BaseDSL
import torch

from flashinfer.cute_dsl.attention.config import AttentionFusion
from flashinfer.cute_dsl.attention.collective_builder import make_paged_tiled_tma_atom
from flashinfer.cute_dsl.attention.compat import (
    get_max_tmem_alloc_cols as _get_max_tmem_alloc_cols,
    setmaxregister_decrease as _setmaxregister_decrease,
    setmaxregister_increase as _setmaxregister_increase,
)
from flashinfer.cute_dsl.attention.mainloop_spec import make_mla_mainloop_spec
from flashinfer.cute_dsl.attention.mla_config import MLAConfig
from flashinfer.cute_dsl.attention.mla_decode import BlackwellMultiLatentAttentionForward
from flashinfer.cute_dsl.attention.mla_warp_schedule import MLA_DECODE_SCHEDULE
from flashinfer.cute_dsl.attention.roles.mla_compute import MLAComputeRole
from flashinfer.cute_dsl.attention.roles.mla_correction import MLACorrectionRole
from flashinfer.cute_dsl.attention.roles.mla_loader import MLALoaderRole, ceil_div
from flashinfer.cute_dsl.attention.roles.mla_mma import MLAMmaRole
from flashinfer.cute_dsl.attention.roles.mla_pt_loader import MLAPageTableLoaderRole
from flashinfer.cute_dsl.attention.scheduler.mla_persistent import (
    LOG2_E,
    MAX_SPLITS,
    MLAStaticTileScheduler,
    MLAStaticTileSchedulerParams,
    create_mla_static_tile_scheduler,
    create_mla_static_tile_scheduler_params,
    mla_get_workspace_size,
)
from flashinfer.cute_dsl.utils import (
    get_max_active_clusters,
    get_num_sm,
    torch_to_cutlass_dtype,
)


@dataclass(frozen=True)
class Gemma4MLAConfig(MLAConfig):
    """MLAConfig specialized for Gemma 4 Design C (latent=512, rope=128, 2 KV heads, causal q_len)."""

    latent_dim: int = 512
    rope_dim: int = 128
    load_kv_stage: int = 14  # -1 stage (-8KB) offsets +8KB for rope_dim=128 vs 64
    q_len_per_req: int = 16
    gqa_group_size: int = 8
    num_kv_heads: int = 2

    @property
    def mma_qk_tiler(self) -> Tuple[int, int, int]:
        return (self.mma_qk_tiler_mn[0], self.mma_qk_tiler_mn[1], 64)

    @property
    def mma_qk_rope_tiler(self) -> Tuple[int, int, int]:
        return (self.mma_qk_tiler_mn[0], self.mma_qk_tiler_mn[1], 64)

    @property
    def iterations_qk_rope(self) -> int:
        return self.rope_dim // self.mma_qk_rope_tiler[2]


def _build_gemma4_mla_launch_params(
    mainloop,
    schedule,
    q_latent: cute.Tensor,
    q_rope: cute.Tensor,
    c_latent_0: cute.Tensor,
    c_rope_0: cute.Tensor,
    c_latent_transpose_0: cute.Tensor,
    c_latent_1: cute.Tensor,
    c_rope_1: cute.Tensor,
    c_latent_transpose_1: cute.Tensor,
    q_dtype,
    k_dtype,
    v_dtype,
) -> SimpleNamespace:
    config = mainloop.config
    cta_group = tcgen05.CtaGroup.TWO
    qk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
        q_dtype,
        OperandMajorMode.K,
        OperandMajorMode.K,
        config.acc_dtype,
        cta_group,
        config.mma_qk_tiler[:2],
    )
    pv_tiled_mma = sm100_utils.make_trivial_tiled_mma(
        v_dtype,
        OperandMajorMode.K,
        OperandMajorMode.MN,
        config.acc_dtype,
        cta_group,
        config.mma_pv_tiler[:2],
    )
    cta_layout_vmnk = cute.tiled_divide(
        cute.make_layout(config.cluster_shape_mnk),
        (qk_tiled_mma.thr_id.shape,),
    )

    q_latent_smem_layout_staged = sm100_utils.make_smem_layout_a(
        qk_tiled_mma,
        config.mma_qk_tiler,
        q_dtype,
        (config.iterations_qk_latent * config.load_q_stage),
    )
    q_latent_smem_layout_staged = cute.logical_divide(
        q_latent_smem_layout_staged,
        (None, None, None, config.iterations_qk_latent),
    )
    q_rope_smem_layout_staged = sm100_utils.make_smem_layout_a(
        qk_tiled_mma,
        config.mma_qk_rope_tiler,
        q_dtype,
        (config.iterations_qk_rope * config.load_q_stage),
    )
    q_rope_smem_layout_staged = cute.logical_divide(
        q_rope_smem_layout_staged,
        (None, None, None, config.iterations_qk_rope),
    )

    kc_smem_layout_staged = sm100_utils.make_smem_layout_b(
        qk_tiled_mma,
        config.mma_qk_tiler,
        k_dtype,
        config.load_kv_stage,
    )
    kc_page_tile_size = min(
        config.page_size,
        qk_tiled_mma.op.shape_mnk[0] // qk_tiled_mma.thr_id.shape,
    )
    kc_smem_layout_for_tma = sm100_utils.make_smem_layout(
        OperandMajorMode.K,
        (config.mma_qk_tiler[0] // qk_tiled_mma.thr_id.shape, config.mma_qk_tiler[2]),
        k_dtype,
        config.load_kv_stage,
    )
    kc_smem_layout_for_tma = cute.tiled_divide(
        kc_smem_layout_for_tma, (kc_page_tile_size, config.mma_qk_tiler[2])
    )

    p_smem_layout_staged = sm100_utils.make_smem_layout_a(
        pv_tiled_mma,
        config.mma_pv_tiler,
        q_dtype,
        (config.iterations_pv_k * config.p_mma_stage),
    )
    p_smem_layout_staged = cute.logical_divide(
        p_smem_layout_staged, (None, None, None, config.iterations_pv_k)
    )

    vc_smem_layout_staged = sm100_utils.make_smem_layout_b(
        pv_tiled_mma,
        config.mma_pv_tiler,
        v_dtype,
        config.load_kv_stage,
    )
    vc_page_tile_size = min(config.page_size, config.mma_pv_tiler[2])
    vc_smem_layout_for_tma = sm100_utils.make_smem_layout(
        OperandMajorMode.MN,
        (config.mma_pv_tiler[1] // pv_tiled_mma.thr_id.shape, config.mma_pv_tiler[2]),
        v_dtype,
        config.load_kv_stage,
    )
    vc_smem_layout_for_tma = cute.tiled_divide(
        vc_smem_layout_for_tma,
        (
            pv_tiled_mma.op.shape_mnk[1] // pv_tiled_mma.thr_id.shape,
            vc_page_tile_size,
        ),
    )

    tma_load_op = cpasync.CopyBulkTensorTileG2SOp(cta_group)

    q_latent_smem_layout = cute.select(q_latent_smem_layout_staged, mode=[0, 1, 2])
    tma_atom_q_latent, tma_tensor_q_latent = cute.nvgpu.make_tiled_tma_atom_A(
        tma_load_op,
        q_latent,
        q_latent_smem_layout,
        config.mma_qk_tiler,
        qk_tiled_mma,
        cta_layout_vmnk.shape,
    )
    q_rope_smem_layout = cute.select(q_rope_smem_layout_staged, mode=[0, 1, 2])
    tma_atom_q_rope, tma_tensor_q_rope = cute.nvgpu.make_tiled_tma_atom_A(
        tma_load_op,
        q_rope,
        q_rope_smem_layout,
        config.mma_qk_rope_tiler,
        qk_tiled_mma,
        cta_layout_vmnk.shape,
    )

    kc_smem_layout = cute.select(kc_smem_layout_for_tma, mode=[0])
    vc_smem_layout = cute.select(vc_smem_layout_for_tma, mode=[0])

    def _make_kv_atoms(cl, cr, clt):
        a_cl, t_cl = make_paged_tiled_tma_atom(
            tma_load_op,
            cl,
            kc_smem_layout,
            (config.mma_qk_tiler[1], config.mma_qk_tiler[2]),
            qk_tiled_mma,
            config.page_size,
            is_k_load=True,
        )
        a_cr, t_cr = make_paged_tiled_tma_atom(
            tma_load_op,
            cr,
            kc_smem_layout,
            (config.mma_qk_tiler[1], config.mma_qk_tiler[2]),
            qk_tiled_mma,
            config.page_size,
            is_k_load=True,
        )
        a_clt, t_clt = make_paged_tiled_tma_atom(
            tma_load_op,
            clt,
            vc_smem_layout,
            (config.mma_pv_tiler[1], config.mma_pv_tiler[2]),
            pv_tiled_mma,
            config.page_size,
            is_k_load=False,
        )
        return a_cl, t_cl, a_cr, t_cr, a_clt, t_clt

    a_cl0, t_cl0, a_cr0, t_cr0, a_clt0, t_clt0 = _make_kv_atoms(
        c_latent_0, c_rope_0, c_latent_transpose_0
    )
    a_cl1, t_cl1, a_cr1, t_cr1, a_clt1, t_clt1 = _make_kv_atoms(
        c_latent_1, c_rope_1, c_latent_transpose_1
    )

    q_latent_copy_size = (
        cute.size_in_bytes(q_dtype, q_latent_smem_layout)
        * cute.size(qk_tiled_mma.thr_id.shape)
        * config.iterations_qk_latent
    )
    q_rope_copy_size = (
        cute.size_in_bytes(q_dtype, q_rope_smem_layout)
        * cute.size(qk_tiled_mma.thr_id.shape)
        * config.iterations_qk_rope
    )
    tma_copy_q_bytes = q_latent_copy_size + q_rope_copy_size
    tma_copy_kc_bytes = cute.size_in_bytes(
        k_dtype, cute.select(kc_smem_layout_staged, mode=[0, 1, 2])
    ) * cute.size(qk_tiled_mma.thr_id.shape)

    align = mainloop.buffer_align_bytes
    threads_per_warp = schedule.threads_per_warp
    num_compute_warps = config.num_compute_warps

    @cute.struct
    class SplitKVKernelSharedStorage:
        load_q_mbar_ptr: cute.struct.MemRange[Int64, config.load_q_stage * 2]
        load_kv_mbar_ptr: cute.struct.MemRange[Int64, config.load_kv_stage * 2]
        mma_s_mbar_ptr: cute.struct.MemRange[Int64, config.mma_s_stage * 2]
        p_mma_mbar_ptr: cute.struct.MemRange[Int64, config.p_mma_stage * 2]
        p_cor_mbar_ptr: cute.struct.MemRange[Int64, config.p_cor_stage * 2]
        mma_o_mbar_ptr: cute.struct.MemRange[Int64, config.mma_o_stage * 2]
        load_pt_mbar_ptr: cute.struct.MemRange[Int64, config.load_pt_stage * 2]
        tmem_dealloc_mbar_ptr: Int64
        tmem_holding_buf: cutlass.Int32
        softmax_smem_exchange: cute.struct.MemRange[
            config.acc_dtype, num_compute_warps * threads_per_warp
        ]
        epilogue_smem_exchange: cute.struct.MemRange[
            config.acc_dtype, num_compute_warps * threads_per_warp
        ]
        smem_q_latent: cute.struct.Align[
            cute.struct.MemRange[q_dtype, cute.cosize(q_latent_smem_layout_staged)],
            align,
        ]
        smem_q_rope: cute.struct.Align[
            cute.struct.MemRange[q_dtype, cute.cosize(q_rope_smem_layout_staged)],
            align,
        ]
        smem_kc: cute.struct.Align[
            cute.struct.MemRange[k_dtype, cute.cosize(kc_smem_layout_staged)],
            align,
        ]
        smem_p: cute.struct.Align[
            cute.struct.MemRange[q_dtype, cute.cosize(p_smem_layout_staged)],
            align,
        ]
        smem_page_table: cute.struct.MemRange[
            cutlass.Int32, config.load_pt_stage * config.mma_qk_tiler[1] // 2
        ]

        @classmethod
        def size_in_bytes(cls) -> int: ...

    return SimpleNamespace(
        qk_tiled_mma=qk_tiled_mma,
        pv_tiled_mma=pv_tiled_mma,
        q_latent_smem_layout_staged=q_latent_smem_layout_staged,
        q_rope_smem_layout_staged=q_rope_smem_layout_staged,
        kc_smem_layout_staged=kc_smem_layout_staged,
        p_smem_layout_staged=p_smem_layout_staged,
        vc_smem_layout_staged=vc_smem_layout_staged,
        kc_smem_layout_for_tma=kc_smem_layout_for_tma,
        vc_smem_layout_for_tma=vc_smem_layout_for_tma,
        tma_atom_q_latent=tma_atom_q_latent,
        tma_tensor_q_latent=tma_tensor_q_latent,
        tma_atom_q_rope=tma_atom_q_rope,
        tma_tensor_q_rope=tma_tensor_q_rope,
        tma_atom_c_latent_0=a_cl0,
        tma_tensor_c_latent_0=t_cl0,
        tma_atom_c_rope_0=a_cr0,
        tma_tensor_c_rope_0=t_cr0,
        tma_atom_c_latent_transpose_0=a_clt0,
        tma_tensor_c_latent_transpose_0=t_clt0,
        tma_atom_c_latent_1=a_cl1,
        tma_tensor_c_latent_1=t_cl1,
        tma_atom_c_rope_1=a_cr1,
        tma_tensor_c_rope_1=t_cr1,
        tma_atom_c_latent_transpose_1=a_clt1,
        tma_tensor_c_latent_transpose_1=t_clt1,
        tma_copy_q_bytes=tma_copy_q_bytes,
        tma_copy_kc_bytes=tma_copy_kc_bytes,
        SharedStorage=SplitKVKernelSharedStorage,
        cta_layout_vmnk=cta_layout_vmnk,
    )


class Gemma4MLAPageTableLoaderRole(MLAPageTableLoaderRole):
    @cute.jit
    def _get_k_tile_count(self, split_kv, cache_seqs, block_split_kvs, blk_coord):
        req_idx = blk_coord[2] >> 1
        K = cache_seqs[req_idx]
        if cutlass.const_expr(self.is_var_split_kv):
            split_kv = block_split_kvs[req_idx]
        k_tile_total = cute.ceil_div(K, self.mma_qk_tiler[1])
        k_tile_per_cta = cute.ceil_div(k_tile_total, split_kv)
        k_index = blk_coord[3] * k_tile_per_cta
        k_tile_count = max(0, min(k_tile_total, k_index + k_tile_per_cta) - k_index)
        return k_index, k_tile_count, split_kv

    @cute.jit
    def run(
        self,
        page_table: cute.Tensor,
        sPT: cute.Tensor,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        block_split_kvs: cute.Tensor,
        load_pt_producer: PipelineProducer,
        tile_sched_params: MLAStaticTileSchedulerParams,
    ):
        tile_sched = create_mla_static_tile_scheduler(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()
        tidx, _, _ = cute.arch.thread_idx()
        tidx = tidx % self.threads_per_warp
        page_per_tile = self.mma_qk_tiler[1] // self.page_size
        elem_per_thread = ceil_div(page_per_tile, self.threads_per_warp)
        atom_async_copy = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS),
            cutlass.Int32,
            num_bits_per_copy=cutlass.Int32.width,
        )
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            k_index, k_tile_count, _ = self._get_k_tile_count(
                split_kv, cache_seqs, block_split_kvs, blk_coord
            )
            req_idx = blk_coord[2] >> 1
            mPT_seq = page_table[None, req_idx]
            mPT_for_copy = cute.flat_divide(mPT_seq, (1,))
            sPT_for_copy = cute.flat_divide(sPT, (1,))
            while k_tile_count > 0:
                handle = load_pt_producer.acquire_and_advance()
                for i in range(elem_per_thread):
                    idx = i * self.threads_per_warp + tidx
                    if cute.elem_less(
                        k_index * page_per_tile + idx, mPT_seq.shape[0]
                    ) and cute.elem_less(idx, page_per_tile):
                        cute.copy(
                            atom_async_copy,
                            mPT_for_copy[None, k_index * page_per_tile + idx],
                            sPT_for_copy[None, idx, handle.index],
                        )
                    else:
                        sPT_for_copy[None, idx, handle.index].fill(0)
                handle.commit()
                k_index += 1
                k_tile_count -= 1
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        load_pt_producer.tail()


class Gemma4MLALoaderRole(MLALoaderRole):
    @cute.jit
    def _get_k_tile_count(self, split_kv, cache_seqs, block_split_kvs, blk_coord):
        req_idx = blk_coord[2] >> 1
        K = cache_seqs[req_idx]
        if cutlass.const_expr(self.is_var_split_kv):
            split_kv = block_split_kvs[req_idx]
        k_tile_total = cute.ceil_div(K, self.mma_qk_tiler[1])
        k_tile_per_cta = cute.ceil_div(k_tile_total, split_kv)
        k_index = blk_coord[3] * k_tile_per_cta
        k_tile_count = max(0, min(k_tile_total, k_index + k_tile_per_cta) - k_index)
        return k_index, k_tile_count, split_kv

    @cute.jit
    def _load_q_tma(self, qk_params: SimpleNamespace, q_barrier):
        for i in cutlass.range(self.iterations_qk_latent):
            cute.copy(
                qk_params.tma_atom_q_latent,
                qk_params.tQLgQL[None, 0, i],
                qk_params.tQsQ[None, (i, 0)],
                tma_bar_ptr=q_barrier,
            )
        for i in cutlass.range(self.iterations_qk_rope):
            cute.copy(
                qk_params.tma_atom_q_rope,
                qk_params.tQRgQR[None, 0, i],
                qk_params.tQsQ_rope[None, (i, 0)],
                tma_bar_ptr=q_barrier,
            )

    @cute.jit
    def _load_kv_latent_one_iter(self, qk_params, k_idx, kv_barrier, kv_stage_index, iteration):
        page_per_tile = ceil_div(
            self.mma_qk_tiler[1] // self.page_size,
            qk_params.tiled_mma_qk.thr_id.shape,
        )
        if qk_params.kv_h == 0:
            for k in cutlass.range(page_per_tile):
                cute.copy(
                    qk_params.tma_atom_c_latent_0,
                    qk_params.tCLgCL_0[None, iteration, k_idx[k]],
                    qk_params.tKCsKC[None, k, 0, kv_stage_index],
                    tma_bar_ptr=kv_barrier,
                )
        else:
            for k in cutlass.range(page_per_tile):
                cute.copy(
                    qk_params.tma_atom_c_latent_1,
                    qk_params.tCLgCL_1[None, iteration, k_idx[k]],
                    qk_params.tKCsKC[None, k, 0, kv_stage_index],
                    tma_bar_ptr=kv_barrier,
                )

    @cute.jit
    def _load_kv_rope_one_iter(self, qk_params, k_idx, kv_barrier, kv_stage_index, iteration):
        page_per_tile = ceil_div(
            self.mma_qk_tiler[1] // self.page_size,
            qk_params.tiled_mma_qk.thr_id.shape,
        )
        if qk_params.kv_h == 0:
            for k in cutlass.range(page_per_tile):
                cute.copy(
                    qk_params.tma_atom_c_rope_0,
                    qk_params.tKRgKR_0[None, iteration, k_idx[k]],
                    qk_params.tKCsKC[None, k, 0, kv_stage_index],
                    tma_bar_ptr=kv_barrier,
                )
        else:
            for k in cutlass.range(page_per_tile):
                cute.copy(
                    qk_params.tma_atom_c_rope_1,
                    qk_params.tKRgKR_1[None, iteration, k_idx[k]],
                    qk_params.tKCsKC[None, k, 0, kv_stage_index],
                    tma_bar_ptr=kv_barrier,
                )

    @cute.jit
    def _load_v_one_iter(self, v_params, k_idx, kv_barrier, kv_stage_index, i, j):
        page_per_tile = self.mma_pv_tiler[2] * self.iterations_pv_k // self.page_size
        page_per_subtile = ceil_div(page_per_tile, self.iterations_pv_k)
        if v_params.kv_h == 0:
            for k in cutlass.range(page_per_subtile):
                k_idx_i = k_idx[
                    k + i // ceil_div(self.iterations_pv_k, page_per_tile) * page_per_subtile
                ]
                cute.copy(
                    v_params.tma_atom_c_latent_transpose_0,
                    v_params.tCLTgCLT_0[
                        None, j, i % ceil_div(self.iterations_pv_k, page_per_tile), k_idx_i
                    ],
                    v_params.tVCsVC[None, 0, k, kv_stage_index],
                    tma_bar_ptr=kv_barrier,
                )
        else:
            for k in cutlass.range(page_per_subtile):
                k_idx_i = k_idx[
                    k + i // ceil_div(self.iterations_pv_k, page_per_tile) * page_per_subtile
                ]
                cute.copy(
                    v_params.tma_atom_c_latent_transpose_1,
                    v_params.tCLTgCLT_1[
                        None, j, i % ceil_div(self.iterations_pv_k, page_per_tile), k_idx_i
                    ],
                    v_params.tVCsVC[None, 0, k, kv_stage_index],
                    tma_bar_ptr=kv_barrier,
                )

    @cute.jit
    def _setup_tma_partitions(self, common_params, qk_params, v_params):
        req_idx = common_params.blk_coord[2] >> 1
        kv_h = common_params.blk_coord[2] & 1
        mPT = common_params.mPT[None, req_idx]

        mma_qk_tiler_mk = cute.select(self.mma_qk_tiler, mode=[0, 2])
        gQL = cute.flat_divide(qk_params.mQL, mma_qk_tiler_mk)
        mma_qk_tiler_mk_rope = cute.select(self.mma_qk_rope_tiler, mode=[0, 2])
        gQR = cute.flat_divide(qk_params.mQR, mma_qk_tiler_mk_rope)

        thr_mma_qk = qk_params.tiled_mma_qk.get_slice(
            common_params.blk_coord[0] % cute.size(qk_params.tiled_mma_qk.thr_id)
        )
        tSgQL = thr_mma_qk.partition_A(gQL)
        tSgQR = thr_mma_qk.partition_A(gQR)

        cta_m = min(
            qk_params.tiled_mma_qk.op.shape_mnk[0] // qk_params.tiled_mma_qk.thr_id.shape,
            self.page_size,
        )
        page_tile_size = min(self.page_size, cta_m)
        cta_lane = common_params.blk_coord[0] % qk_params.tiled_mma_qk.thr_id.shape

        def _part_kv(mCL, mKR, a_cl, a_cr):
            gCL = cute.tiled_divide(mCL, (page_tile_size, self.mma_qk_tiler[2]))
            tSgCL = gCL[None, cta_lane, None, None] if cta_m < self.page_size else gCL[None, 0, None, None]
            gKR = cute.tiled_divide(mKR, (page_tile_size, self.mma_qk_tiler[2]))
            tSgKR = gKR[None, cta_lane, None, None] if cta_m < self.page_size else gKR[None, 0, None, None]
            tKCsKC, tCLgCL = cpasync.tma_partition(a_cl, 0, cute.make_layout(1), qk_params.sKC, tSgCL)
            _, tKRgKR = cpasync.tma_partition(a_cr, 0, cute.make_layout(1), qk_params.sKC, tSgKR)
            return tKCsKC, tCLgCL, tKRgKR

        tQsQ, tQLgQL_mkl = cpasync.tma_partition(
            qk_params.tma_atom_q_latent, 0, cute.make_layout(1),
            cute.group_modes(qk_params.sQ, 0, 3),
            cute.group_modes(tSgQL, 0, 3),
        )
        tQsQ_rope, tQRgQR_mkl = cpasync.tma_partition(
            qk_params.tma_atom_q_rope, 0, cute.make_layout(1),
            cute.group_modes(qk_params.sQ_rope, 0, 3),
            cute.group_modes(tSgQR, 0, 3),
        )
        tKCsKC, tCLgCL_0, tKRgKR_0 = _part_kv(
            qk_params.mCL_0, qk_params.mKR_0, qk_params.tma_atom_c_latent_0, qk_params.tma_atom_c_rope_0
        )
        _, tCLgCL_1, tKRgKR_1 = _part_kv(
            qk_params.mCL_1, qk_params.mKR_1, qk_params.tma_atom_c_latent_1, qk_params.tma_atom_c_rope_1
        )

        tQLgQL = tQLgQL_mkl[None, None, None, common_params.blk_coord[1], common_params.blk_coord[2]]
        tQRgQR = tQRgQR_mkl[None, None, None, common_params.blk_coord[1], common_params.blk_coord[2]]

        v_page_tile = min(self.page_size, self.mma_pv_tiler[2])
        cta_n = self.mma_pv_tiler[1] // v_params.tiled_mma_pv.thr_id.shape

        def _part_v(mCLT, a_clt):
            gCLT = cute.flat_divide(mCLT, (self.mma_pv_tiler[1], v_page_tile))
            gCLT = cute.logical_divide(gCLT, (cta_n,))[(None, common_params.blk_coord[0]), None, None, None, None]
            tOgCLT = cute.tiled_divide(gCLT, (cta_n, v_page_tile))[None, 0, 0, None, None, None]
            return cpasync.tma_partition(a_clt, 0, cute.make_layout(1), v_params.sVC, tOgCLT)

        tVCsVC, tCLTgCLT_0 = _part_v(v_params.mCLT_0, v_params.tma_atom_c_latent_transpose_0)
        _, tCLTgCLT_1 = _part_v(v_params.mCLT_1, v_params.tma_atom_c_latent_transpose_1)

        common_params.mPT = mPT
        qk_params.kv_h = kv_h
        qk_params.tQLgQL = tQLgQL
        qk_params.tQRgQR = tQRgQR
        qk_params.tCLgCL_0 = tCLgCL_0
        qk_params.tKRgKR_0 = tKRgKR_0
        qk_params.tCLgCL_1 = tCLgCL_1
        qk_params.tKRgKR_1 = tKRgKR_1
        qk_params.tQsQ = tQsQ
        qk_params.tQsQ_rope = tQsQ_rope
        qk_params.tKCsKC = tKCsKC
        v_params.kv_h = kv_h
        v_params.tCLTgCLT_0 = tCLTgCLT_0
        v_params.tCLTgCLT_1 = tCLTgCLT_1
        v_params.tVCsVC = tVCsVC


class Gemma4MLAMmaRole(MLAMmaRole):
    @cute.jit
    def _get_k_tile_count(self, split_kv, cache_seqs, block_split_kvs, blk_coord):
        req_idx = blk_coord[2] >> 1
        K = cache_seqs[req_idx]
        if cutlass.const_expr(self.is_var_split_kv):
            split_kv = block_split_kvs[req_idx]
        k_tile_total = cute.ceil_div(K, self.mma_qk_tiler[1])
        k_tile_per_cta = cute.ceil_div(k_tile_total, split_kv)
        k_index = blk_coord[3] * k_tile_per_cta
        k_tile_count = max(0, min(k_tile_total, k_index + k_tile_per_cta) - k_index)
        return k_index, k_tile_count, split_kv

    @cute.jit
    def _gemm_qk_rope_one_stage(
        self,
        qk_params: SimpleNamespace,
        s_stage_index: cutlass.Int32,
        kv_stage_index: cutlass.Int32,
        q_stage: int,
        accumulate: bool,
    ):
        local_mma = self._make_local_qk_mma()
        tStS = qk_params.tStS_staged[None, None, None, s_stage_index]
        for k_block in cutlass.range_constexpr(cute.size(qk_params.tSrQ_rope.shape[2])):
            local_mma.set(tcgen05.Field.ACCUMULATE, k_block != 0 or accumulate)
            cute.gemm(
                local_mma,
                tStS,
                qk_params.tSrQ_rope[None, None, k_block, (q_stage, 0)],
                qk_params.tSrKC[None, None, k_block, kv_stage_index],
                tStS,
            )


class Gemma4MLAComputeRole(MLAComputeRole):
    def __init__(self, config: Gemma4MLAConfig, fusion: AttentionFusion):
        super().__init__(config, fusion)
        self.q_len_per_req = config.q_len_per_req
        self.gqa_group_size = config.gqa_group_size

    @cute.jit
    def _get_k_tile_count(self, split_kv, cache_seqs, block_split_kvs, blk_coord):
        req_idx = blk_coord[2] >> 1
        K = cache_seqs[req_idx]
        if cutlass.const_expr(self.is_var_split_kv):
            split_kv = block_split_kvs[req_idx]
        k_tile_total = cute.ceil_div(K, self.mma_qk_tiler[1])
        k_tile_per_cta = cute.ceil_div(k_tile_total, split_kv)
        k_index = blk_coord[3] * k_tile_per_cta
        k_tile_count = max(0, min(k_tile_total, k_index + k_tile_per_cta) - k_index)
        return k_index, k_tile_count, split_kv

    @cute.jit
    def _apply_causal_mask(self, tTR_rAcc, tTR_tS, common_params, k_index):
        for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
            kv_idx = tTR_tS[i][1] + self.mma_qk_tiler[1] * k_index
            if cutlass.const_expr(self.q_len_per_req > 1):
                h_row = tTR_tS[i][0] + common_params.cta_m_offset
                q_tok = h_row // self.gqa_group_size
                limit = common_params.K - self.q_len_per_req + 1 + q_tok
            else:
                limit = common_params.K
            tTR_rAcc[i] = (
                tTR_rAcc[i] if cute.elem_less(kv_idx, limit) else -self.acc_dtype.inf
            )

    @cute.jit
    def softmax(
        self,
        common_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        k_index: cutlass.Int32,
        mma_s_handle,
        p_mma_handle,
        p_cor_handle,
        row_max: cutlass.Float32,
        row_sum: cutlass.Float32,
        correction_factor: cutlass.Float32,
        is_last_tile: cutlass.Boolean,
        is_local_last_tile: cutlass.Constexpr,
        params: cute.Tensor = None,
    ) -> tuple[cutlass.Float32, cutlass.Float32, cutlass.Float32]:
        tStS_shape = softmax_params.tiled_mma_qk.partition_shape_C(
            cute.select(self.mma_qk_tiler, mode=[0, 1])
        )
        tStS_staged_fake = softmax_params.tiled_mma_qk.make_fragment_C(
            cute.append(tStS_shape, self.mma_s_stage)
        )
        tStS_staged = cute.make_tensor(common_params.tmem_ptr, tStS_staged_fake.layout)
        tStS = tStS_staged[None, None, None, mma_s_handle.index]
        tAcc = tStS[(None, None), 0, 0]
        cS = cute.make_identity_tensor(
            (
                self.mma_qk_tiler[0] // self.cluster_shape_mnk[0],
                self.mma_qk_tiler[1],
            )
        )
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)),
            self.acc_dtype,
        )
        tmem_tiled_copy = tcgen05.make_tmem_copy(tmem_load_atom, tAcc)
        tidx = common_params.tidx % (self.num_compute_warps * self.threads_per_warp)
        tmem_thr_copy = tmem_tiled_copy.get_slice(tidx)
        tTR_tAcc = tmem_thr_copy.partition_S(tAcc)
        tTR_tS = tmem_thr_copy.partition_D(cS)
        tTR_rAcc = cute.make_fragment_like(tTR_tS, self.acc_dtype)

        # True only on the last 1-2 K-tiles where causal mask can clip any query token
        tile_end = (k_index + 1) * self.mma_qk_tiler[1]
        needs_mask = is_last_tile or (tile_end > common_params.K - self.q_len_per_req)

        row_max_new = row_max
        arch = BaseDSL._get_dsl().get_arch_enum()
        if cutlass.const_expr(arch >= Arch.sm_103 and arch <= Arch.sm_103f):
            tmem_load_red_atom = cute.make_copy_atom(
                tcgen05.copy.LdRed32x32bOp(
                    tcgen05.copy.Repetition(64), redOp=tcgen05.TmemLoadRedOp.MAX
                ),
                self.acc_dtype,
            )
            tmem_red_tiled_copy = tcgen05.make_tmem_copy(tmem_load_red_atom, tAcc)
            tmem_red_thr_copy = tmem_red_tiled_copy.get_slice(tidx)
            tTR_tAcc_red = tmem_red_thr_copy.partition_S(tAcc)
            tTR_tS_red = tmem_red_thr_copy.partition_D(cS)
            tTR_rAcc_red = cute.make_fragment_like(tTR_tS_red, self.acc_dtype)
            tTR_rMax = cute.make_rmem_tensor(
                cute.make_layout((1, tTR_tS_red.shape[1], tTR_tS_red.shape[2])),
                self.acc_dtype,
            )
            cute.copy(tmem_red_tiled_copy, tTR_tAcc_red, (tTR_rAcc_red, tTR_rMax))
            tTR_rAcc = cute.make_tensor(tTR_rAcc_red.iterator, tTR_rAcc.layout)
            if needs_mask:
                self._apply_causal_mask(tTR_rAcc, tTR_tS, common_params, k_index)
                row_max_new = tTR_rAcc.load().reduce(cute.ReductionOp.MAX, row_max_new, 0)
            else:
                row_max_new = cute.arch.fmax(row_max_new, tTR_rMax[0])
        else:
            cute.copy(tmem_tiled_copy, tTR_tAcc, tTR_rAcc)
            if needs_mask:
                self._apply_causal_mask(tTR_rAcc, tTR_tS, common_params, k_index)
            row_max_new = tTR_rAcc.load().reduce(cute.ReductionOp.MAX, row_max_new, 0)

        if cutlass.const_expr(self.warps_in_n == 2):
            common_params.smem_exchange[tidx] = row_max_new
            self.softmax_exchange_sync_bar.arrive_and_wait()
            row_max_new = cute.arch.fmax(
                row_max_new,
                common_params.smem_exchange[
                    (tidx + 64) % (self.num_compute_warps * self.threads_per_warp)
                ],
            )

        # Safe guards for all-masked splits (e.g. ctx % 128 in [1..15] for q_tok=0)
        row_max_safe = row_max_new if row_max_new != -self.acc_dtype.inf else self.acc_dtype(0.0)
        correction_factor = (
            cute.math.exp2(
                (row_max - row_max_safe) * softmax_params.softmax_scale_log2,
                fastmath=True,
            )
            if row_max != -self.acc_dtype.inf
            else self.acc_dtype(1.0)
        )

        if cutlass.const_expr(not is_local_last_tile):
            row_max_new = self.exchange_p_cor_metadata(
                common_params,
                softmax_params,
                correction_factor,
                row_sum,
                row_max,
                row_max_new,
                tAcc,
                tidx,
                p_cor_handle,
            )

        fma_b = softmax_params.softmax_scale_log2
        fma_c = (self.acc_dtype(0.0) - row_max_safe) * softmax_params.softmax_scale_log2

        for i in cutlass.range(cute.size(tTR_rAcc), vectorize=True, unroll_full=True):
            tTR_rAcc[i] = tTR_rAcc[i] * fma_b + fma_c
            tTR_rAcc[i] = cute.math.exp2(tTR_rAcc[i], fastmath=True)

        tTR_rS = cute.make_fragment_like(tTR_tS, self.q_dtype)
        tTR_rS.store(tTR_rAcc.load().to(self.q_dtype))

        sP = softmax_params.sP[None, None, None, (None, p_mma_handle.index)]
        sP_mk_view = cute.make_tensor(
            sP.iterator,
            cute.make_layout(
                (
                    (sP.shape[0][0], sP.shape[1]),
                    (sP.shape[0][1], sP.shape[2], sP.shape[3]),
                ),
                stride=(
                    (sP.stride[0][0], sP.stride[1]),
                    (sP.stride[0][1], sP.stride[2], sP.stride[3]),
                ),
            ),
        )
        sP_wo_swizzle_iter = cute.recast_ptr(sP.iterator, swizzle_=None)
        swizzle_bits = (
            int(math.log2(self.mma_pv_tiler[2] * self.q_dtype.width // 8 // 32)) + 1
        )
        swizzle_base = 3 if self.q_dtype.width == 16 else 4
        sP_swizzle = cute.make_swizzle(swizzle_bits, swizzle_base, 3)
        sP_mk_view = cute.make_tensor(
            sP_wo_swizzle_iter,
            cute.make_composed_layout(sP_swizzle, 0, sP_mk_view.layout),
        )
        smem_copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.q_dtype,
            num_bits_per_copy=128,
        )
        smem_tiled_copy = cute.make_tiled_copy_D(smem_copy_atom, tmem_tiled_copy)
        smem_thr_copy = smem_tiled_copy.get_slice(tidx)
        rP_copy_view = smem_thr_copy.retile(tTR_rS)
        sP_copy_view = smem_thr_copy.partition_D(sP_mk_view)
        cute.copy(smem_tiled_copy, rP_copy_view, sP_copy_view)

        cute.arch.fence_view_async_shared()
        p_mma_handle.commit()

        row_sum = row_sum * correction_factor
        row_sum_vec = (0.0, 0.0)
        for i in cutlass.range_constexpr(0, cute.size(tTR_rAcc), 2):
            row_sum_vec = cute.arch.add_packed_f32x2(
                row_sum_vec, (tTR_rAcc[i], tTR_rAcc[i + 1])
            )
        row_sum = row_sum_vec[0] + row_sum_vec[1] + row_sum

        if cutlass.const_expr(is_local_last_tile):
            row_max_new = self.exchange_p_cor_metadata(
                common_params,
                softmax_params,
                correction_factor,
                row_sum,
                row_max,
                row_max_new,
                tAcc,
                tidx,
                p_cor_handle,
            )

        cute.arch.fence_view_async_tmem_load()
        mma_s_handle.release()
        return (row_max_new, row_sum, correction_factor)

    @cute.jit
    def run(
        self,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        block_split_kvs: cute.Tensor,
        tile_sched_params: MLAStaticTileSchedulerParams,
        tmem_ptr: cute.Pointer,
        mma_s_consumer: PipelineConsumer,
        p_mma_producer: PipelineProducer,
        p_cor_producer: PipelineProducer,
        softmax_smem_exchange: cute.Tensor,
        mAccO: cute.Tensor,
        mO: cute.Tensor,
        mCL: cute.Tensor,
        K: cutlass.Int32,
        L: cutlass.Int32,
        tiled_mma_qk: cute.TiledMma,
        sP: cute.Tensor,
        softmax_scale_log2: cutlass.Float32,
        tmem,
        params: cute.Tensor = None,
    ):
        _setmaxregister_increase(self.softmax_reg_num)
        tmem.wait_for_alloc()
        tmem_ptr_resolved = tmem.retrieve_ptr(self.acc_dtype)
        tidx, _, _ = cute.arch.thread_idx()

        tile_sched = create_mla_static_tile_scheduler(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            k_index, k_tile_count, local_split_kv = self._get_k_tile_count(
                split_kv, cache_seqs, block_split_kvs, blk_coord
            )
            if k_tile_count > 0:
                bidx, _, _ = cute.arch.block_idx()
                cta_m_offset = (bidx % self.cluster_shape_mnk[0]) * (
                    self.mma_qk_tiler[0] // self.cluster_shape_mnk[0]
                )
                req_idx = blk_coord[2] >> 1
                compute_common_params = SimpleNamespace(
                    blk_coord=blk_coord,
                    split_kv=split_kv,
                    local_split_kv=local_split_kv,
                    smem_exchange=softmax_smem_exchange,
                    mAccO=mAccO,
                    mO=mO,
                    K=cache_seqs[req_idx],
                    L=L,
                    tmem_ptr=tmem_ptr_resolved,
                    tidx=tidx,
                    batch_idx=blk_coord[2],
                    qo_idx=blk_coord[1],
                    cta_m_offset=cta_m_offset,
                )
                compute_softmax_params = SimpleNamespace(
                    tiled_mma_qk=tiled_mma_qk,
                    sP=sP,
                    softmax_scale_log2=softmax_scale_log2,
                )
                k_tile_total = cute.ceil_div(
                    compute_common_params.K, self.mma_qk_tiler[1]
                )
                row_max = -self.acc_dtype.inf
                row_sum = self.acc_dtype(0)
                correction_factor = self.acc_dtype(1)
                p_cor_handle = p_cor_producer.acquire_and_advance()

                while k_tile_count > 1:
                    p_mma_handle = p_mma_producer.acquire_and_advance()
                    mma_s_handle = mma_s_consumer.wait_and_advance()
                    row_max, row_sum, correction_factor = self.softmax(
                        compute_common_params,
                        compute_softmax_params,
                        k_index,
                        mma_s_handle,
                        p_mma_handle,
                        p_cor_handle,
                        row_max,
                        row_sum,
                        correction_factor,
                        False,
                        False,
                        params,
                    )
                    p_cor_handle = p_cor_producer.acquire_and_advance()
                    k_index = k_index + 1
                    k_tile_count = k_tile_count - 1

                p_mma_handle = p_mma_producer.acquire_and_advance()
                mma_s_handle = mma_s_consumer.wait_and_advance()
                is_global_last = (k_index == k_tile_total - 1) if cutlass.const_expr(mAccO is not None) else True
                row_max, row_sum, correction_factor = self.softmax(
                    compute_common_params,
                    compute_softmax_params,
                    k_index,
                    mma_s_handle,
                    p_mma_handle,
                    p_cor_handle,
                    row_max,
                    row_sum,
                    correction_factor,
                    is_global_last,
                    True,
                    params,
                )
                p_cor_producer.acquire()

            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        p_cor_producer.tail()


class Gemma4MLACorrectionRole(MLACorrectionRole):
    """Handles req_idx = blk_coord[2] // 2 and guards row_sum == 0 (all-masked causal split)."""

    @cute.jit
    def _get_k_tile_count(self, split_kv, cache_seqs, block_split_kvs, blk_coord):
        req_idx = blk_coord[2] >> 1
        K = cache_seqs[req_idx]
        if cutlass.const_expr(self.is_var_split_kv):
            split_kv = block_split_kvs[req_idx]
        k_tile_total = cute.ceil_div(K, self.mma_qk_tiler[1])
        k_tile_per_cta = cute.ceil_div(k_tile_total, split_kv)
        k_index = blk_coord[3] * k_tile_per_cta
        k_tile_count = max(0, min(k_tile_total, k_index + k_tile_per_cta) - k_index)
        return k_index, k_tile_count, split_kv

    @cute.jit
    def _epilogue_one_iter(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        row_sum: cutlass.Float32,
        row_max: cutlass.Float32,
        tidx: cutlass.Int32,
        iter_n: int,
        params: cute.Tensor = None,
    ):
        tmem_load_tiled_copy, tAcc, tTR_tAcc, tTR_gO, tTR_cO, tTR_rAcc = (
            self._tmem_load_partition(
                common_params, common_params.tiled_mma_pv, iter_n
            )
        )
        cute.copy(tmem_load_tiled_copy, tTR_tAcc, tTR_rAcc)

        rcp_d = (
            cute.arch.rcp_approx(row_sum)
            if row_max != -self.acc_dtype.inf
            else self.acc_dtype(0.0)
        )
        for i in cutlass.range(cute.size(tTR_rAcc), vectorize=True, unroll_full=True):
            tTR_rAcc[i] = tTR_rAcc[i] * epilogue_params.output_scale * rcp_d

        if cutlass.const_expr(common_params.mAccO is None):
            tR2G_rO_src = cute.make_fragment_like(tTR_gO, self.o_dtype)
            tR2G_rO_src.store(tTR_rAcc.load().to(self.o_dtype))
        else:
            tR2G_rO_src = tTR_rAcc

        if cute.elem_less(tTR_cO[0][0], common_params.H):
            cute.autovec_copy(
                tR2G_rO_src,
                tTR_gO,
                l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
            )

        cta_pv_tiler = (
            self.mma_pv_tiler[0] // self.cluster_shape_mnk[0],
            self.mma_pv_tiler[1],
            self.mma_pv_tiler[2],
        )
        if cutlass.const_expr(epilogue_params.mAccLSE is None):
            gLSE = cute.local_tile(
                epilogue_params.mLSE,
                (cta_pv_tiler[0], 1, 1),
                (common_params.blk_coord[0], common_params.blk_coord[1], common_params.blk_coord[2]),
                (1, 1, 1),
            )
            cLSE = cute.local_tile(
                cute.make_identity_tensor(epilogue_params.mLSE.shape),
                (cta_pv_tiler[0], 1, 1),
                (common_params.blk_coord[0], common_params.blk_coord[1], common_params.blk_coord[2]),
                (1, 1, 1),
            )
        else:
            gLSE = cute.local_tile(
                epilogue_params.mAccLSE[None, common_params.blk_coord[3], None, None],
                (cta_pv_tiler[0], 1, 1),
                (common_params.blk_coord[0], common_params.blk_coord[1], common_params.blk_coord[2]),
                (1, 1, 1),
            )
            cLSE = cute.local_tile(
                cute.make_identity_tensor(
                    epilogue_params.mAccLSE[None, common_params.blk_coord[3], None, None].shape
                ),
                (cta_pv_tiler[0], 1, 1),
                (common_params.blk_coord[0], common_params.blk_coord[1], common_params.blk_coord[2]),
                (1, 1, 1),
            )

        if cutlass.const_expr(iter_n == 0):
            if tidx < cta_pv_tiler[0] and cute.elem_less(cLSE[tidx][0], common_params.H):
                lse = (
                    row_max * epilogue_params.softmax_scale_log2
                    + cute.math.log2(row_sum, fastmath=True)
                    if row_max != -self.acc_dtype.inf
                    else -self.lse_dtype.inf
                )
                gLSE[tidx] = lse

        cute.arch.fence_view_async_tmem_load()

    @cute.jit
    def run(
        self,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        block_split_kvs: cute.Tensor,
        tile_sched_params: MLAStaticTileSchedulerParams,
        tmem_ptr,
        p_cor_consumer: PipelineConsumer,
        mma_o_consumer: PipelineConsumer,
        compute_common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        params: cute.Tensor = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tile_sched = create_mla_static_tile_scheduler(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            k_index, k_tile_count, local_split_kv = self._get_k_tile_count(
                split_kv, cache_seqs, block_split_kvs, blk_coord
            )
            if k_tile_count > 0:
                pv_tiled_mma = self._make_pv_tiled_mma()
                req_idx = blk_coord[2] >> 1
                common_params = SimpleNamespace(
                    blk_coord=blk_coord,
                    split_kv=split_kv,
                    local_split_kv=local_split_kv,
                    smem_exchange=compute_common_params.smem_exchange,
                    mAccO=compute_common_params.mAccO,
                    mO=compute_common_params.mO,
                    K=cache_seqs[req_idx],
                    L=compute_common_params.L,
                    H=compute_common_params.H,
                    cta_m_offset=compute_common_params.cta_m_offset,
                    tmem_ptr=tmem_ptr,
                    tidx=tidx,
                    tiled_mma_pv=pv_tiled_mma,
                )

                k_tile_count_init = k_tile_count
                while k_tile_count > 0:
                    p_cor_handle = p_cor_consumer.wait_and_advance()
                    row_sum, row_max, correction_factor, no_correction = (
                        self.get_correction_factor(common_params, p_cor_handle)
                    )

                    if k_tile_count_init != k_tile_count:
                        if cutlass.const_expr(self.per_iteration_mma_o):
                            skip_correction = cute.arch.vote_all_sync(
                                no_correction == 1
                            )
                            for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
                                mma_o_handle = mma_o_consumer.wait_and_advance()
                                self._rescale_one_iter(
                                    common_params,
                                    correction_factor,
                                    skip_correction,
                                    iter_n,
                                )
                                mma_o_handle.release()
                        else:
                            mma_o_handle = mma_o_consumer.wait_and_advance()
                            self.rescale(
                                common_params,
                                correction_factor,
                                no_correction,
                                mma_o_handle,
                            )

                    k_tile_count = k_tile_count - 1
                    if k_tile_count == 0:
                        if cutlass.const_expr(self.per_iteration_mma_o):
                            tidx_local = common_params.tidx % (
                                self.num_compute_warps * self.threads_per_warp
                            )
                            if cutlass.const_expr(self.warps_in_n == 2):
                                common_params.smem_exchange[tidx_local] = row_sum
                                assert self.epilogue_exchange_sync_bar is not None
                                self.epilogue_exchange_sync_bar.arrive_and_wait()
                                row_sum = (
                                    row_sum
                                    + common_params.smem_exchange[
                                        (tidx_local + 64)
                                        % (
                                            self.num_compute_warps
                                            * self.threads_per_warp
                                        )
                                    ]
                                )
                            for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
                                mma_o_handle = mma_o_consumer.wait_and_advance()
                                self._epilogue_one_iter(
                                    common_params,
                                    epilogue_params,
                                    row_sum,
                                    row_max,
                                    tidx_local,
                                    iter_n,
                                    params,
                                )
                                mma_o_handle.release()
                        else:
                            mma_o_handle = mma_o_consumer.wait_and_advance()
                            self.epilogue(
                                common_params,
                                epilogue_params,
                                row_sum,
                                row_max,
                                mma_o_handle,
                                params,
                            )

            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()


class BlackwellGemma4DesignCMlaForward(BlackwellMultiLatentAttentionForward):
    """Blackwell single-load Design C 640-dim Full Attention kernel."""

    @cute.jit
    def __call__(
        self,
        q_latent: cute.Tensor,
        q_rope: cute.Tensor,
        c_latent_0: cute.Tensor,
        c_rope_0: cute.Tensor,
        c_latent_1: cute.Tensor,
        c_rope_1: cute.Tensor,
        page_table: cute.Tensor,
        o: cute.Tensor,
        lse: cute.Tensor,
        workspace: cute.Tensor,
        split_kv: cutlass.Int32,
        cache_seqs: Optional[cute.Tensor],
        block_split_kvs: Optional[cute.Tensor],
        softmax_scale: cutlass.Float32,
        output_scale: cutlass.Float32,
        stream,
    ):
        self.q_dtype = q_latent.element_type
        self.k_dtype = c_latent_0.element_type
        self.v_dtype = c_latent_0.element_type
        self.o_dtype = o.element_type

        def _reinterpret_4d(t):
            return cute.make_tensor(
                t.iterator,
                cute.make_layout(
                    (t.shape[2], t.shape[3], t.shape[1], t.shape[0]),
                    stride=(t.stride[2], t.stride[3], t.stride[1], t.stride[0]),
                ),
            )

        q_latent = _reinterpret_4d(q_latent)
        q_rope = _reinterpret_4d(q_rope)
        o = _reinterpret_4d(o)

        def _reinterpret_3d_kv(t):
            return cute.make_tensor(
                t.iterator,
                cute.make_layout(
                    (t.shape[1], t.shape[2], t.shape[0]),
                    stride=(t.stride[1], t.stride[2], t.stride[0]),
                ),
            )

        c_latent_0 = _reinterpret_3d_kv(c_latent_0)
        c_rope_0 = _reinterpret_3d_kv(c_rope_0)
        c_latent_1 = _reinterpret_3d_kv(c_latent_1)
        c_rope_1 = _reinterpret_3d_kv(c_rope_1)

        page_table = cute.make_tensor(
            page_table.iterator,
            cute.make_layout(
                (page_table.shape[1], page_table.shape[0]),
                stride=(page_table.stride[1], page_table.stride[0]),
            ),
        )
        lse = cute.make_tensor(
            lse.iterator,
            cute.make_layout(
                (lse.shape[2], lse.shape[1], lse.shape[0]),
                stride=(lse.stride[2], lse.stride[1], lse.stride[0]),
            ),
        )

        c_latent_transpose_0 = cute.make_tensor(
            c_latent_0.iterator,
            cute.make_layout(
                (c_latent_0.shape[1], c_latent_0.shape[0], c_latent_0.shape[2]),
                stride=(c_latent_0.stride[1], c_latent_0.stride[0], c_latent_0.stride[2]),
            ),
        )
        c_latent_transpose_1 = cute.make_tensor(
            c_latent_1.iterator,
            cute.make_layout(
                (c_latent_1.shape[1], c_latent_1.shape[0], c_latent_1.shape[2]),
                stride=(c_latent_1.stride[1], c_latent_1.stride[0], c_latent_1.stride[2]),
            ),
        )

        acc_o, acc_lse = self.initialize_workspace(
            q_latent.shape[0],
            q_latent.shape[1],
            q_latent.shape[2],
            q_latent.shape[3],
            split_kv,
            self.config.acc_dtype,
            workspace,
        )

        self.pt_loader_role = Gemma4MLAPageTableLoaderRole(self.config)
        self.loader_role = Gemma4MLALoaderRole(self.config)
        self.mma_role = Gemma4MLAMmaRole(self.config, self.mainloop)
        self.mma_role.set_dtypes(self.q_dtype, self.v_dtype)
        self.compute_role = Gemma4MLAComputeRole(self.config, fusion=self.fusion)
        self.compute_role.set_dtypes(self.q_dtype)
        self.compute_role.set_barriers(self.softmax_exchange_sync_bar)
        self.correction_role = Gemma4MLACorrectionRole(
            self.config,
            fusion=self.fusion,
            v_dtype=self.v_dtype,
            o_dtype=self.o_dtype,
        )
        self.correction_role.set_barriers(self.epilogue_exchange_sync_bar)

        lp = _build_gemma4_mla_launch_params(
            self.mainloop,
            self.schedule,
            q_latent,
            q_rope,
            c_latent_0,
            c_rope_0,
            c_latent_transpose_0,
            c_latent_1,
            c_rope_1,
            c_latent_transpose_1,
            self.q_dtype,
            self.k_dtype,
            self.v_dtype,
        )
        self.shared_storage = lp.SharedStorage
        self.tma_copy_q_bytes = lp.tma_copy_q_bytes
        self.tma_copy_kc_bytes = lp.tma_copy_kc_bytes

        tile_sched_params, grid = self._compute_grid(
            o,
            split_kv,
            self.config.cluster_shape_mnk,
            self.config.max_active_clusters,
            self.config.is_persistent,
        )

        softmax_scale_log2 = softmax_scale * LOG2_E
        self.split_kv_kernel(
            lp.qk_tiled_mma,
            lp.pv_tiled_mma,
            lp.tma_atom_q_latent,
            lp.tma_tensor_q_latent,
            lp.tma_atom_q_rope,
            lp.tma_tensor_q_rope,
            lp.tma_atom_c_latent_0,
            lp.tma_tensor_c_latent_0,
            lp.tma_atom_c_rope_0,
            lp.tma_tensor_c_rope_0,
            lp.tma_atom_c_latent_transpose_0,
            lp.tma_tensor_c_latent_transpose_0,
            lp.tma_atom_c_latent_1,
            lp.tma_tensor_c_latent_1,
            lp.tma_atom_c_rope_1,
            lp.tma_tensor_c_rope_1,
            lp.tma_atom_c_latent_transpose_1,
            lp.tma_tensor_c_latent_transpose_1,
            page_table,
            o,
            lse,
            acc_o,
            acc_lse,
            split_kv,
            cache_seqs,
            block_split_kvs,
            softmax_scale_log2,
            output_scale,
            lp.q_latent_smem_layout_staged,
            lp.q_rope_smem_layout_staged,
            lp.kc_smem_layout_staged,
            lp.p_smem_layout_staged,
            lp.vc_smem_layout_staged,
            lp.kc_smem_layout_for_tma,
            lp.vc_smem_layout_for_tma,
            lp.cta_layout_vmnk,
            tile_sched_params,
            lp.SharedStorage,
        ).launch(
            grid=grid,
            block=[self.schedule.threads_per_cta, 1, 1],
            cluster=self.config.cluster_shape_mnk,
            smem=lp.SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.config.enable_pdl,
        )
        if cutlass.const_expr(acc_o is not None):
            self.reduction_kernel(
                o,
                lse,
                acc_o,
                acc_lse,
                split_kv,
                cache_seqs,
                block_split_kvs,
            ).launch(
                grid=(q_latent.shape[0], q_latent.shape[2], q_latent.shape[3]),
                block=[self.schedule.threads_per_warp * self.config.num_compute_warps, 1, 1],
                smem=MAX_SPLITS * self.config.acc_dtype.width // 8,
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=self.config.enable_pdl,
            )

    @cute.kernel
    def split_kv_kernel(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tma_atom_q_latent: cute.CopyAtom,
        mQL: cute.Tensor,
        tma_atom_q_rope: cute.CopyAtom,
        mQR: cute.Tensor,
        tma_atom_c_latent_0: cute.CopyAtom,
        mCL_0: cute.Tensor,
        tma_atom_c_rope_0: cute.CopyAtom,
        mKR_0: cute.Tensor,
        tma_atom_c_latent_transpose_0: cute.CopyAtom,
        mCLT_0: cute.Tensor,
        tma_atom_c_latent_1: cute.CopyAtom,
        mCL_1: cute.Tensor,
        tma_atom_c_rope_1: cute.CopyAtom,
        mKR_1: cute.Tensor,
        tma_atom_c_latent_transpose_1: cute.CopyAtom,
        mCLT_1: cute.Tensor,
        mPT: cute.Tensor,
        mO: Optional[cute.Tensor],
        mLSE: Optional[cute.Tensor],
        mAccO: Optional[cute.Tensor],
        mAccLSE: Optional[cute.Tensor],
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        block_split_kvs: cute.Tensor,
        softmax_scale_log2: cutlass.Float32,
        output_scale: cutlass.Float32,
        q_latent_smem_layout_staged: cute.ComposedLayout,
        q_rope_smem_layout_staged: cute.ComposedLayout,
        kc_smem_layout_staged: cute.ComposedLayout,
        p_smem_layout_staged: cute.ComposedLayout,
        vc_smem_layout_staged: cute.ComposedLayout,
        kc_smem_layout_for_tma: cute.ComposedLayout,
        vc_smem_layout_for_tma: cute.ComposedLayout,
        cta_layout_vmnk: cute.Layout,
        tile_sched_params: MLAStaticTileSchedulerParams,
        SharedStorage: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        cta_rank_in_cluster = cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster()
        )
        is_leader_cta = cta_rank_in_cluster % 2 == 0

        if warp_idx == self.schedule.load_tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_q_latent)
            cpasync.prefetch_descriptor(tma_atom_q_rope)
            cpasync.prefetch_descriptor(tma_atom_c_latent_0)
            cpasync.prefetch_descriptor(tma_atom_c_rope_0)
            cpasync.prefetch_descriptor(tma_atom_c_latent_transpose_0)
            cpasync.prefetch_descriptor(tma_atom_c_latent_1)
            cpasync.prefetch_descriptor(tma_atom_c_rope_1)
            cpasync.prefetch_descriptor(tma_atom_c_latent_transpose_1)

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        pipes = self._create_pipelines(storage, cta_layout_vmnk)
        load_q_prod, load_q_cons = pipes["load_q"]
        load_kv_prod, load_kv_cons = pipes["load_kv"]
        mma_s_prod, mma_s_cons = pipes["mma_s"]
        p_mma_prod, p_mma_cons = pipes["p_mma"]
        p_cor_prod, p_cor_cons = pipes["p_cor"]
        mma_o_prod, mma_o_cons = pipes["mma_o"]
        load_pt_prod, load_pt_cons = pipes["load_pt"]

        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_ptr_sync_bar,
            allocator_warp_id=self.schedule.mma_warp_id,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr.ptr,
        )

        pipeline_init_arrive(cluster_shape_mn=self.config.cluster_shape_mnk, is_relaxed=True)

        sQ = storage.smem_q_latent.get_tensor(
            q_latent_smem_layout_staged.outer,
            swizzle=q_latent_smem_layout_staged.inner,
        )
        sQ_rope = storage.smem_q_rope.get_tensor(
            q_rope_smem_layout_staged.outer,
            swizzle=q_rope_smem_layout_staged.inner,
        )
        sKC = storage.smem_kc.get_tensor(
            kc_smem_layout_staged.outer,
            swizzle=kc_smem_layout_staged.inner,
        )
        sKC_for_tma = storage.smem_kc.get_tensor(
            kc_smem_layout_for_tma.outer,
            swizzle=kc_smem_layout_for_tma.inner,
        )
        sP = storage.smem_p.get_tensor(
            p_smem_layout_staged.outer,
            swizzle=p_smem_layout_staged.inner,
        )
        sVC_ptr = cute.recast_ptr(sKC.iterator, vc_smem_layout_staged.inner)
        sVC = cute.make_tensor(sVC_ptr, vc_smem_layout_staged.outer)
        sVC_for_tma = cute.make_tensor(sVC_ptr, vc_smem_layout_for_tma.outer)
        sPT = storage.smem_page_table.get_tensor(
            cute.make_layout(
                (self.config.mma_qk_tiler[1] // 2, self.config.load_pt_stage)
            )
        )
        softmax_smem_exchange = storage.softmax_smem_exchange.get_tensor(
            cute.make_layout(self.config.num_compute_warps * self.schedule.threads_per_warp)
        )
        epilogue_smem_exchange = storage.epilogue_smem_exchange.get_tensor(
            cute.make_layout(self.config.num_compute_warps * self.schedule.threads_per_warp)
        )

        pipeline_init_wait(cluster_shape_mn=self.config.cluster_shape_mnk)

        if cutlass.const_expr(self.config.enable_pdl):
            cute.arch.griddepcontrol_wait()

        if (
            warp_idx >= self.schedule.empty_warp_ids[0]
            and warp_idx <= self.schedule.empty_warp_ids[-1]
        ):
            _setmaxregister_decrease(self.schedule.other_reg_num)

        if warp_idx == self.schedule.load_pt_warp_id:
            _setmaxregister_decrease(self.schedule.other_reg_num)
            self.pt_loader_role.run(
                mPT, sPT, split_kv, cache_seqs, block_split_kvs,
                load_pt_prod, tile_sched_params,
            )

        if warp_idx == self.schedule.load_tma_warp_id:
            _setmaxregister_decrease(self.schedule.other_reg_num)
            tma_common_params = SimpleNamespace(mPT=mPT, sPT=sPT)
            tma_qk_params = SimpleNamespace(
                tiled_mma_qk=tiled_mma_qk,
                tma_atom_q_latent=tma_atom_q_latent,
                tma_atom_q_rope=tma_atom_q_rope,
                tma_atom_c_latent_0=tma_atom_c_latent_0,
                tma_atom_c_rope_0=tma_atom_c_rope_0,
                tma_atom_c_latent_1=tma_atom_c_latent_1,
                tma_atom_c_rope_1=tma_atom_c_rope_1,
                mQL=mQL,
                mQR=mQR,
                mCL_0=mCL_0,
                mKR_0=mKR_0,
                mCL_1=mCL_1,
                mKR_1=mKR_1,
                sQ=sQ,
                sQ_rope=sQ_rope,
                sKC=sKC_for_tma,
            )
            tma_v_params = SimpleNamespace(
                tiled_mma_pv=tiled_mma_pv,
                tma_atom_c_latent_transpose_0=tma_atom_c_latent_transpose_0,
                tma_atom_c_latent_transpose_1=tma_atom_c_latent_transpose_1,
                mCLT_0=mCLT_0,
                mCLT_1=mCLT_1,
                sVC=sVC_for_tma,
            )
            self.loader_role.run(
                tma_common_params,
                tma_qk_params,
                tma_v_params,
                split_kv,
                cache_seqs,
                block_split_kvs,
                load_q_prod,
                load_kv_prod,
                load_pt_cons,
                tile_sched_params,
            )

        if warp_idx == self.schedule.mma_warp_id:
            _setmaxregister_decrease(self.schedule.other_reg_num)
            tmem.allocate(_get_max_tmem_alloc_cols("sm_100"))
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.config.acc_dtype)
            self.mma_role.run(
                tiled_mma_qk,
                tiled_mma_pv,
                load_q_cons,
                load_kv_cons,
                mma_s_prod,
                p_mma_cons,
                mma_o_prod,
                split_kv,
                cache_seqs,
                block_split_kvs,
                tile_sched_params,
                sQ,
                sQ_rope,
                sKC,
                sP,
                sVC,
                tmem_ptr,
                is_leader_cta,
                mCL_0.shape[1],
            )
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
            if cutlass.const_expr(self.config.enable_pdl):
                cute.arch.griddepcontrol_launch_dependents()

        if (
            warp_idx >= self.schedule.compute_warp_ids[0]
            and warp_idx <= self.schedule.compute_warp_ids[-1]
        ):
            self.compute_role.run(
                split_kv,
                cache_seqs,
                block_split_kvs,
                tile_sched_params,
                tmem_ptr=None,
                mma_s_consumer=mma_s_cons,
                p_mma_producer=p_mma_prod,
                p_cor_producer=p_cor_prod,
                softmax_smem_exchange=softmax_smem_exchange,
                mAccO=mAccO,
                mO=mO,
                mCL=mCL_0,
                K=None,
                L=mCL_0.shape[1],
                tiled_mma_qk=tiled_mma_qk,
                sP=sP,
                softmax_scale_log2=softmax_scale_log2,
                tmem=tmem,
                params=None,
            )

        if (
            warp_idx >= self.schedule.correction_warp_ids[0]
            and warp_idx <= self.schedule.correction_warp_ids[-1]
        ):
            _setmaxregister_increase(self.schedule.correction_reg_num)
            tmem.wait_for_alloc()
            tmem_ptr_corr = tmem.retrieve_ptr(self.config.acc_dtype)
            cta_m_offset = (bidx % cute.size(tiled_mma_qk.thr_id.shape)) * (
                self.config.mma_qk_tiler[0] // self.config.cluster_shape_mnk[0]
            )
            corr_common_params = SimpleNamespace(
                smem_exchange=epilogue_smem_exchange,
                mAccO=mAccO,
                mO=mO,
                L=mCL_0.shape[1],
                H=mQL.shape[0],
                cta_m_offset=cta_m_offset,
            )
            corr_epilogue_params = SimpleNamespace(
                output_scale=output_scale,
                softmax_scale_log2=softmax_scale_log2,
                mAccLSE=mAccLSE,
                mLSE=mLSE,
            )
            self.correction_role.run(
                split_kv,
                cache_seqs,
                block_split_kvs,
                tile_sched_params,
                tmem_ptr_corr,
                p_cor_consumer=p_cor_cons,
                mma_o_consumer=mma_o_cons,
                compute_common_params=corr_common_params,
                epilogue_params=corr_epilogue_params,
                params=None,
            )

    @cute.kernel
    def reduction_kernel(
        self,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        mAccO: cute.Tensor,
        mAccLSE: cute.Tensor,
        split_kv: cutlass.Int32,
        cache_seqs: cute.Tensor,
        block_split_kvs: cute.Tensor,
    ):
        bidx, bidy, bidz = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        blk_coord = (bidx, bidy, bidz)
        req_idx = blk_coord[2] >> 1
        local_split_kv = (
            block_split_kvs[req_idx] if self.config.is_var_split_kv else split_kv
        )
        k_tile_total = cute.ceil_div(
            cache_seqs[req_idx], self.config.mma_qk_tiler[1]
        )
        if k_tile_total > 0:
            k_tile_per_cta = cute.ceil_div(k_tile_total, local_split_kv)
            local_split_kv = cute.ceil_div(k_tile_total, k_tile_per_cta)
        else:
            local_split_kv = cutlass.Int32(0)

        smem = utils.SmemAllocator()
        storage = smem.allocate(MAX_SPLITS * self.config.acc_dtype.width // 8, 16)
        lse_scale_ptr = cute.recast_ptr(storage, dtype=self.config.acc_dtype)
        smem_lse_scale = cute.make_tensor(lse_scale_ptr, cute.make_layout(MAX_SPLITS))

        if cutlass.const_expr(self.config.enable_pdl):
            cute.arch.griddepcontrol_wait()
        gLSE = mAccLSE[blk_coord[0], None, blk_coord[1], blk_coord[2]]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == 0:
            lse_per_thread = cute.ceil_div(MAX_SPLITS, self.schedule.threads_per_warp)
            local_lse = cute.make_rmem_tensor(
                cute.make_layout(lse_per_thread), self.config.lse_dtype
            )
            lse_max = -self.config.lse_dtype.inf
            for i in cutlass.range_constexpr(lse_per_thread):
                split_kv_idx = tidx + i * self.schedule.threads_per_warp
                local_lse[i] = (
                    gLSE[split_kv_idx]
                    if cute.elem_less(split_kv_idx, local_split_kv)
                    else -self.config.lse_dtype.inf
                )
                lse_max = cute.arch.fmax(lse_max, local_lse[i])
            lse_max = cute.arch.warp_reduction_max(lse_max)
            lse_max = lse_max if lse_max != -self.config.lse_dtype.inf else 0.0
            sum_lse = 0.0
            for i in cutlass.range_constexpr(lse_per_thread):
                sum_lse += cute.math.exp2(local_lse[i] - lse_max, fastmath=True)
            sum_lse = cute.arch.warp_reduction_sum(sum_lse)
            global_lse = (
                lse_max + cute.math.log2(sum_lse, fastmath=True)
                if not sum_lse == self.config.lse_dtype(0.0) or sum_lse != sum_lse
                else self.config.lse_dtype.inf
            )
            if tidx == 0:
                mLSE[blk_coord[0], blk_coord[1], blk_coord[2]] = global_lse
            for i in cutlass.range_constexpr(lse_per_thread):
                split_kv_idx = tidx + i * self.schedule.threads_per_warp
                if cute.elem_less(split_kv_idx, local_split_kv):
                    smem_lse_scale[split_kv_idx] = cute.math.exp2(
                        local_lse[i] - global_lse, fastmath=True
                    )

        pipeline.sync(barrier_id=4)

        elements_per_thread = cute.ceil_div(
            self.config.latent_dim,
            self.schedule.threads_per_warp * self.config.num_compute_warps,
        )
        gAccO = mAccO[blk_coord[0], None, None, blk_coord[1], blk_coord[2]]
        rAccO = cute.make_rmem_tensor(
            cute.make_layout(elements_per_thread), self.config.acc_dtype
        )
        rO = cute.make_rmem_tensor(cute.make_layout(elements_per_thread), self.o_dtype)
        rAccO.fill(0.0)
        for i in range(local_split_kv):
            scale_i = smem_lse_scale[i]
            for j in cutlass.range_constexpr(elements_per_thread):
                element_idx = (
                    tidx + j * self.schedule.threads_per_warp * self.config.num_compute_warps
                )
                rAccO[j] += gAccO[i, element_idx] * scale_i
        kv_h = blk_coord[2] & 1
        q_pos = blk_coord[0] // self.config.gqa_group_size
        g_idx = blk_coord[0] % self.config.gqa_group_size
        # Linear row index in [B * q_len, 2 * gqa, 512] contiguous layout (zero-copy!)
        out_tok = req_idx * self.config.q_len_per_req + q_pos
        out_head = kv_h * self.config.gqa_group_size + g_idx
        out_row = out_tok * (self.config.num_kv_heads * self.config.gqa_group_size) + out_head
        # mO backing storage has contiguous shape [B * 2 * q_len * gqa, 512]
        mO_flat = cute.make_tensor(
            mO.iterator,
            cute.make_layout(
                (mO.shape[0] * mO.shape[3], self.config.latent_dim),
                stride=(self.config.latent_dim, 1),
            ),
        )
        for j in cutlass.range_constexpr(elements_per_thread):
            rO[j] = rAccO[j].to(self.o_dtype)
            element_idx = (
                tidx + j * self.schedule.threads_per_warp * self.config.num_compute_warps
            )
            mO_flat[out_row, element_idx] = rO[j]


@functools.cache
def _compile_gemma4_mla_kernel(
    page_size: int,
    q_len_per_req: int,
    gqa_group_size: int,
    is_workspace_size_zero: bool,
    enable_pdl: bool,
    device_idx: int,
):
    cluster_shape_mnk = (2, 1, 1)
    config = Gemma4MLAConfig(
        latent_dim=512,
        rope_dim=128,
        acc_dtype=cutlass.Float32,
        lse_dtype=cutlass.Float32,
        mma_qk_tiler_mn=(128, 128),
        mma_pv_tiler_mn=(128, 256),
        max_active_clusters=get_max_active_clusters(2),
        page_size=page_size,
        skip_correction_threshold=0.0,
        is_persistent=False,
        is_var_seq=True,
        is_var_split_kv=False,
        enable_pdl=enable_pdl,
        load_kv_stage=14,
        q_len_per_req=q_len_per_req,
        gqa_group_size=gqa_group_size,
    )
    fusion = AttentionFusion()
    kernel_obj = BlackwellGemma4DesignCMlaForward(config, fusion=fusion)

    sym_b_eff = cute.sym_int()
    sym_b_req = cute.sym_int()
    sym_s = cute.sym_int()
    sym_h = cute.sym_int()
    sym_pages = cute.sym_int()
    sym_max_pages = cute.sym_int()
    sym_ws = cute.sym_int()

    # q_latent: [B*2, 1, H, 512], q_rope: [B*2, 1, H, 128]
    q_latent_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_b_eff, sym_s, sym_h, 512), stride_order=(3, 2, 1, 0), assumed_align=16
    )
    q_rope_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_b_eff, sym_s, sym_h, 128), stride_order=(3, 2, 1, 0), assumed_align=16
    )
    # KV views over [num_pages, page_size, 2, 640]: strides (page_size*1280, 1280, 1)!
    kv_stride_p = page_size * 1280
    c_latent_fake = cute.runtime.make_fake_tensor(
        cutlass.BFloat16, (sym_pages, page_size, 512), stride=(kv_stride_p, 1280, 1), assumed_align=16
    )
    c_rope_fake = cute.runtime.make_fake_tensor(
        cutlass.BFloat16, (sym_pages, page_size, 128), stride=(kv_stride_p, 1280, 1), assumed_align=16
    )
    page_table_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (sym_b_req, sym_max_pages), stride_order=(1, 0), assumed_align=16
    )
    o_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_b_eff, sym_s, sym_h, 512), stride_order=(3, 2, 1, 0), assumed_align=16
    )
    lse_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (sym_b_eff, sym_s, sym_h), stride_order=(2, 1, 0), assumed_align=16
    )
    workspace_fake = (
        None
        if is_workspace_size_zero
        else cute.runtime.make_fake_compact_tensor(cutlass.Uint8, (sym_ws,), assumed_align=128)
    )
    cache_seqs_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (sym_b_req,), assumed_align=16
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    return cute.compile(
        kernel_obj,
        q_latent_fake,
        q_rope_fake,
        c_latent_fake,
        c_rope_fake,
        c_latent_fake,
        c_rope_fake,
        page_table_fake,
        o_fake,
        lse_fake,
        workspace_fake,
        cutlass.Int32(1),
        cache_seqs_fake,
        None,
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        stream,
        options="--opt-level 2 --enable-tvm-ffi",
    )


def choose_gemma4_mla_split_kv(
    bs: int,
    max_seq_len: int,
    num_sm: int,
    split_kv_override: Optional[int] = None,
) -> int:
    if split_kv_override is not None:
        return max(1, min(MAX_SPLITS, split_kv_override))
    b_eff = bs * 2
    max_clusters = max(1, num_sm // 2)  # 74 on B300 (148 SMs)
    k_tiles = max(1, (max_seq_len + 127) // 128)
    # Wave-aware split selection for non-persistent 2-CTA Blackwell clusters:
    # Fill 1 full wave (~72/74 clusters); if 1-wave SM fill < 90% (e.g. bs=8: 64/74),
    # fill 2 full waves (bs=8 -> sk=9 -> 144/148 clusters = 97.3% SM util).
    sk1 = max(1, max_clusters // b_eff)
    if (b_eff * sk1) / max_clusters < 0.90:
        sk2 = max(1, (2 * max_clusters) // b_eff)
        if (b_eff * sk2) / (2 * max_clusters) > (b_eff * sk1) / max_clusters:
            target = sk2
        else:
            target = sk1
    else:
        target = sk1
    if bs == 1 and target == 37:
        target = 36  # empirical optimum on B300 (72 clusters)
    max_useful = max(1, k_tiles // 2) if k_tiles > 2 else 1
    return max(1, min(MAX_SPLITS, target, max_useful))


def gemma4_design_c_mla_forward(
    q_latent: torch.Tensor,      # [B*2, 1, q_len*8, 512] BF16
    q_rope: torch.Tensor,        # [B*2, 1, q_len*8, 128] BF16
    kv640_buf: torch.Tensor,     # [num_slots, 2, 640] BF16
    page_table: torch.Tensor,    # [B, max_pages] int32
    seq_lens: torch.Tensor,      # [B] int32
    workspace: torch.Tensor,     # uint8 workspace (>= 64 MB)
    max_seq_len: int,
    softmax_scale: float,
    page_size: int = 64,
    q_len_per_req: int = 16,
    gqa_group_size: int = 8,
    enable_pdl: bool = True,
    split_kv_override: Optional[int] = None,
) -> torch.Tensor:
    bs = page_table.shape[0]
    b_eff = bs * 2
    h_packed = q_len_per_req * gqa_group_size
    num_pages = kv640_buf.shape[0] // page_size
    kv4d = kv640_buf.view(num_pages, page_size, 2, 640)
    c_latent_0 = kv4d[:, :, 0, :512]
    c_rope_0 = kv4d[:, :, 0, 512:640]
    c_latent_1 = kv4d[:, :, 1, :512]
    c_rope_1 = kv4d[:, :, 1, 512:640]

    num_sm = get_num_sm(q_latent.device)
    split_kv = choose_gemma4_mla_split_kv(bs, max_seq_len, num_sm, split_kv_override)
    ws_needed = mla_get_workspace_size(h_packed, 1, 512, b_eff, split_kv, 32)
    while split_kv > 1 and ws_needed > workspace.numel():
        split_kv = max(1, split_kv // 2)
        ws_needed = mla_get_workspace_size(h_packed, 1, 512, b_eff, split_kv, 32)

    use_ws = split_kv > 1
    # reduction_kernel zeroes seq_len==0 padded slots when use_ws=True; for split_kv==1 zero-init o.
    o = (
        torch.empty((b_eff, 1, h_packed, 512), dtype=torch.bfloat16, device=q_latent.device)
        if use_ws
        else torch.zeros((b_eff, 1, h_packed, 512), dtype=torch.bfloat16, device=q_latent.device)
    )
    lse = torch.empty((b_eff, 1, h_packed), dtype=torch.float32, device=q_latent.device)
    if not torch.cuda.is_current_stream_capturing():
        # Warm both split_kv>1 and split_kv==1 specializations eagerly before CUDA graph capture
        _compile_gemma4_mla_kernel(
            page_size, q_len_per_req, gqa_group_size, False, enable_pdl, q_latent.device.index
        )
        _compile_gemma4_mla_kernel(
            page_size, q_len_per_req, gqa_group_size, True, enable_pdl, q_latent.device.index
        )
    fn = _compile_gemma4_mla_kernel(
        page_size, q_len_per_req, gqa_group_size, not use_ws, enable_pdl, q_latent.device.index
    )
    fn(
        q_latent,
        q_rope,
        c_latent_0,
        c_rope_0,
        c_latent_1,
        c_rope_1,
        page_table,
        o,
        lse,
        workspace if use_ws else None,
        split_kv,
        seq_lens,
        None,
        float(softmax_scale),
        1.0,
    )
    if use_ws:
        # reduction_kernel wrote directly in [B*q_len, 16, 512] order (zero extra copy!)
        return o.view(bs * q_len_per_req, 2 * gqa_group_size, 512)
    return o.view(bs, 2, q_len_per_req, gqa_group_size, 512).permute(0, 2, 1, 3, 4).reshape(bs * q_len_per_req, 2 * gqa_group_size, 512)

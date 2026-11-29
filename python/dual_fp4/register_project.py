"""Launch a persistent native NVFP4 mainloop with a paired-row BF16 epilogue."""

from functools import lru_cache

import cutlass
import cutlass.cute as cute
import torch
from flashinfer.cute_dsl.utils import get_max_active_clusters

from dual_fp4.register_sm100 import Sm100BlockScaledPersistentDenseGemmKernel


class PairedProjection(Sm100BlockScaledPersistentDenseGemmKernel):
    """Bind packed NVFP4 operands to an output with one row per activation pair."""

    @cute.jit
    def run(
        self,
        w: cute.Tensor,
        x: cute.Tensor,
        out: cute.Tensor,
        ws: cute.Pointer,
        xs: cute.Pointer,
        alpha: cute.Tensor,
        undo: cute.Tensor,
        clusters: cutlass.Constexpr,
        stream,
    ):
        """Build the pair geometry and invoke the tensor-core mainloop."""
        n, k = w.shape[0], w.shape[1] * 2
        p = x.shape[0]
        weights = cute.make_tensor(
            cute.recast_ptr(w.iterator, dtype=cutlass.Float4E2M1FN),
            cute.make_ordered_layout((n, k, 1), order=(1, 0, 2)),
        )
        activation = cute.make_tensor(
            cute.recast_ptr(x.iterator, dtype=cutlass.Float4E2M1FN),
            cute.make_ordered_layout((p, k, 1), order=(1, 0, 2)),
        )
        dest = cute.make_tensor(
            out.iterator,
            cute.make_ordered_layout((n, undo.shape[0], 1), order=(0, 1, 2)),
        )
        sa = cute.make_tensor(ws, cute.make_layout(1))
        sb = cute.make_tensor(xs, cute.make_layout(1))
        self(weights, activation, sa, sb, dest, alpha, undo, clusters, stream)


@lru_cache(maxsize=64)
def compile_kernel(tile: tuple[int, int], cluster: tuple[int, int], device: int):
    """Compile dynamic input shapes for one physical tile and CTA cluster.

    :param tile: Output-channel and physical-row dimensions.
    :param cluster: Cluster shape.
    :param device: CUDA context whose maximum cluster occupancy is used.
    :returns: CuTe TVM-FFI callable.
    """
    make = cute.runtime.make_fake_compact_tensor
    w = make(
        cutlass.Uint8,
        (cute.sym_int(), cute.sym_int()),
        stride_order=(1, 0),
        assumed_align=32,
    )
    x = make(
        cutlass.Uint8,
        (cute.sym_int(), cute.sym_int()),
        stride_order=(1, 0),
        assumed_align=32,
    )
    y = make(
        cutlass.BFloat16,
        (cute.sym_int(), cute.sym_int()),
        stride_order=(1, 0),
        assumed_align=16,
    )
    a = make(cutlass.Float32, (1,), assumed_align=4)
    u = make(cutlass.Float32, (cute.sym_int(),), assumed_align=4)
    sf = cute.runtime.make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, 16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    kernel = PairedProjection(16, tile, cluster, True, False)
    return cute.compile(
        kernel.run,
        w,
        x,
        y,
        sf,
        sf,
        a,
        u,
        get_max_active_clusters(cluster[0] * cluster[1]),
        stream,
        options="--opt-level 2 --enable-tvm-ffi",
    )


def project_pair(
    codes: torch.Tensor,
    scales: torch.Tensor,
    undo: torch.Tensor,
    weight: torch.Tensor,
    ws: torch.Tensor,
    alpha: torch.Tensor,
    tile: tuple[int, int] = (128, 16),
    cluster: tuple[int, int] = (1, 1),
) -> torch.Tensor:
    """Return the compressed row output of one native persistent block-scaled GEMM.

    :param codes: Alternating packed planes.
    :param scales: Interleaved E4M3 activation scales.
    :param undo: Inverse row boosts.
    :param weight: Packed W4 rows.
    :param ws: Swizzled W4 scales.
    :param alpha: Checkpoint GEMM multiplier.
    :param tile: Physical tile shape.
    :param cluster: CTA cluster shape.
    :returns: BF16 output.
    """
    if tile[1] < 64 and codes.shape[0] > tile[1]:
        raise ValueError(
            "Narrow native MMA tiles require the physical activation to fit one scale tile"
        )
    out = torch.empty(
        (undo.numel(), weight.shape[0]), device=weight.device, dtype=torch.bfloat16
    )
    fn = compile_kernel(tile, cluster, weight.get_device())
    fn(weight, codes, out, ws.data_ptr(), scales.data_ptr(), alpha.reshape(1), undo)
    return out

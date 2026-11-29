"""Dispatch the two-plane encoder and register-folded tensor-core projection on B300."""

from pathlib import Path

import torch

from dual_fp4.kernels import project as triton_project
from dual_fp4.register_project import project_pair
from dual_fp4.register_splitk import project_pair_splitk

_PACK_LOADED = [False]


def _ensure_pack_library_loaded() -> None:
    if _PACK_LOADED[0]:
        return
    so_path = Path(__file__).with_name("dual_fp4_pack.so")
    if so_path.is_file():
        torch.ops.load_library(str(so_path))
    else:
        from torch.utils.cpp_extension import load

        load(
            "dual_fp4_pack",
            sources=[str(Path(__file__).with_name("csrc") / "pack.cu")],
            extra_cuda_cflags=["-O3", "--fmad=false", "--expt-relaxed-constexpr"],
            is_python_module=False,
        )
    _PACK_LOADED[0] = True


if Path(__file__).with_name("dual_fp4_pack.so").is_file():
    _ensure_pack_library_loaded()


def pack(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    inverse: torch.Tensor,
    geglu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode the rank-local activation and both sets of block scales in one CUDA kernel.

    :param x: Contiguous raw or merged GeGLU BF16 activations.
    :param global_scale: The checkpoint's activation scale.
    :param inverse: The inverse scale prepared by the serving engine.
    :param geglu: Evaluate and round tanh-GeGLU on the merged input.
    :returns: Alternating primary and correction rows, swizzled scales and inverse boosts.
    """
    _ensure_pack_library_loaded()
    width = x.shape[1] // 2 if geglu else x.shape[1]
    threads = 256 if width == 5376 else 512
    return torch.ops.dual_fp4_cuda.pack(x, global_scale, inverse, geglu, threads)


def project(
    codes: torch.Tensor,
    scales: torch.Tensor,
    undo: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Apply the shape-selected paired-row projection before tensor-parallel reduction.

    :param codes: Alternating packed activation rows.
    :param scales: Interleaved E4M3 block scales.
    :param undo: Per-row multiplier for the second product.
    :param weight: Packed NVFP4 weights.
    :param weight_scales: Swizzled E4M3 weight block scales.
    :param alpha: Checkpoint product scale.
    :returns: Rank-local corrected BF16 rows.
    """
    rows = undo.numel()
    if rows == 0:
        return weight.new_empty((0, weight.shape[0]), dtype=torch.bfloat16)
    if rows >= 768:
        return project_pair(
            codes, scales, undo, weight, weight_scales, alpha, (256, 256), (2, 2)
        )
    out_features = weight.shape[0]
    if out_features >= 16384:
        # Wide projections (e.g. gate_up N=21504): Triton wins on cold HBM for
        # M in [17, 64]; 2x2 clustered CuTe-DSL wins for M >= 65.
        if 16 < rows <= 64:
            return triton_project(codes, scales, undo, weight, weight_scales, alpha)
        if rows <= 8:
            return project_pair(
                codes, scales, undo, weight, weight_scales, alpha, (256, 16), (2, 1)
            )
        if rows <= 16:
            return project_pair(
                codes, scales, undo, weight, weight_scales, alpha, (256, 32), (2, 1)
            )
        return project_pair(
            codes, scales, undo, weight, weight_scales, alpha, (256, 128), (2, 2)
        )
    # Narrow projections (e.g. down_proj N=5376): avoid Triton (24 us cliff);
    # tile_n=64 doubles CTA occupancy for M in [17, 96], 2x2 cluster wins >= 97.
    if rows <= 8:
        return project_pair(
            codes, scales, undo, weight, weight_scales, alpha, (256, 16), (2, 1)
        )
    if rows <= 16:
        return project_pair(
            codes, scales, undo, weight, weight_scales, alpha, (256, 32), (2, 1)
        )
    if rows <= 96:
        return project_pair(
            codes, scales, undo, weight, weight_scales, alpha, (256, 64), (2, 1)
        )
    return project_pair(
        codes, scales, undo, weight, weight_scales, alpha, (256, 128), (2, 2)
    )


def project_splitk_down(
    codes: torch.Tensor,
    scales: torch.Tensor,
    undo: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Split-K=3 down_proj (N=5376, K=10752) outputting [3, M, 5376] FP32 partials
    for M <= 64, reduced inside the fused post-MLP NVLink P2P AllReduce kernel.
    """
    rows = undo.numel()
    if rows == 0 or rows > 64 or weight.shape[0] != 5376 or weight.shape[1] != 5376:
        return project(codes, scales, undo, weight, weight_scales, alpha), 1
    if rows <= 16:
        out = project_pair_splitk(
            codes, scales, undo, weight, weight_scales, alpha, (256, 32), (2, 1), 3, out_fp32=True
        )
        return out, 3
    if rows <= 32:
        out = project_pair_splitk(
            codes, scales, undo, weight, weight_scales, alpha, (256, 64), (2, 1), 3, out_fp32=True
        )
        return out, 3
    out = project_pair_splitk(
        codes, scales, undo, weight, weight_scales, alpha, (256, 128), (2, 1), 3, out_fp32=True
    )
    return out, 3

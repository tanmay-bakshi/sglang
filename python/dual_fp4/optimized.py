"""Dispatch the two-plane encoder and register-folded tensor-core projection on B300."""

from pathlib import Path

import torch

from dual_fp4.kernels import project as triton_project
from dual_fp4.register_project import project_pair

torch.ops.load_library(str(Path(__file__).with_name("dual_fp4_pack.so")))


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
    if 32 < rows <= 128:
        return triton_project(codes, scales, undo, weight, weight_scales, alpha)
    if rows <= 8:
        tile_n = 16
    elif rows <= 16:
        tile_n = 32
    elif rows <= 32:
        tile_n = 64
    else:
        tile_n = 128
    return project_pair(
        codes, scales, undo, weight, weight_scales, alpha, (256, tile_n), (2, 1)
    )

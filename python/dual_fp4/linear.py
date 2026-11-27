"""Native two-plane FP4 linear methods for the Gemma dense feed-forward projections."""

import logging

import torch

from dual_fp4.optimized import pack, project, project_splitk_down
from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4LinearMethod

logger = logging.getLogger(__name__)
PackedActivation = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@torch.library.custom_op("dual_fp4::geglu_pack", mutates_args=(), device_types="cuda")
def geglu_pack(
    gate_up: torch.Tensor, g: torch.Tensor, inv: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode the rounded GeGLU product directly as two NVFP4 planes.

    :param gate_up: Merged BF16 gate and up projections.
    :param g: Checkpoint input scale.
    :param inv: Native inverse input scale.
    :returns: Packed codes, block scales and row multipliers.
    """
    return pack(gate_up, g, inv, True)


@geglu_pack.register_fake
def _geglu_shape(
    gate_up: torch.Tensor, g: torch.Tensor, inv: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Describe the symbolic prefill pack outputs.

    :param gate_up: Merged input.
    :param g: Input scale.
    :param inv: Its inverse.
    :returns: Fake tensors with the physical native layout.
    """
    rows, k2 = gate_up.shape
    return (
        gate_up.new_empty((2 * rows, k2 // 4), dtype=torch.uint8),
        gate_up.new_empty(
            (((2 * rows + 127) // 128) * 128, k2 // 32), dtype=torch.float8_e4m3fn
        ),
        gate_up.new_empty((rows,), dtype=torch.float32),
    )


@torch.library.custom_op(
    "dual_fp4::packed_linear", mutates_args=(), device_types="cuda"
)
def packed_linear(
    c: torch.Tensor,
    s: torch.Tensor,
    u: torch.Tensor,
    w: torch.Tensor,
    ws: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Multiply a packed pair of planes and round its combined BF16 output.

    :param c: Packed activation codes.
    :param s: Swizzled activation scales.
    :param u: Row multipliers.
    :param w: Native weight codes.
    :param ws: Swizzled weight scales.
    :param alpha: Global GEMM scale.
    :returns: Corrected rank-local projection.
    """
    return project(c, s, u, w, ws, alpha)


@packed_linear.register_fake
def _packed_shape(
    c: torch.Tensor,
    s: torch.Tensor,
    u: torch.Tensor,
    w: torch.Tensor,
    ws: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Describe one BF16 output per logical row and weight output channel.

    :param c: Packed codes.
    :param s: Activation scales.
    :param u: Row multipliers.
    :param w: Packed weights.
    :param ws: Weight scales.
    :param alpha: Global GEMM scale.
    :returns: Symbolic projection.
    """
    return u.new_empty((u.shape[0], w.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op("dual_fp4::linear", mutates_args=(), device_types="cuda")
def raw_linear(
    x: torch.Tensor,
    g: torch.Tensor,
    inv: torch.Tensor,
    w: torch.Tensor,
    ws: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Encode and project one raw BF16 MLP input.

    :param x: Input activations.
    :param g: Input scale.
    :param inv: Native inverse input scale.
    :param w: Packed weights.
    :param ws: Swizzled weight scales.
    :param alpha: Global GEMM scale.
    :returns: Rank-local corrected BF16 projection.
    """
    return project(*pack(x, g, inv), w, ws, alpha)


@raw_linear.register_fake
def _raw_shape(
    x: torch.Tensor,
    g: torch.Tensor,
    inv: torch.Tensor,
    w: torch.Tensor,
    ws: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Describe the raw-input operator to the production graph compiler.

    :param x: Input.
    :param g: Input scale.
    :param inv: Native inverse scale.
    :param w: Native weights.
    :param ws: Weight scales.
    :param alpha: Global GEMM scale.
    :returns: Symbolic output.
    """
    return x.new_empty((x.shape[0], w.shape[0]))


class TwoPlaneLinearMethod(ModelOptFp4LinearMethod):
    """A fixed-weight NVFP4 method for the bias-free dense Gemma MLP."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Prepare the release weight layout and retain its FP32 input scale.

        :param layer: A merged gate/up or down projection.
        """
        if (
            not get_fp4_gemm_runner_backend().is_flashinfer_cutedsl()
            or self.quant_config.is_awq
        ):
            raise ValueError(
                "Two-plane projection requires standard native CuTe-DSL NVFP4 weights"
            )
        g = layer.input_scale.max().to(torch.float32)
        super().process_weights_after_loading(layer)
        if (
            layer.weights_padding_cols != 0
            or layer.weight.shape[0] != layer.output_size_per_partition
        ):
            raise ValueError("Unsupported padded weight layout")
        layer.register_buffer("two_plane_input_scale", g, persistent=False)
        logger.info(
            "Two-plane NVFP4 prepared rank-local weight %s on %s",
            tuple(layer.weight.shape),
            layer.weight.device,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | PackedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the paired tensor-core GEMM before the existing TP reduction.

        :param layer: Prepared dense projection.
        :param x: Raw input or packed GeGLU activation.
        :param bias: Optional additive projection bias.
        :returns: Rank-local BF16 result.
        """
        if bias is not None:
            raise ValueError("Gemma's two-plane dense projections must be bias free")
        if isinstance(x, tuple):
            return packed_linear(
                *x, layer.weight, layer.weight_scale_interleaved, layer.alpha
            )
        return raw_linear(
            x,
            layer.two_plane_input_scale,
            layer.input_scale_inv,
            layer.weight,
            layer.weight_scale_interleaved,
            layer.alpha,
        )


    def apply_splitk_down(
        self,
        layer: torch.nn.Module,
        x: PackedActivation,
    ) -> tuple[torch.Tensor, int]:
        """Run Split-K=3 down_proj returning (partials_fp32, 3) for M <= 64 or (bf16, 1)."""
        return project_splitk_down(
            *x, layer.weight, layer.weight_scale_interleaved, layer.alpha
        )

"""Two-plane NVFP4 encoding and matrix multiplication for Blackwell tensor cores."""

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _reciprocal(x):
    """Compute the native packer's approximate, flush-to-zero reciprocal."""
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _encode(x, global_inverse, TILE: tl.constexpr):
    """Encode 16-value blocks with the release's E4M3 scaling and E2M1 conversion."""
    blocks = tl.reshape(x, (TILE // 16, 16))
    peak = tl.max(tl.abs(blocks), axis=1)
    scale = (global_inverse * (peak * _reciprocal(6.0))).to(tl.float8e4nv)
    sf = scale.to(tl.float32)
    norm = tl.where(sf == 0, 0.0, _reciprocal(sf * _reciprocal(global_inverse)))
    vals = tl.reshape(blocks * norm[:, None], (TILE // 2, 2))
    lo, hi = tl.split(vals)
    pair = tl.inline_asm_elementwise(
        "{ .reg .b8 c; cvt.rn.satfinite.e2m1x2.f32 c, $2, $1; mov.b32 $0, {c, c, c, c}; }",
        constraints="=r,f,f",
        args=[lo, hi],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    return pair, scale


@triton.jit
def _unpack(pair, TILE: tl.constexpr):
    """Decode the actual packed nibbles for the residual subtraction."""
    magnitude = pair & 0x77777777
    nonzero_signs = (
        (magnitude << 1) | (magnitude << 2) | (magnitude << 3)
    ) & 0x88888888
    canonical = pair & (0x77777777 | nonzero_signs)
    lo, hi = tl.inline_asm_elementwise(
        """{ .reg .b8 b0,b1,b2,b3; .reg .b16 h0,h1; .reg .b32 h;
        mov.b32 {b0,b1,b2,b3}, $2; cvt.rn.f16x2.e2m1x2 h,b0;
        mov.b32 {h0,h1},h; cvt.f32.f16 $0,h0; cvt.f32.f16 $1,h1; }""",
        constraints="=f,=f,r",
        args=[canonical],
        dtype=(tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )
    return tl.reshape(tl.join(lo, hi), (TILE // 16, 16))


@triton.jit
def _sf_offset(row, block, K: tl.constexpr):
    """Address a native 128-row, four-scale-column tile."""
    return (
        (row // 128) * (K // 64) * 512
        + (block // 4) * 512
        + (row % 32) * 16
        + (row % 128 // 32) * 4
        + block % 4
    )


@triton.jit
def _gelu_mul(x, up):
    """Evaluate the release's tanh-GeGLU and round its product to BF16."""
    cubic = (0.044715 * x) * x
    inner = tl.fma(cubic, x, x)
    t = tl.extra.cuda.libdevice.tanh(0.7978845608028654 * inner)
    return ((x * (0.5 * (1.0 + t))) * up).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _pack(
    X,
    G,
    GI,
    Codes,
    Scales,
    Undo,
    rows,
    K: tl.constexpr,
    TILE: tl.constexpr,
    GEGLU: tl.constexpr,
):
    """Encode the coarse plane, row-normalized remainder and swizzled scales in one CTA."""
    row = tl.program_id(0)
    block = tl.arange(0, TILE // 16)
    sf0 = _sf_offset(2 * row, block, K)
    sf1 = _sf_offset(2 * row + 1, block, K)
    if row < rows:
        col = tl.arange(0, TILE)
        stride: tl.constexpr = K * (2 if GEGLU else 1)
        x = tl.load(X + row * stride + col, col < K, other=0).to(tl.float32)
        if GEGLU:
            up = tl.load(X + row * stride + K + col, col < K, other=0).to(tl.float32)
            x = _gelu_mul(x, up)
        g = tl.load(G)
        gi = tl.load(GI)
        first, s0 = _encode(x, gi, TILE)
        q = (_unpack(first, TILE) * s0.to(tl.float32)[:, None]) * g
        r = x - tl.reshape(q, (TILE,))
        peak = tl.max(tl.abs(r), axis=0)
        ratio = (1536.0 * g) / tl.where(peak > 0, peak, 1.0)
        exponent = tl.where(
            peak > 0, tl.maximum(-64.0, tl.minimum(64.0, tl.floor(tl.log2(ratio)))), 0.0
        )
        boosted = (r * tl.exp2(exponent)).to(tl.bfloat16).to(tl.float32)
        second, s1 = _encode(boosted, gi, TILE)
        byte = tl.arange(0, TILE // 2)
        tl.store(Codes + row * K + byte, first.to(tl.uint8), byte < K // 2)
        tl.store(Codes + row * K + K // 2 + byte, second.to(tl.uint8), byte < K // 2)
        tl.store(Scales + sf0, s0, block < K // 16)
        tl.store(Scales + sf1, s1, block < K // 16)
        tl.store(Undo + row, tl.exp2(-exponent))
    else:
        zero = tl.full((TILE // 16,), 0, tl.float32).to(tl.float8e4nv)
        tl.store(Scales + sf0, zero, block < K // 16)
        tl.store(Scales + sf1, zero, block < K // 16)


def pack(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    inverse: torch.Tensor,
    geglu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack adjacent coarse and remainder rows.

    :param x: Contiguous BF16 raw activations or merged gate/up values.
    :param global_scale: FP32 checkpoint activation scale.
    :param inverse: FP32 checkpoint inverse activation scale.
    :param geglu: Apply tanh-GeGLU before rounding the activation.
    :returns: Packed nibbles, native block scales and the inverse row boost.
    """
    rows, columns = x.shape
    k = columns // 2 if geglu else columns
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or k % 64 != 0:
        raise ValueError(
            "The dense kernel requires contiguous BF16 rows and a width divisible by 64"
        )
    padded = triton.cdiv(2 * rows, 128) * 128
    codes = torch.empty((2 * rows, k // 2), dtype=torch.uint8, device=x.device)
    scales = torch.empty((padded, k // 16), dtype=torch.float8_e4m3fn, device=x.device)
    undo = torch.empty(rows, dtype=torch.float32, device=x.device)
    _pack[(padded // 2,)](
        x,
        global_scale,
        inverse,
        codes,
        scales,
        undo,
        rows,
        k,
        triton.next_power_of_2(k),
        geglu,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return codes, scales, undo


@triton.jit
def _gemm(
    W,
    X,
    WS,
    XS,
    Alpha,
    Undo,
    Out,
    rows,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    STAGES: tl.constexpr,
):
    """Multiply the interleaved planes and fold adjacent FP32 accumulators at the output."""
    n_tile = tl.program_id(0)
    x_tile = tl.program_id(1)
    accum = tl.full((BM, BN), 0, tl.float32)
    for step in tl.range(tl.cdiv(K, BK), num_stages=STAGES):
        w = W.load([n_tile * BM, step * (BK // 2)])
        x = X.load([x_tile * BN, step * (BK // 2)])
        ws = WS.load([0, n_tile * (BM // 128), step * (BK // 64), 0, 0])
        xs = XS.load([0, x_tile * BN // 128, step * (BK // 64), 0, 0])
        ws = (
            ws.reshape(BM // 128, BK // 64, 32, 4, 4)
            .trans(0, 3, 2, 1, 4)
            .reshape(BM, BK // 16)
        )
        sf_rows: tl.constexpr = max(BN, 128)
        xs = (
            xs.reshape(sf_rows // 128, BK // 64, 32, 4, 4)
            .trans(0, 3, 2, 1, 4)
            .reshape(sf_rows, BK // 16)
        )
        if BN < 128:
            indices = x_tile * BN % 128 + tl.arange(0, BN)
            xs = tl.gather(xs, tl.broadcast_to(indices[:, None], (BN, BK // 16)), 0)
        accum = tl.dot_scaled(w, ws, "e2m1", x.T, xs, "e2m1", accum)
    partial = (accum * tl.load(Alpha)).to(tl.bfloat16).to(tl.float32)
    base, correction = tl.split(partial.reshape(BM, BN // 2, 2))
    m = x_tile * (BN // 2) + tl.arange(0, BN // 2)
    n = n_tile * BM + tl.arange(0, BM)
    undo = tl.load(Undo + m, m < rows, other=0.0)
    result = base + correction * undo[None, :]
    tl.store(
        Out + m[:, None] * N + n[None, :],
        result.T.to(tl.bfloat16),
        (m[:, None] < rows) & (n[None, :] < N),
    )


def _scale_descriptor(
    data: torch.Tensor, k: int, block_rows: int, block_k: int
) -> TensorDescriptor:
    """Build a TMA descriptor for swizzled groups of four NVFP4 scales.

    :param data: Contiguous native block scales.
    :param k: Unpacked reduction width.
    :param block_rows: CTA tile width along this operand.
    :param block_k: CTA tile width in unpacked reduction values.
    :returns: Descriptor whose loads preserve the physical scale layout.
    """
    shaped = data.view(torch.float8_e4m3fn).view(1, -1, k // 64, 2, 256)
    return TensorDescriptor.from_tensor(
        shaped, [1, max(1, block_rows // 128), block_k // 64, 2, 256]
    )


def project(
    codes: torch.Tensor,
    scales: torch.Tensor,
    undo: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    alpha: torch.Tensor,
    tile: tuple[int, int, int, int] = (128, 128, 256, 3),
) -> torch.Tensor:
    """Apply both FP4 planes in a single tensor-core GEMM with a fused BF16 pair epilogue.

    :param codes: Packed activation pairs, alternating by row.
    :param scales: Swizzled scale codes for both activation planes.
    :param undo: Per-logical-row inverse boost.
    :param weight: Native W4 codes, one output per row.
    :param weight_scales: Native swizzled weight scale codes.
    :param alpha: Release GEMM scale.
    :param tile: Output-channel, paired-row, reduction and pipeline-stage tile parameters.
    :returns: BF16 output with one row per logical token.
    """
    bm, bn, bk, stages = tile
    rows, n, k = undo.numel(), weight.shape[0], weight.shape[1] * 2
    if k % 64 != 0 or n % 128 != 0:
        raise ValueError("Unsupported reduction or weight scale alignment")
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=codes.device)
    wd = TensorDescriptor.from_tensor(weight, [bm, bk // 2])
    xd = TensorDescriptor.from_tensor(codes, [bn, bk // 2])
    ws = _scale_descriptor(weight_scales, k, bm, bk)
    xs = _scale_descriptor(scales, k, bn, bk)
    _gemm[(triton.cdiv(n, bm), triton.cdiv(2 * rows, bn))](
        wd, xd, ws, xs, alpha, undo, out, rows, n, k, bm, bn, bk, stages, num_warps=4
    )
    return out

import torch
import cutlass
import dataclasses
import cutlass.cute as cute
from einops import rearrange, reduce, repeat
from quack.gemm_config import GemmConfig
from quack.epilogue.math import pexp2
from quack.epilogue.library import identity_epi
from quack.epilogue.scaled_exp import MaxLog2, _max_prepass
from quack.epilogue.frontend import EpiMod, gemm_epilogue
from quack.operand_transform import a_transform, transform_a_operand
from quack.epilogue.ops import (
    ColVecLoad,
    ColVecReduce,
    ColVecSelect,
    RowVecLoad,
    RowVecReduce,
    TileLoad,
)

from coda.core.ops import misc_utils
from coda.core.ops.constants import LOG2_E
from coda.core.gemm.functional import _sum_reduce_compiled
from coda.core.gemm.epilogues import EpiOut, EpiValue
from coda.core.gemm.gemm_interface import (
    _kernel_op,
    epilogue_launch,
    epilogue_autotune,
)


# tile_K of the backward GEMMs, hard-coded as in quack
_BACKWARD_TILE_K = 64


# a column-vector load that pins the epilogue's subtile loop to N-major
# quack picks the order by a vote of the ops; M-major is slower here
class _NMajorColVecLoad(ColVecLoad):
    def epi_m_major_score(self, arg_tensor, gemm) -> int:
        # quack's votes: a row vector (dim 1) +4, a column vector (dim 0) -1
        misc_utils.static_assert(self.dim == 0)
        # cancels the +4 of column, the only row vector
        return -4


_max_log2_op = MaxLog2("max_log2")
_target_op = _NMajorColVecLoad("target")


@gemm_epilogue(
    ops={
        "max_log2": _max_log2_op,
        "column": RowVecLoad("column"),
        "target": _target_op,
    },
    prepass=_max_prepass,
    prepass_outs=("max_log2",),
    reduces={"off_target_sum_exp": ColVecReduce("off_target_sum_exp")},
    outs={"target_logit": ColVecSelect("target_logit", idx_op=_target_op)},
    extra_ops=(_max_log2_op.out("max_log2_out"),),
)
def scaled_exp_off_target_epi(
    acc: EpiValue,
    max_log2: EpiValue,
    column: EpiValue,
    target: EpiValue,
) -> EpiOut:
    scaled = pexp2(acc * LOG2_E - max_log2)
    off_target_mask = cutlass.select_(column == target, cute.Float32(0.0), cute.Float32(1.0))
    return {"D": scaled, "off_target_sum_exp": scaled * off_target_mask, "target_logit": acc}


def _rstd_max_prepass(
    acc: EpiValue,
    rstd: EpiValue,
) -> EpiOut:
    return {"max_log2": acc * rstd}


_rstd_max_log2_op = MaxLog2("max_log2")
_rstd_target_op = _NMajorColVecLoad("target")


@gemm_epilogue(
    ops={
        "max_log2": _rstd_max_log2_op,
        "rstd": ColVecLoad("rstd"),
        "column": RowVecLoad("column"),
        "target": _rstd_target_op,
    },
    prepass=_rstd_max_prepass,
    prepass_outs=("max_log2",),
    reduces={
        "off_target_sum_exp": ColVecReduce("off_target_sum_exp"),
        "off_target_sum_exp_logit": ColVecReduce("off_target_sum_exp_logit", scaled=True),
    },
    outs={"target_logit": ColVecSelect("target_logit", idx_op=_rstd_target_op)},
    extra_ops=(_rstd_max_log2_op.out("max_log2_out"),),
)
def rstd_scaled_exp_off_target_epi(
    acc: EpiValue,
    max_log2: EpiValue,
    rstd: EpiValue,
    column: EpiValue,
    target: EpiValue,
) -> EpiOut:
    logit = acc * rstd
    scaled = pexp2(logit * LOG2_E - max_log2)
    off_target_mask = cutlass.select_(column == target, cute.Float32(0.0), cute.Float32(1.0))
    off_target_exp = scaled * off_target_mask
    return {
        "D": scaled,
        "off_target_sum_exp": off_target_exp,
        "off_target_sum_exp_logit": (off_target_exp, logit),
        "target_logit": logit,
    }


@torch.compile(
    fullgraph=True,
    dynamic=False,
)
def _scaled_exp_cross_entropy_compiled(
    max_log2: torch.Tensor,
    off_target_sum_exp: torch.Tensor,
    target_logit: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int,
    tile_n: int,
    E: torch.Tensor,
    tile_scale: torch.Tensor,
    row_scale: torch.Tensor,
    losses: torch.Tensor,
    off_target_sum_exp_logit: torch.Tensor | None,
    zdz: torch.Tensor | None,
) -> None:
    # per-tile sums from the forward GEMM -> per-row outputs
    # ignored rows get zeros
    # limit: breaks if a target's tile is ~80 nats below its row's max
    kept = target != ignore_index
    # fp64 for range: in fp32 a row's loss is inf above ~88 nats
    max_log2 = max_log2.to(dtype=torch.float64)
    off_target_sum_exp = off_target_sum_exp.to(dtype=torch.float64)
    target_logit = target_logit.to(dtype=torch.float64)

    # each tile's scale relative to its row's max: 2^(k - k_row)
    # (M, Tiles)
    row_max_log2 = reduce(max_log2, "m t -> m 1", "max")
    per_tile_scale = torch.exp2(max_log2 - row_max_log2)
    row_max_log2 = rearrange(row_max_log2, "m 1 -> m")

    # sums of exponentials per row: off-target, target, total
    # (M,)
    row_off_target_sum_exp = reduce(
        off_target_sum_exp * per_tile_scale,
        "m t -> m",
        "sum",
    )
    row_target_exp = torch.exp2(target_logit * LOG2_E - row_max_log2)
    row_sum_exp = row_off_target_sum_exp + row_target_exp

    # loss: -log p_t
    row_loss = torch.log1p(row_off_target_sum_exp / row_target_exp)
    row_loss = torch.where(
        condition=kept,
        input=row_loss,
        other=0.0,
    )
    losses.copy_(row_loss)

    # row scale: 1 / total
    inverse_sum_exp = 1.0 / row_sum_exp
    inverse_sum_exp = torch.where(
        condition=kept,
        input=inverse_sum_exp,
        other=0.0,
    )
    row_scale.copy_(inverse_sum_exp)

    # head only: sum of logit * dlogit per row
    if off_target_sum_exp_logit is not None:
        off_target_sum_exp_logit = off_target_sum_exp_logit.to(dtype=torch.float64)
        row_off_target_sum_exp_logit = reduce(
            off_target_sum_exp_logit * per_tile_scale,
            "m t -> m",
            "sum",
        )
        row_zdz = row_off_target_sum_exp_logit - target_logit * row_off_target_sum_exp
        row_zdz = row_zdz / row_sum_exp
        row_zdz = torch.where(
            condition=kept,
            input=row_zdz,
            other=0.0,
        )
        zdz.copy_(row_zdz)

    # E's target entry: p_t - 1, stored as -(off-target sum)
    # on the scale of the target's tile
    safe_target = torch.clamp(target, min=0)
    target_tile = safe_target // tile_n
    target_tile = rearrange(target_tile, "m -> m 1")
    target_max_log2 = torch.gather(
        input=max_log2,
        dim=1,
        index=target_tile.to(dtype=torch.int64),
    )
    target_max_log2 = rearrange(target_max_log2, "m 1 -> m")
    target_entry = -row_off_target_sum_exp * torch.exp2(row_max_log2 - target_max_log2)
    target_entry = torch.where(
        condition=kept,
        input=target_entry,
        other=0.0,
    )
    # ignored rows write 0 too: harmless, their row scale is 0
    row_index = torch.arange(E.shape[0], device=E.device)
    E.index_put_(
        indices=(row_index, safe_target),
        values=target_entry.to(dtype=E.dtype),
    )

    # tile_scale: each tile's scale, repeated for every 64 columns
    # (Tiles * tile_n / 64, M)
    per_tile_scale = per_tile_scale.to(dtype=tile_scale.dtype)
    tile_scale_values = repeat(
        per_tile_scale,
        "m t -> (t r) m",
        r=tile_n // _BACKWARD_TILE_K,
    )
    tile_scale.copy_(tile_scale_values)


def _scaled_exp_forward(
    epi_fn: EpiMod,
    A: torch.Tensor,
    B: torch.Tensor,
    E: torch.Tensor,
    column: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int,
    tile_scale: torch.Tensor,
    row_scale: torch.Tensor,
    losses: torch.Tensor,
    rstd: torch.Tensor | None,
    zdz: torch.Tensor | None,
    config: GemmConfig,
) -> None:
    # forward GEMM, then the reduce step
    #   E (M, V)                scaled exponentials in bf16
    #   tile_scale (V / 64, M)  2^(k - k_row) per row and 64 columns
    #   row_scale (M,)          1 / sum of exponentials
    #   target (M,)             ignore_index on ignored rows
    #   column (V,)             each column's index in fp32
    # M and V are multiples of 128; rstd and zdz are the head's, else None
    M, N = E.shape
    assert target.dtype == torch.int32
    assert tile_scale.shape == (N // _BACKWARD_TILE_K, M)
    n_tiles = misc_utils.ceil_div(N, config.tile_n)
    max_log2 = torch.empty((M, n_tiles), dtype=torch.float32, device=A.device)
    off_target_sum_exp = torch.empty((M, n_tiles), dtype=torch.float32, device=A.device)
    # zero-init: the select skips rows with a negative target (e.g. -100)
    target_logit = torch.zeros(M, dtype=torch.float32, device=A.device)
    epi_args = {
        "max_log2": config.tile_n,
        "column": column,
        "off_target_sum_exp": off_target_sum_exp,
        "max_log2_out": max_log2,
        "target": target,
        "target_logit": target_logit,
    }
    off_target_sum_exp_logit = None
    if rstd is not None:
        off_target_sum_exp_logit = torch.empty((M, n_tiles), dtype=torch.float32, device=A.device)
        epi_args["rstd"] = rstd
        epi_args["off_target_sum_exp_logit"] = off_target_sum_exp_logit
    epilogue_launch(
        epi_fn=epi_fn,
        A=A,
        B=B,
        D=E,
        epi_args=epi_args,
        config=config,
    )
    _scaled_exp_cross_entropy_compiled(
        max_log2=max_log2,
        off_target_sum_exp=off_target_sum_exp,
        target_logit=target_logit,
        target=target,
        ignore_index=ignore_index,
        tile_n=config.tile_n,
        E=E,
        tile_scale=tile_scale,
        row_scale=row_scale,
        losses=losses,
        off_target_sum_exp_logit=off_target_sum_exp_logit,
        zdz=zdz,
    )


def _scaled_exp_prune_fn(
    config: GemmConfig,
    named_args: dict,
) -> bool:
    # whole tiles only: tile_n a multiple of 64 that divides the vocab
    vocab_size, _ = named_args["B"].shape
    return (config.tile_n % _BACKWARD_TILE_K == 0) and (vocab_size % config.tile_n == 0)


@_kernel_op(
    name="coda::_gemm_scaled_exp_cross_entropy_epi",
    mutates_args=("E", "tile_scale", "row_scale", "losses"),
)
@epilogue_autotune(prune_fn=_scaled_exp_prune_fn)
def _gemm_scaled_exp_cross_entropy_epi(
    A: torch.Tensor,
    B: torch.Tensor,
    E: torch.Tensor,
    column: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int,
    tile_scale: torch.Tensor,
    row_scale: torch.Tensor,
    losses: torch.Tensor,
    config: GemmConfig,
) -> None:
    _scaled_exp_forward(
        epi_fn=scaled_exp_off_target_epi,
        A=A,
        B=B,
        E=E,
        column=column,
        target=target,
        ignore_index=ignore_index,
        tile_scale=tile_scale,
        row_scale=row_scale,
        losses=losses,
        rstd=None,
        zdz=None,
        config=config,
    )


@_kernel_op(
    name="coda::_gemm_rmsnorm_scaled_exp_cross_entropy_epi",
    mutates_args=("E", "tile_scale", "row_scale", "losses", "zdz"),
)
@epilogue_autotune(prune_fn=_scaled_exp_prune_fn)
def _gemm_rmsnorm_scaled_exp_cross_entropy_epi(
    A: torch.Tensor,
    B: torch.Tensor,
    rstd: torch.Tensor,
    E: torch.Tensor,
    column: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int,
    tile_scale: torch.Tensor,
    row_scale: torch.Tensor,
    losses: torch.Tensor,
    zdz: torch.Tensor,
    config: GemmConfig,
) -> None:
    _scaled_exp_forward(
        epi_fn=rstd_scaled_exp_off_target_epi,
        A=A,
        B=B,
        E=E,
        column=column,
        target=target,
        ignore_index=ignore_index,
        tile_scale=tile_scale,
        row_scale=row_scale,
        losses=losses,
        rstd=rstd,
        zdz=zdz,
        config=config,
    )


# multiply A by tile_scale as the mainloop loads it, named as in quack
#   dx  colvec_ktile  one value per row and 64 columns of K
#   dw  kvec_m64      one value per 64 rows and column of K, for the transpose
@a_transform(vec_size=8, args={"scale": "colvec_ktile"})
def _lce_dx_scale(
    x: cute.TensorSSA,
    scale: cute.TensorSSA,
) -> cute.TensorSSA:
    return x * scale


@a_transform(vec_size=8, args={"scale": "kvec_m64"})
def _lce_dw_scale(
    x: cute.TensorSSA,
    scale: cute.TensorSSA,
) -> cute.TensorSSA:
    return x * scale


def _tile_scale_prune_fn(
    config: GemmConfig,
    named_args: dict,
) -> bool:
    # whole tiles of A's rows
    M, _ = named_args["A"].shape
    return M % config.tile_m == 0


# row_grad_scale (M,) = row_scale times the loss's scale
@gemm_epilogue(ops={"row_grad_scale": ColVecLoad("row_grad_scale")})
def row_grad_scale_epi(
    acc: EpiValue,
    row_grad_scale: EpiValue,
) -> EpiOut:
    return {"D": acc * row_grad_scale}


@_kernel_op(
    name="coda::_gemm_tile_scale_rows_epi",
    mutates_args=("D",),
)
@epilogue_autotune(prune_fn=_tile_scale_prune_fn)
def _gemm_tile_scale_rows_epi(
    A: torch.Tensor,
    B: torch.Tensor,
    D: torch.Tensor,
    tile_scale: torch.Tensor,
    row_grad_scale: torch.Tensor,
    config: GemmConfig,
) -> None:
    # linear_cross_entropy's dx: D = row_grad_scale * ((tile_scale * A) @ B^T)
    #   tile_scale (K / 64, M)  one value per row and 64 columns of A
    #   row_grad_scale (M,)     one value per row
    config = dataclasses.replace(config, tile_k=_BACKWARD_TILE_K)
    operand = transform_a_operand(
        mod=_lce_dx_scale,
        A=A,
        values={"scale": tile_scale},
        tile_m=config.tile_m,
        tile_k=config.tile_k,
    )
    epilogue_launch(
        epi_fn=row_grad_scale_epi,
        A=operand,
        B=B,
        D=D,
        epi_args={"row_grad_scale": row_grad_scale},
        config=config,
        transform_a=_lce_dx_scale,
    )


# alpha_residual_rmsnorm_bwd_epi with row_grad_scale (per row) for alpha
# normed carries row_grad_scale too: dweight's GEMM sums over the rows,
# so the factor has to ride on one of its inputs
@gemm_epilogue(
    outputs=("normed",),
    ops={
        "rstd": ColVecLoad("rstd"),
        "zdz": ColVecLoad("zdz"),
        "row_grad_scale": ColVecLoad("row_grad_scale"),
        "weight": RowVecLoad("weight"),
        "pre": TileLoad("pre"),
    },
    reduces={"dweight": RowVecReduce("dweight", scaled=True)},
)
def row_grad_scale_residual_rmsnorm_bwd_epi(
    acc: EpiValue,
    rstd: EpiValue,
    zdz: EpiValue,
    row_grad_scale: EpiValue,
    weight: EpiValue,
    pre: EpiValue,
) -> EpiOut:
    y = acc * row_grad_scale
    c_norm = pre * rstd
    return {
        "D": (y * weight - c_norm * zdz) * rstd,
        "normed": c_norm * weight * row_grad_scale,
        "dweight": (y, c_norm),
    }


@_kernel_op(
    name="coda::_gemm_tile_scale_residual_partial_rmsnorm_bwd_epi",
    mutates_args=("D", "dW", "C_out"),
)
@epilogue_autotune(prune_fn=_tile_scale_prune_fn)
def _gemm_tile_scale_residual_partial_rmsnorm_bwd_epi(
    A: torch.Tensor,
    B: torch.Tensor,
    D: torch.Tensor,
    C: torch.Tensor,
    tile_scale: torch.Tensor,
    row_grad_scale: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    ZdZ: torch.Tensor,
    dW: torch.Tensor,
    C_out: torch.Tensor,
    config: GemmConfig,
) -> None:
    # the head's dx: the block's RMSNorm-backward GEMM, reading E
    #   tile_scale          applied to A on load
    #   row_grad_scale (M,) row_scale times the loss's scale
    #   C_out               the normed input times row_grad_scale,
    #                       dweight's other operand
    config = dataclasses.replace(config, tile_k=_BACKWARD_TILE_K)
    M, N = D.shape
    m_tiles = misc_utils.ceil_div(M, config.tile_m)
    # RowVecReduce requires N-contiguous partials
    partials = torch.empty((m_tiles, N), dtype=torch.float32, device=A.device)
    operand = transform_a_operand(
        mod=_lce_dx_scale,
        A=A,
        values={"scale": tile_scale},
        tile_m=config.tile_m,
        tile_k=config.tile_k,
    )
    epilogue_launch(
        epi_fn=row_grad_scale_residual_rmsnorm_bwd_epi,
        A=operand,
        B=B,
        D=D,
        epi_args={
            "rstd": rstd,
            "zdz": ZdZ,
            "row_grad_scale": row_grad_scale,
            "weight": weight,
            "pre": C,
            "normed": C_out,
            "dweight": partials,
        },
        config=config,
        transform_a=_lce_dx_scale,
    )
    _sum_reduce_compiled(
        partials=partials,
        out=dW,
        dim=0,
    )


@_kernel_op(
    name="coda::_gemm_tile_scale_transposed_epi",
    mutates_args=("D",),
)
@epilogue_autotune(prune_fn=_tile_scale_prune_fn)
def _gemm_tile_scale_transposed_epi(
    A: torch.Tensor,
    B: torch.Tensor,
    D: torch.Tensor,
    tile_scale: torch.Tensor,
    config: GemmConfig,
) -> None:
    # dweight: D = (tile_scale * A) @ B^T, A the transpose of E
    #   tile_scale (M / 64, K)  one value per 64 rows of A and column of K
    config = dataclasses.replace(config, tile_k=_BACKWARD_TILE_K)
    operand = transform_a_operand(
        mod=_lce_dw_scale,
        A=A,
        values={"scale": tile_scale},
        tile_m=config.tile_m,
        tile_k=config.tile_k,
    )
    epilogue_launch(
        epi_fn=identity_epi,
        A=operand,
        B=B,
        D=D,
        epi_args={},
        config=config,
        transform_a=_lce_dw_scale,
    )

import torch
import cutlass
import dataclasses
import cutlass.cute as cute
from einops import rearrange, repeat
from quack.gemm_config import GemmConfig
from quack.epilogue.math import pexp2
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
from coda.core.gemm.epilogues import EpiOut, EpiValue, rstd_epi
from coda.core.gemm.gemm_interface import (
    _kernel_op,
    epilogue_launch,
    epilogue_autotune,
)


# tile_K of the GEMMs that read the strip, hard-coded as in quack
_STRIP_TILE_K = 64


_max_log2_op = MaxLog2("max_log2")
_target_index_op = ColVecLoad("target")


@gemm_epilogue(
    ops={
        "max_log2": _max_log2_op,
        "column": RowVecLoad("column"),
        "target_column": ColVecLoad("target_column"),
    },
    prepass=_max_prepass,
    prepass_outs=("max_log2",),
    reduces={"off_target_sum_exp": ColVecReduce("off_target_sum_exp")},
    outs={"target_logit": ColVecSelect("target_logit", idx_op=_target_index_op)},
    extra_ops=(_max_log2_op.out("max_log2_out"), _target_index_op),
)
def scaled_exp_off_target_epi(
    acc: EpiValue,
    max_log2: EpiValue,
    column: EpiValue,
    target_column: EpiValue,
) -> EpiOut:
    scaled = pexp2(acc * LOG2_E - max_log2)
    off_target_mask = cutlass.select_(column == target_column, cute.Float32(0.0), cute.Float32(1.0))
    return {"D": scaled, "off_target_sum_exp": scaled * off_target_mask, "target_logit": acc}


def _rstd_max_prepass(
    acc: EpiValue,
    rstd: EpiValue,
) -> EpiOut:
    return {"max_log2": acc * rstd}


_rstd_max_log2_op = MaxLog2("max_log2")
_rstd_target_index_op = ColVecLoad("target")


@gemm_epilogue(
    ops={
        "max_log2": _rstd_max_log2_op,
        "rstd": ColVecLoad("rstd"),
        "column": RowVecLoad("column"),
        "target_column": ColVecLoad("target_column"),
    },
    prepass=_rstd_max_prepass,
    prepass_outs=("max_log2",),
    reduces={
        "off_target_sum_exp": ColVecReduce("off_target_sum_exp"),
        "off_target_sum_exp_logit": ColVecReduce("off_target_sum_exp_logit", scaled=True),
    },
    outs={"target_logit": ColVecSelect("target_logit", idx_op=_rstd_target_index_op)},
    extra_ops=(_rstd_max_log2_op.out("max_log2_out"), _rstd_target_index_op),
)
def rstd_scaled_exp_off_target_epi(
    acc: EpiValue,
    max_log2: EpiValue,
    rstd: EpiValue,
    column: EpiValue,
    target_column: EpiValue,
) -> EpiOut:
    logit = acc * rstd
    scaled = pexp2(logit * LOG2_E - max_log2)
    off_target_mask = cutlass.select_(column == target_column, cute.Float32(0.0), cute.Float32(1.0))
    off_target_exp = scaled * off_target_mask
    return {
        "D": scaled,
        "off_target_sum_exp": off_target_exp,
        "off_target_sum_exp_logit": (off_target_exp, logit),
        "target_logit": logit,
    }


def _scaled_exp_forward(
    epi_fn: EpiMod,
    A: torch.Tensor,
    B: torch.Tensor,
    E: torch.Tensor,
    column: torch.Tensor,
    target: torch.Tensor,
    strip: torch.Tensor,
    losses: torch.Tensor,
    row_scale: torch.Tensor,
    config: GemmConfig,
    rstd: torch.Tensor | None = None,
    zdz: torch.Tensor | None = None,
) -> None:
    M, N = E.shape
    assert target.dtype == torch.int32
    assert strip.shape == (N // _STRIP_TILE_K, M)
    n_tiles = misc_utils.ceil_div(N, config.tile_n)
    epilogue_launch(
        epi_fn=epi_fn,
        A=A,
        B=B,
        D=E,
        epi_args=epi_args,
        config=config,
    )
    target_scaled = torch.empty(M, dtype=E.dtype, device=A.device)
    _scaled_exp_cross_entropy_compiled(
        max_log2=max_log2,
        off_target_sum_exp=off_target_sum_exp,
        target_logit=target_logit,
        target=target,
        tile_n=config.tile_n,
        losses=losses,
        row_scale=row_scale,
        strip=strip,
        target_scaled=target_scaled,
        off_target_sum_exp_logit=off_target_sum_exp_logit,
        zdz=zdz,
    )


@_kernel_op(
    name="coda::_gemm_scaled_exp_cross_entropy_epi",
    mutates_args=("E", "strip", "losses", "row_scale"),
)
@epilogue_autotune(prune_fn=_scaled_exp_prune_fn)
def _gemm_scaled_exp_cross_entropy_epi(
    A: torch.Tensor,
    B: torch.Tensor,
    E: torch.Tensor,
    column: torch.Tensor,
    target: torch.Tensor,
    strip: torch.Tensor,
    losses: torch.Tensor,
    row_scale: torch.Tensor,
    config: GemmConfig,
) -> None:
    _scaled_exp_forward(
        epi_fn=scaled_exp_off_target_epi,
        A=A,
        B=B,
        E=E,
        column=column,
        target=target,
        strip=strip,
        losses=losses,
        row_scale=row_scale,
        config=config,
    )


@_kernel_op(
    name="coda::_gemm_rmsnorm_scaled_exp_cross_entropy_epi",
    mutates_args=("E", "strip", "losses", "row_scale", "zdz"),
)
@epilogue_autotune(prune_fn=_scaled_exp_prune_fn)
def _gemm_rmsnorm_scaled_exp_cross_entropy_epi(
    A: torch.Tensor,
    B: torch.Tensor,
    rstd: torch.Tensor,
    E: torch.Tensor,
    column: torch.Tensor,
    target: torch.Tensor,
    strip: torch.Tensor,
    losses: torch.Tensor,
    row_scale: torch.Tensor,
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
        strip=strip,
        losses=losses,
        row_scale=row_scale,
        rstd=rstd,
        zdz=zdz,
        config=config,
    )

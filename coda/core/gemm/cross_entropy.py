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

from coda.core.ops.constants import LOG2_E
from coda.core.gemm.functional import _sum_reduce_compiled
from coda.core.gemm.epilogues import EpiOut, EpiValue, rstd_epi
from coda.core.gemm.gemm_interface import (
    _kernel_op,
    epilogue_launch,
    epilogue_autotune,
)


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

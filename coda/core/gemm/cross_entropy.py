import torch
import dataclasses
import cutlass.cute as cute
from einops import rearrange, repeat
from quack.gemm_config import GemmConfig
from quack.epilogue.math import pexp2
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

from coda.core.gemm.functional import _sum_reduce_compiled
from coda.core.gemm.epilogues import EpiOut, EpiValue, rstd_epi
from coda.core.gemm.gemm_interface import (
    _kernel_op,
    epilogue_launch,
    epilogue_autotune,
)


@gemm_epilogue(
    ops={
        "max_log2": _max_log2_op,
    },
    prepass=_max_prepass,
    prepass_outs=("max_log2",),
    reduces={"off_target": ColVecReduce("off_target")},
    outs={"target_logit": ColVecSelect("target_logit", idx_op=_target_index_op)},
    extra_ops=(_max_log2_op.out("max_log2_out"), _target_index_op),
)
def scaled_exp_off_target_epi(
    acc: EpiValue,
    max_log2: EpiValue,
) -> EpiOut:
    scaled = pexp2(acc * LOG2E - max_log2)

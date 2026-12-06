import math
import torch
import dataclasses
import cutlass.cute as cute
from einops import rearrange, repeat
from quack.gemm_config import GemmConfig
from quack.epilogue.math import pexp2
from quack.epilogue.scaled_exp import MaxLog2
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
    ops={"max_log2": _max_log2_op},
    prepass=_max_prepass,
    prepass_outs=("max_log2",),
    reduces={"sum_exp": ColVecReduce("sum_exp")},
    # max_log2_out: the finalized k, written straight from the prepass stats
    # smem (one store per (row, n-tile), zero per-element cost). Its host
    # validation enforces tile_N | N, which the pow2-offset protocol needs
    # anyway (sum_exp -- a plain add reduce -- would count the OOB lanes'
    # exp2(-k) on a ragged tile).
    extra_ops=(_max_log2_op.out("max_log2_out"),),
)
def scaled_exp_epi(acc, max_log2):
    # sum_exp folds e (POST-exp); max_log2 is the finalized k from the
    # phase-1 prepass (PRE-exp, log2 units), written out via max_log2_out.
    e = pexp2(acc * LOG2E - max_log2)
    return {"D": e, "sum_exp": e}


_max_log2_op_t = MaxLog2("max_log2")
_target_idx_op = ColVecLoad("target")


@gemm_epilogue(
    ops={"max_log2": _max_log2_op_t},
    prepass=_max_prepass,
    prepass_outs=("max_log2",),
    reduces={"sum_exp": ColVecReduce("sum_exp")},
    outs={"target_logit": ColVecSelect("target_logit", idx_op=_target_idx_op)},
    extra_ops=(_max_log2_op_t.out("max_log2_out"), _target_idx_op),
)
def scaled_exp_target_epi(acc, max_log2):
    """scaled_exp_epi + the target column's RAW logit gathered to an (m,)
    f32 colvec (``target`` int colvec in epi_args; see ColVecSelect). For
    the linear-CE glue this deletes the exact-Zy recompute (a D-length
    x/W-gather dot per row) — and the emitted Zy is the SAME accumulator
    value E was computed from, so the target-fix term is self-consistent
    rather than a reconstruction."""
    e = pexp2(acc * LOG2E - max_log2)
    return {"D": e, "sum_exp": e, "target_logit": acc}

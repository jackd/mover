"""Direct VIR -> Z3 soundness unit tests (independent of invoking `mojo`)."""

from __future__ import annotations

from mover.prover import verify_module
from mover.vir import (
    I1_TYPE,
    I64_TYPE,
    BasicBlock,
    BinOpInst,
    ContractInst,
    ICmpInst,
    Operand,
    Param,
    RetTerm,
    UnknownInst,
    VIRFunction,
    VIRModule,
)


def _single_block_fn(
    name: str, params: list[Param], insts: list, ret_val: Operand | None = None
) -> VIRModule:
    blk = BasicBlock(label=str(len(params)), instructions=insts, terminator=RetTerm(ret_val))
    fn = VIRFunction(
        name=name,
        display_name=name,
        params=params,
        ret_ty=I64_TYPE,
        blocks=[blk],
        is_user_defined=True,
    )
    return VIRModule(source_file="<unit>", functions={name: fn})


def test_signed_64bit_overflow_caught() -> None:
    # requires(x > 0); y = x + 1; prove(y > 0) -> MUST FAIL at x = INT64_MAX!
    x = Operand(var="%0", ty=I64_TYPE)
    zero = Operand(const_int=0, ty=I64_TYPE)
    one = Operand(const_int=1, ty=I64_TYPE)
    mod = _single_block_fn(
        "overflow_check",
        [Param("%0", I64_TYPE)],
        [
            ICmpInst("%1", "sgt", I64_TYPE, x, zero),
            ContractInst("requires", Operand(var="%1", ty=I1_TYPE)),
            BinOpInst("%2", "add", I64_TYPE, x, one),
            ICmpInst("%3", "sgt", I64_TYPE, Operand(var="%2", ty=I64_TYPE), zero),
            ContractInst("prove", Operand(var="%3", ty=I1_TYPE)),
        ],
    )
    report = verify_module(mod)
    assert not report.ok
    assert report.failed_count == 1
    assert report.obligations[0].counterexample["arg0"] == (1 << 63) - 1


def test_guarded_add_no_overflow_proves() -> None:
    # requires(x >= 0 and x < 1000); y = x + 1; prove(y > 0) -> PROVEN!
    x = Operand(var="%0", ty=I64_TYPE)
    zero = Operand(const_int=0, ty=I64_TYPE)
    limit = Operand(const_int=1000, ty=I64_TYPE)
    one = Operand(const_int=1, ty=I64_TYPE)
    mod = _single_block_fn(
        "safe_add",
        [Param("%0", I64_TYPE)],
        [
            ICmpInst("%1", "sge", I64_TYPE, x, zero),
            ContractInst("requires", Operand(var="%1", ty=I1_TYPE)),
            ICmpInst("%2", "slt", I64_TYPE, x, limit),
            ContractInst("requires", Operand(var="%2", ty=I1_TYPE)),
            BinOpInst("%3", "add", I64_TYPE, x, one),
            ICmpInst("%4", "sgt", I64_TYPE, Operand(var="%3", ty=I64_TYPE), zero),
            ContractInst("prove", Operand(var="%4", ty=I1_TYPE)),
        ],
    )
    report = verify_module(mod)
    assert report.ok
    assert report.proven_count == 1
    # Uncalled function with `requires` must be surfaced in trust boundaries!
    assert len(report.entrypoint_preconditions) == 1
    assert report.entrypoint_preconditions[0].function == "safe_add"


def test_unknown_instruction_is_conservative() -> None:
    # `%1 = load i64 ...` modeled as UnknownInst -> cannot prove `%1 >= 0`!
    mod = _single_block_fn(
        "unk_load",
        [Param("%0", I64_TYPE)],
        [
            UnknownInst("%1", I64_TYPE, "%1 = load i64, ptr %p"),
            ICmpInst("%2", "sge", I64_TYPE, Operand(var="%1", ty=I64_TYPE), Operand(const_int=0)),
            ContractInst("prove", Operand(var="%2", ty=I1_TYPE)),
        ],
    )
    report = verify_module(mod)
    assert not report.ok
    assert report.failed_count == 1

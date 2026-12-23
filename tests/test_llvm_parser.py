"""Unit tests for the LLVM IR -> VIR parser."""

from __future__ import annotations

from mover.llvm_parser import parse_llvm_ir
from mover.vir import (
    BinOpInst,
    ContractInst,
    ExtractValueInst,
    ICmpInst,
    InsertValueInst,
    PhiInst,
    RetTerm,
)

SAMPLE_IR = r"""
source_filename = "sample.mojo"

define internal i64 @"sample::foo(::SIMD[DType.int, 1])"(i64 noundef %0) #0 !dbg !6 {
  %2 = icmp sge i64 %0, 0, !dbg !10
  call void @__mover_requires(i1 zeroext %2), !dbg !11
  call void @"__mover_axiom::caller aligned"(i1 zeroext %2), !dbg !12
  %3 = add nsw i64 %0, 1, !dbg !10
  %4 = icmp sge i64 %3, 0, !dbg !10
  call void @__mover_ensures(i1 zeroext %4), !dbg !10
  ret i64 %3, !dbg !10
}

define internal i64 @"sample::span_len"({ ptr, i64 } noundef %0) #0 !dbg !7 {
  %2 = extractvalue { ptr, i64 } %0, 1
  %3 = insertvalue { ptr, i64 } undef, i64 %2, 1
  br label %4
4:
  %5 = phi i64 [ %2, %1 ]
  ret i64 %5
}

!0 = !DIFile(filename: "/repo/sample.mojo", directory: "")
!1 = !DIFile(filename: "/repo/mojo/mover/contracts.mojo", directory: "")
!6 = distinct !DISubprogram(name: "foo", scope: !0, file: !0, line: 4)
!7 = distinct !DISubprogram(name: "span_len", scope: !0, file: !0, line: 12)
!8 = distinct !DISubprogram(name: "requires", scope: !1, file: !1, line: 20)
!10 = !DILocation(line: 5, column: 9, scope: !6)
!11 = !DILocation(line: 22, column: 5, scope: !8, inlinedAt: !10)
!12 = !DILocation(line: 7, column: 5, scope: !6)
"""


def test_parse_contracts_and_inlined_debug_loc() -> None:
    mod = parse_llvm_ir(SAMPLE_IR, target_source="/repo/sample.mojo")
    fn = mod.functions["sample::foo(::SIMD[DType.int, 1])"]
    assert fn.is_user_defined
    assert fn.display_name == "foo"
    assert len(fn.blocks) == 1
    insts = fn.blocks[0].instructions

    assert isinstance(insts[0], ICmpInst)
    assert isinstance(insts[1], ContractInst)
    assert insts[1].kind == "requires"
    # Debug location must unwind out of mover/contracts.mojo to /repo/sample.mojo:5:9!
    assert insts[1].loc is not None
    assert insts[1].loc.file == "/repo/sample.mojo"
    assert insts[1].loc.line == 5

    assert isinstance(insts[2], ContractInst)
    assert insts[2].kind == "axiom"
    assert insts[2].reason == "caller aligned"

    assert isinstance(insts[3], BinOpInst)
    assert insts[3].op == "add"
    assert isinstance(insts[5], ContractInst)
    assert insts[5].kind == "ensures"
    assert isinstance(fn.blocks[0].terminator, RetTerm)


def test_parse_extractvalue_insertvalue_and_phi() -> None:
    mod = parse_llvm_ir(SAMPLE_IR, target_source="/repo/sample.mojo")
    fn = mod.functions["sample::span_len"]
    assert len(fn.blocks) == 2
    b0 = fn.blocks[0]
    assert b0.label == "1"
    assert isinstance(b0.instructions[0], ExtractValueInst)
    assert b0.instructions[0].indices == (1,)
    assert isinstance(b0.instructions[1], InsertValueInst)
    assert b0.instructions[1].indices == (1,)

    b1 = fn.blocks[1]
    assert b1.label == "4"
    assert isinstance(b1.instructions[0], PhiInst)
    assert b1.instructions[0].incoming[0][1] == "1"


def test_parse_matches_user_function_across_stale_cached_difile_directory() -> None:
    # Mojo's incremental cache can emit an older directory path in `!DIFile` when
    # the same filename/module stem is compiled from a moved checkout or tempdir.
    mod = parse_llvm_ir(SAMPLE_IR, target_source="/other_checkout/sample.mojo")
    fn = mod.functions["sample::foo(::SIMD[DType.int, 1])"]
    assert fn.is_user_defined

"""Function-level incremental Z3 verification cache (Phase 5 F26).

Caches per-function Z3 + IEEE-754 abstract-interpretation verification outcomes
keyed by a content hash of:
- schema, mover, and Z3 versions
- verifier options (`timeout_ms`, `max_paths`, `collect_facts`)
- relative-line-normalized `VIRFunction` (including `is_gpu_kernel`)
- Mojo parameter names, shared-memory global alignments, and host `global_strings`
- transitive callee VIR digests + `ensures_verified` + `fp_ensures` + snippets

Soundness invariants:
- Any corrupt, truncated, unreadable, or schema/version-mismatched cache file
  fails closed (treated as a cache miss and overwritten on recomputation).
- Relative line offsets remap every `SourceLoc.line` and every `ProvenFunctionFacts`
  IR line on cache hit so adding comments or blank lines above a function hits
  cleanly with exact line numbers.
- Cache hits replay ALL `_verify_function` side effects: `obligations`
  (including `candidate_preconditions`), `axioms`, `called_functions`,
  `ensures_verified`, `fp_ensures`, and `proven_facts`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import struct
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import z3

from mover.fp_analysis import FPEnsuresSummary, FPSign, FPState
from mover.vir import (
    BinOpInst,
    BrTerm,
    CallInst,
    CandidatePrecondition,
    CandidatePreconditionCategory,
    CastInst,
    CondBrTerm,
    ContractInst,
    DivergentMarkInst,
    ExtractValueInst,
    FCmpInst,
    FPBinOpInst,
    FPContractInst,
    FPUnaryInst,
    GepInst,
    ICmpInst,
    InsertValueInst,
    Instruction,
    IntrinsicInst,
    ObligationKind,
    ObligationResult,
    ObligationStatus,
    Operand,
    PhiInst,
    PtrContractInst,
    RetTerm,
    SelectInst,
    SourceLoc,
    Terminator,
    UnknownInst,
    UnreachableTerm,
    VIRFunction,
    VIRType,
)

if TYPE_CHECKING:
    from mover.prover import AxiomRecord, ProvenFunctionFacts

CACHE_SCHEMA_VERSION = 1

_VALID_OB_KINDS = frozenset(
    {
        "prove",
        "ensures",
        "call_requires",
        "invariant_entry",
        "invariant_step",
        "loop_unsupported",
        "divergent_barrier",
    }
)
_VALID_OB_STATUSES = frozenset({"PROVEN", "FAILED", "UNKNOWN"})
_VALID_CAND_CATEGORIES = frozenset(
    {
        "bounds",
        "overflow",
        "alignment",
        "nonnull",
        "disjointness",
        "div_mod",
        "float",
        "callee_precondition",
        "bank_conflict",
        "loop",
    }
)
_VALID_CAND_CONFIDENCES = frozenset({"high", "medium", "low"})
_VALID_FP_SIGNS = frozenset({"any", "nonneg", "pos", "nonzero"})


def _mover_version() -> str:
    try:
        import mover

        return str(getattr(mover, "__version__", "0.1.0"))
    except Exception:
        return "0.1.0"


@dataclass
class CacheStats:
    """Per-run incremental Z3 cache hit/miss counters."""

    enabled: bool = False
    hits: int = 0
    misses: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "hits": self.hits,
            "misses": self.misses,
        }


@dataclass
class CachedFunctionResult:
    """Deserialized, line-remapped side effects of `_verify_function`."""

    obligations: list[ObligationResult]
    axioms: list[AxiomRecord]
    called_functions: list[str]
    ensures_verified: bool
    fp_ensures: FPEnsuresSummary | None
    proven_facts: ProvenFunctionFacts | None = None


class VerificationCache:
    """Disk-backed content-addressed Z3 function verification cache."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        base = cache_dir if cache_dir is not None else (Path.cwd() / ".mover-cache")
        self.cache_dir: Path = base
        self.root: Path = base / "z3_cache" / f"v{CACHE_SCHEMA_VERSION}"

    def entry_path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get_raw(self, key: str) -> dict[str, Any] | None:
        path = self.entry_path(key)
        if not path.is_file():
            return None
        try:
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, json.JSONDecodeError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        if data.get("schema_version") != CACHE_SCHEMA_VERSION:
            return None
        if data.get("mover_version") != _mover_version():
            return None
        if data.get("z3_version") != z3.get_version_string():
            return None
        if data.get("key") != key:
            return None
        return data

    def put_raw(self, key: str, payload: dict[str, Any]) -> None:
        path = self.entry_path(key)
        tmp_path: Path | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{key[:8]}_", suffix=".tmp", dir=str(path.parent)
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(serialized)
            except Exception:
                with contextlib.suppress(OSError):
                    os.close(fd)
                raise
            os.replace(tmp_path, path)
            tmp_path = None
        except OSError:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Canonical VIR & Summary Serialization (for deterministic cache keys)
# ---------------------------------------------------------------------------


def _ser_type(ty: VIRType) -> list[Any]:
    return [ty.kind, ty.bits, [_ser_type(f) for f in ty.fields], ty.raw, ty.vec_lanes]


def _ser_operand(op: Operand) -> list[Any]:
    # Encode floats via IEEE-754 big-endian double hex to preserve -0.0, NaN, Inf.
    f_hex = struct.pack("!d", float(op.const_float)).hex() if op.const_float is not None else None
    return [op.var, op.const_int, f_hex, _ser_type(op.ty)]


def compute_fn_file_bases(
    fn: VIRFunction,
    *,
    norm_loc: Callable[[SourceLoc | None], SourceLoc | None] | None = None,
) -> dict[str, int]:
    """Compute per-file anchor line numbers for relative-line cache normalization.

    Uses `fn.loc.line` for `fn`'s own file and the minimum observed instruction/terminator
    line for any other file inlined into `fn` (e.g., user `main()` inlined into Mojo's
    `_startup::__wrap_and_execute_main`).
    """
    bases: dict[str, int] = {}
    for blk in fn.blocks:
        for inst in blk.instructions:
            nloc = norm_loc(inst.loc) if norm_loc is not None else inst.loc
            if nloc is not None and nloc.line > 0:
                prev = bases.get(nloc.file)
                if prev is None or nloc.line < prev:
                    bases[nloc.file] = nloc.line
        if blk.terminator is not None:
            tloc = norm_loc(blk.terminator.loc) if norm_loc is not None else blk.terminator.loc
            if tloc is not None and tloc.line > 0:
                prev = bases.get(tloc.file)
                if prev is None or tloc.line < prev:
                    bases[tloc.file] = tloc.line
    fn_loc = norm_loc(fn.loc) if norm_loc is not None else fn.loc
    if fn_loc is not None and fn_loc.line > 0 and fn_loc.file not in bases:
        bases[fn_loc.file] = fn_loc.line
    return bases


def _ser_rel_loc(
    loc: SourceLoc | None,
    fn_loc: SourceLoc | None,
    norm_loc: Callable[[SourceLoc | None], SourceLoc | None] | None,
    file_bases: dict[str, int] | None = None,
) -> list[Any] | None:
    if loc is None:
        return None
    nloc = norm_loc(loc) if norm_loc is not None else loc
    if nloc is None:
        return None
    if file_bases is not None and nloc.file in file_bases:
        return ["file", nloc.file, nloc.line - file_bases[nloc.file], nloc.column]
    if fn_loc is not None and nloc.file == fn_loc.file:
        return ["self", nloc.line - fn_loc.line, nloc.column]
    return ["ext", nloc.file, nloc.line, nloc.column]


def _rel_ir(line: int, base: int) -> int:
    if line > 0 and base > 0:
        return line - base
    return line


def _ser_inst(
    inst: Instruction,
    fn_loc: SourceLoc | None,
    base_ir: int,
    norm_loc: Callable[[SourceLoc | None], SourceLoc | None] | None,
    file_bases: dict[str, int] | None = None,
) -> list[Any]:
    loc_s = _ser_rel_loc(inst.loc, fn_loc, norm_loc, file_bases)
    if isinstance(inst, PhiInst):
        return [
            "Phi",
            inst.dest,
            _ser_type(inst.ty),
            [[_ser_operand(op), lbl] for op, lbl in inst.incoming],
            loc_s,
        ]
    if isinstance(inst, BinOpInst):
        return [
            "BinOp",
            inst.dest,
            inst.op,
            _ser_type(inst.ty),
            _ser_operand(inst.lhs),
            _ser_operand(inst.rhs),
            loc_s,
            _rel_ir(inst.ir_line, base_ir),
        ]
    if isinstance(inst, ICmpInst):
        return [
            "ICmp",
            inst.dest,
            inst.pred,
            _ser_type(inst.ty),
            _ser_operand(inst.lhs),
            _ser_operand(inst.rhs),
            loc_s,
        ]
    if isinstance(inst, SelectInst):
        return [
            "Select",
            inst.dest,
            _ser_type(inst.ty),
            _ser_operand(inst.cond),
            _ser_operand(inst.true_val),
            _ser_operand(inst.false_val),
            loc_s,
            _rel_ir(inst.ir_line, base_ir),
        ]
    if isinstance(inst, CastInst):
        return [
            "Cast",
            inst.dest,
            inst.op,
            _ser_type(inst.src_ty),
            _ser_type(inst.dst_ty),
            _ser_operand(inst.val),
            loc_s,
            _rel_ir(inst.ir_line, base_ir),
        ]
    if isinstance(inst, ExtractValueInst):
        return [
            "ExtractValue",
            inst.dest,
            _ser_type(inst.ty),
            _ser_operand(inst.agg),
            list(inst.indices),
            loc_s,
        ]
    if isinstance(inst, InsertValueInst):
        return [
            "InsertValue",
            inst.dest,
            _ser_type(inst.agg_ty),
            _ser_operand(inst.agg),
            _ser_operand(inst.val),
            list(inst.indices),
            loc_s,
        ]
    if isinstance(inst, GepInst):
        return [
            "Gep",
            inst.dest,
            _ser_operand(inst.base),
            inst.elem_bytes,
            _ser_operand(inst.index),
            loc_s,
        ]
    if isinstance(inst, IntrinsicInst):
        return [
            "Intrinsic",
            inst.dest,
            inst.name,
            _ser_type(inst.ty),
            [_ser_operand(a) for a in inst.args],
            loc_s,
            _rel_ir(inst.ir_line, base_ir),
        ]
    if isinstance(inst, FPBinOpInst):
        return [
            "FPBinOp",
            inst.dest,
            inst.op,
            _ser_type(inst.ty),
            _ser_operand(inst.lhs),
            _ser_operand(inst.rhs),
            list(inst.fast_math_flags),
            loc_s,
            _rel_ir(inst.ir_line, base_ir),
        ]
    if isinstance(inst, FPUnaryInst):
        return [
            "FPUnary",
            inst.dest,
            inst.op,
            _ser_type(inst.ty),
            _ser_operand(inst.val),
            list(inst.fast_math_flags),
            loc_s,
            _rel_ir(inst.ir_line, base_ir),
        ]
    if isinstance(inst, FCmpInst):
        return [
            "FCmp",
            inst.dest,
            inst.pred,
            _ser_type(inst.ty),
            _ser_operand(inst.lhs),
            _ser_operand(inst.rhs),
            list(inst.fast_math_flags),
            loc_s,
            _rel_ir(inst.ir_line, base_ir),
        ]
    if isinstance(inst, FPContractInst):
        return [
            "FPContract",
            inst.kind,
            _ser_operand(inst.val),
            inst.is_ptr_elems,
            inst.ptr_elem_ty,
            inst.reason,
            loc_s,
            _rel_ir(inst.ir_line, base_ir),
        ]
    if isinstance(inst, PtrContractInst):
        return [
            "PtrContract",
            inst.kind,
            _ser_operand(inst.ptr_a),
            _ser_operand(inst.ptr_b) if inst.ptr_b is not None else None,
            _ser_operand(inst.len_a) if inst.len_a is not None else None,
            _ser_operand(inst.len_b) if inst.len_b is not None else None,
            inst.elem_bytes_a,
            inst.elem_bytes_b,
            inst.align,
            inst.access_bytes,
            inst.num_banks,
            inst.warp_size,
            inst.reason,
            loc_s,
            _rel_ir(inst.ir_line, base_ir),
            inst.emits_assume,
        ]
    if isinstance(inst, DivergentMarkInst):
        return [
            "DivergentMark",
            _ser_operand(inst.val),
            loc_s,
            _rel_ir(inst.ir_line, base_ir),
        ]
    if isinstance(inst, ContractInst):
        return [
            "Contract",
            inst.kind,
            _ser_operand(inst.cond),
            inst.reason,
            loc_s,
            _rel_ir(inst.ir_line, base_ir),
            inst.emits_assume,
        ]
    if isinstance(inst, CallInst):
        return [
            "Call",
            inst.dest,
            _ser_type(inst.ret_ty),
            inst.callee,
            [_ser_operand(a) for a in inst.args],
            loc_s,
        ]
    # UnknownInst
    assert isinstance(inst, UnknownInst)
    return [
        "Unknown",
        inst.dest,
        _ser_type(inst.ty),
        inst.raw,
        loc_s,
        _rel_ir(inst.ir_line, base_ir),
    ]


def _ser_term(
    term: Terminator | None,
    fn_loc: SourceLoc | None,
    base_ir: int,
    norm_loc: Callable[[SourceLoc | None], SourceLoc | None] | None,
    file_bases: dict[str, int] | None = None,
) -> list[Any] | None:
    if term is None:
        return None
    loc_s = _ser_rel_loc(term.loc, fn_loc, norm_loc, file_bases)
    if isinstance(term, BrTerm):
        return ["Br", term.target, loc_s, _rel_ir(term.ir_line, base_ir)]
    if isinstance(term, CondBrTerm):
        return [
            "CondBr",
            _ser_operand(term.cond),
            term.true_target,
            term.false_target,
            loc_s,
            _rel_ir(term.ir_line, base_ir),
        ]
    if isinstance(term, RetTerm):
        return ["Ret", _ser_operand(term.val) if term.val is not None else None, loc_s]
    assert isinstance(term, UnreachableTerm)
    return ["Unreachable", loc_s]


def serialize_vir_function(
    fn: VIRFunction,
    *,
    norm_loc: Callable[[SourceLoc | None], SourceLoc | None] | None = None,
) -> dict[str, Any]:
    """Serialize a `VIRFunction` canonically with relative IR and source lines."""
    fn_loc = norm_loc(fn.loc) if norm_loc is not None else fn.loc
    file_bases = compute_fn_file_bases(fn, norm_loc=norm_loc)
    base_ir = fn.ir_define_line
    ir_end_off = _rel_ir(fn.ir_end_line, base_ir)
    return {
        "name": fn.name,
        "display_name": fn.display_name,
        "is_user_defined": fn.is_user_defined,
        "is_gpu_kernel": fn.is_gpu_kernel,
        "has_loc": fn_loc is not None,
        "loc_file": fn_loc.file if fn_loc is not None else None,
        "loc_col": fn_loc.column if fn_loc is not None else 0,
        "ir_end_offset": ir_end_off,
        "params": [[p.name, _ser_type(p.ty)] for p in fn.params],
        "ret_ty": _ser_type(fn.ret_ty),
        "blocks": [
            [
                blk.label,
                [
                    _ser_inst(inst, fn_loc, base_ir, norm_loc, file_bases)
                    for inst in blk.instructions
                ],
                _ser_term(blk.terminator, fn_loc, base_ir, norm_loc, file_bases),
            ]
            for blk in fn.blocks
        ],
    }


def digest_vir_function(
    fn: VIRFunction,
    *,
    norm_loc: Callable[[SourceLoc | None], SourceLoc | None] | None = None,
) -> str:
    """Return SHA-256 hex digest of a normalized `VIRFunction`."""
    raw = json.dumps(
        serialize_vir_function(fn, norm_loc=norm_loc), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _require_bool(val: Any, field: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Expected bool for {field}, got {type(val).__name__}")
    return val


def serialize_fp_state(st: FPState) -> dict[str, Any]:
    return {"no_nan": st.no_nan, "no_inf": st.no_inf, "sign": st.sign}


def deserialize_fp_state(data: Any) -> FPState:
    if not isinstance(data, dict):
        raise ValueError("Invalid FPState payload")
    sign = data["sign"]
    if sign not in _VALID_FP_SIGNS:
        raise ValueError(f"Invalid FPState sign: {sign!r}")
    return FPState(
        no_nan=_require_bool(data["no_nan"], "FPState.no_nan"),
        no_inf=_require_bool(data["no_inf"], "FPState.no_inf"),
        sign=cast(FPSign, sign),
    )


def serialize_fp_ensures(fp_ens: FPEnsuresSummary | None) -> dict[str, Any] | None:
    if fp_ens is None:
        return None
    return {
        "return_val_state": serialize_fp_state(fp_ens.return_val_state),
        "return_ptr_state": serialize_fp_state(fp_ens.return_ptr_state),
        "return_ptr_ty": fp_ens.return_ptr_ty,
        "param_ptr_ensures": [
            [idx, serialize_fp_state(st), ty] for idx, st, ty in fp_ens.param_ptr_ensures
        ],
    }


def deserialize_fp_ensures(data: Any) -> FPEnsuresSummary | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("Invalid FPEnsuresSummary payload")
    param_ens: list[tuple[int, FPState, str | None]] = []
    for item in data["param_ptr_ensures"]:
        if not isinstance(item, list) or len(item) != 3:
            raise ValueError("Invalid param_ptr_ensures item")
        idx, st_d, ty = item
        if not isinstance(idx, int):
            raise ValueError("Invalid param_ptr_ensures index")
        if ty is not None and not isinstance(ty, str):
            raise ValueError("Invalid param_ptr_ensures ty")
        param_ens.append((idx, deserialize_fp_state(st_d), ty))
    ret_ty = data.get("return_ptr_ty")
    if ret_ty is not None and not isinstance(ret_ty, str):
        raise ValueError("Invalid return_ptr_ty")
    return FPEnsuresSummary(
        return_val_state=deserialize_fp_state(data["return_val_state"]),
        return_ptr_state=deserialize_fp_state(data["return_ptr_state"]),
        return_ptr_ty=ret_ty,
        param_ptr_ensures=tuple(param_ens),
    )


def compute_fn_cache_key(
    *,
    fn_vir: dict[str, Any],
    source_file: str,
    timeout_ms: int,
    max_paths: int,
    collect_facts: bool,
    mojo_param_names: list[str],
    smem_context: list[list[Any]],
    global_strings_context: list[list[str]],
    gpu_kernel_targets: list[str],
    callee_deps: list[dict[str, Any]],
) -> str:
    """Compute SHA-256 cache key for a single function verification."""
    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "key_revision": 2,
        "mover_version": _mover_version(),
        "z3_version": z3.get_version_string(),
        "options": {
            "timeout_ms": timeout_ms,
            "max_paths": max_paths,
            "collect_facts": collect_facts,
        },
        "source_file": source_file,
        "fn": fn_vir,
        "mojo_param_names": mojo_param_names,
        "smem_context": smem_context,
        "global_strings_context": global_strings_context,
        "gpu_kernel_targets": gpu_kernel_targets,
        "callee_deps": callee_deps,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Cache Entry Encoding & Decoding (with relative line remapping)
# ---------------------------------------------------------------------------


def _encode_loc(
    loc: SourceLoc | None,
    *,
    fn_loc: SourceLoc | None,
    callee_locs: dict[str, SourceLoc | None] | None = None,
    file_bases: dict[str, int] | None = None,
) -> dict[str, Any] | None:
    if loc is None:
        return None
    if callee_locs:
        same_file = [
            (c_name, c_loc)
            for c_name, c_loc in sorted(callee_locs.items())
            if c_loc is not None and c_loc.file == loc.file
        ]
        if same_file:
            enclosing = [(c_name, c_loc) for c_name, c_loc in same_file if c_loc.line <= loc.line]
            if enclosing:
                best_name, best_loc = max(enclosing, key=lambda item: (item[1].line, item[0]))
            else:
                best_name, best_loc = min(
                    same_file, key=lambda item: (abs(loc.line - item[1].line), item[0])
                )
            return {
                "kind": "callee",
                "fn": best_name,
                "dline": loc.line - best_loc.line,
                "col": loc.column,
            }
    if file_bases is not None and loc.file in file_bases:
        return {
            "kind": "file",
            "file": loc.file,
            "dline": loc.line - file_bases[loc.file],
            "col": loc.column,
        }
    if fn_loc is not None and loc.file == fn_loc.file:
        return {
            "kind": "self",
            "dline": loc.line - fn_loc.line,
            "col": loc.column,
        }
    return {"kind": "abs", "file": loc.file, "line": loc.line, "col": loc.column}


def _decode_loc(
    data: Any,
    *,
    fn_loc: SourceLoc | None,
    callee_locs: dict[str, SourceLoc | None] | None = None,
    file_bases: dict[str, int] | None = None,
) -> SourceLoc | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("Invalid encoded SourceLoc")
    kind = data.get("kind")
    if kind == "callee":
        c_name = data["fn"]
        dline = int(data["dline"])
        col = int(data["col"])
        if callee_locs and c_name in callee_locs:
            c_loc = callee_locs[c_name]
            if c_loc is not None:
                return SourceLoc(file=c_loc.file, line=c_loc.line + dline, column=col)
        if fn_loc is not None:
            return SourceLoc(file=fn_loc.file, line=fn_loc.line + dline, column=col)
        raise ValueError(f"Cannot remap callee loc for {c_name}")
    if kind == "self":
        if fn_loc is None:
            raise ValueError("Cannot remap self loc without fn_loc")
        return SourceLoc(
            file=fn_loc.file,
            line=fn_loc.line + int(data["dline"]),
            column=int(data["col"]),
        )
    if kind == "file":
        fpath = str(data["file"])
        if file_bases is None or fpath not in file_bases:
            raise ValueError(f"Cannot remap file loc for {fpath}")
        return SourceLoc(
            file=fpath,
            line=file_bases[fpath] + int(data["dline"]),
            column=int(data["col"]),
        )
    if kind == "abs":
        return SourceLoc(file=str(data["file"]), line=int(data["line"]), column=int(data["col"]))
    raise ValueError(f"Unknown encoded loc kind: {kind!r}")


def _encode_proven_facts(
    facts: ProvenFunctionFacts | None, *, base_ir: int
) -> dict[str, Any] | None:
    if facts is None:
        return None
    return {
        "linkage_name": facts.linkage_name,
        "display_name": facts.display_name,
        "ir_end_off": _rel_ir(facts.ir_end_line, base_ir),
        "is_pure_value_fn": facts.is_pure_value_fn,
        "param_ranges": {str(k): list(v) for k, v in sorted(facts.param_ranges.items())},
        "return_range": list(facts.return_range) if facts.return_range is not None else None,
        "param_align": {str(k): v for k, v in sorted(facts.param_align.items())},
        "param_nonnull": sorted(facts.param_nonnull),
        "param_noalias": sorted(facts.param_noalias),
        "mem_align_upgrades": {
            str(_rel_ir(ln, base_ir)): align
            for ln, align in sorted(facts.mem_align_upgrades.items())
        },
        "branch_folds": {
            str(_rel_ir(ln, base_ir)): val for ln, val in sorted(facts.branch_folds.items())
        },
        "div_rem_rewrites": {
            str(_rel_ir(ln, base_ir)): {
                "ir_line_off": _rel_ir(dr.ir_line, base_ir),
                "op": dr.op,
                "nonneg_operands": dr.nonneg_operands,
                "exact_div": dr.exact_div,
                "const_pow2_shift": dr.const_pow2_shift,
                "dynamic_pow2_divisor": dr.dynamic_pow2_divisor,
                "select_divisor_nonzero": dr.select_divisor_nonzero,
            }
            for ln, dr in sorted(facts.div_rem_rewrites.items())
        },
        "disjoint_slice_scopes": [
            {
                "marker_ir_line_off": _rel_ir(sc.marker_ir_line, base_ir),
                "is_function_entry": sc.is_function_entry,
                "lhs_lines_off": sorted(_rel_ir(ln, base_ir) for ln in sc.lhs_LoadStoreLines),
                "rhs_lines_off": sorted(_rel_ir(ln, base_ir) for ln in sc.rhs_LoadStoreLines),
            }
            for sc in facts.disjoint_slice_scopes
        ],
        "divergent_ir_lines_off": sorted(_rel_ir(ln, base_ir) for ln in facts.divergent_ir_lines),
        "loop_backedge_lines_off": sorted(_rel_ir(ln, base_ir) for ln in facts.loop_backedge_lines),
        "fp_fast_math_flags": {
            str(_rel_ir(ln, base_ir)): list(flags)
            for ln, flags in sorted(facts.fp_fast_math_flags.items())
        },
    }


def _abs_ir(off: int, base_ir: int) -> int:
    if base_ir > 0:
        return base_ir + off
    return off


def _decode_proven_facts(data: Any, *, base_ir: int) -> ProvenFunctionFacts | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("Invalid proven_facts payload")
    from mover.prover import DisjointSliceScopeFact, DivRemRewriteFact, ProvenFunctionFacts

    param_ranges: dict[int, tuple[int, int, int]] = {}
    for k, v in data["param_ranges"].items():
        if not isinstance(v, list) or len(v) != 3:
            raise ValueError("Invalid param_ranges entry")
        param_ranges[int(k)] = (int(v[0]), int(v[1]), int(v[2]))

    ret_range_raw = data.get("return_range")
    ret_range: tuple[int, int, int] | None = None
    if ret_range_raw is not None:
        if not isinstance(ret_range_raw, list) or len(ret_range_raw) != 3:
            raise ValueError("Invalid return_range")
        ret_range = (int(ret_range_raw[0]), int(ret_range_raw[1]), int(ret_range_raw[2]))

    div_rem: dict[int, DivRemRewriteFact] = {}
    for k, dr in data["div_rem_rewrites"].items():
        op = dr["op"]
        if op not in ("sdiv", "srem"):
            raise ValueError(f"Invalid div_rem op: {op!r}")
        ln = _abs_ir(int(k), base_ir)
        c_shift = dr.get("const_pow2_shift")
        div_rem[ln] = DivRemRewriteFact(
            ir_line=_abs_ir(int(dr["ir_line_off"]), base_ir),
            op=cast(Literal["sdiv", "srem"], op),
            nonneg_operands=_require_bool(
                dr["nonneg_operands"], "DivRemRewriteFact.nonneg_operands"
            ),
            exact_div=_require_bool(dr["exact_div"], "DivRemRewriteFact.exact_div"),
            const_pow2_shift=int(c_shift) if c_shift is not None else None,
            dynamic_pow2_divisor=_require_bool(
                dr["dynamic_pow2_divisor"], "DivRemRewriteFact.dynamic_pow2_divisor"
            ),
            select_divisor_nonzero=_require_bool(
                dr["select_divisor_nonzero"], "DivRemRewriteFact.select_divisor_nonzero"
            ),
        )

    scopes: list[DisjointSliceScopeFact] = []
    for sc in data["disjoint_slice_scopes"]:
        scopes.append(
            DisjointSliceScopeFact(
                marker_ir_line=_abs_ir(int(sc["marker_ir_line_off"]), base_ir),
                is_function_entry=_require_bool(
                    sc["is_function_entry"], "DisjointSliceScopeFact.is_function_entry"
                ),
                lhs_LoadStoreLines=frozenset(_abs_ir(int(x), base_ir) for x in sc["lhs_lines_off"]),
                rhs_LoadStoreLines=frozenset(_abs_ir(int(x), base_ir) for x in sc["rhs_lines_off"]),
            )
        )

    return ProvenFunctionFacts(
        linkage_name=str(data["linkage_name"]),
        display_name=str(data["display_name"]),
        ir_define_line=base_ir,
        ir_end_line=_abs_ir(int(data["ir_end_off"]), base_ir),
        is_pure_value_fn=_require_bool(
            data["is_pure_value_fn"], "ProvenFunctionFacts.is_pure_value_fn"
        ),
        param_ranges=param_ranges,
        return_range=ret_range,
        param_align={int(k): int(v) for k, v in data["param_align"].items()},
        param_nonnull={int(x) for x in data["param_nonnull"]},
        param_noalias=frozenset(int(x) for x in data["param_noalias"]),
        mem_align_upgrades={
            _abs_ir(int(k), base_ir): int(v) for k, v in data["mem_align_upgrades"].items()
        },
        branch_folds={
            _abs_ir(int(k), base_ir): _require_bool(v, "ProvenFunctionFacts.branch_folds")
            for k, v in data["branch_folds"].items()
        },
        div_rem_rewrites=div_rem,
        disjoint_slice_scopes=tuple(scopes),
        divergent_ir_lines={_abs_ir(int(x), base_ir) for x in data["divergent_ir_lines_off"]},
        loop_backedge_lines={_abs_ir(int(x), base_ir) for x in data["loop_backedge_lines_off"]},
        fp_fast_math_flags={
            _abs_ir(int(k), base_ir): tuple(str(fl) for fl in v)
            for k, v in data["fp_fast_math_flags"].items()
        },
    )


def encode_cached_function_result(
    *,
    key: str,
    fn_loc: SourceLoc | None,
    base_ir: int,
    callee_locs: dict[str, SourceLoc | None],
    file_bases: dict[str, int] | None = None,
    obligations: list[ObligationResult],
    axioms: list[AxiomRecord],
    called_functions: list[str],
    ensures_verified: bool,
    fp_ensures: FPEnsuresSummary | None,
    proven_facts: ProvenFunctionFacts | None,
) -> dict[str, Any]:
    """Encode `_verify_function` outputs into a JSON-serializable cache payload."""
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "mover_version": _mover_version(),
        "z3_version": z3.get_version_string(),
        "key": key,
        "obligations": [
            {
                "kind": ob.kind,
                "function": ob.function,
                "loc": _encode_loc(ob.loc, fn_loc=fn_loc, file_bases=file_bases),
                "status": ob.status,
                "detail": ob.detail,
                "counterexample": dict(ob.counterexample),
                "callee_loc": _encode_loc(
                    ob.callee_loc, fn_loc=fn_loc, callee_locs=callee_locs, file_bases=file_bases
                ),
                "callee_snippet": ob.callee_snippet,
                "unknown_reason": ob.unknown_reason,
                "hint": ob.hint,
                "candidate_preconditions": [
                    {
                        "contract_mojo": c.contract_mojo,
                        "contract_comment": c.contract_comment,
                        "category": c.category,
                        "confidence": c.confidence,
                        "rationale": c.rationale,
                    }
                    for c in ob.candidate_preconditions
                ],
            }
            for ob in obligations
        ],
        "axioms": [
            {
                "function": ax.function,
                "loc": _encode_loc(ax.loc, fn_loc=fn_loc, file_bases=file_bases),
                "reason": ax.reason,
            }
            for ax in axioms
        ],
        "called_functions": sorted(set(called_functions)),
        "ensures_verified": bool(ensures_verified),
        "fp_ensures": serialize_fp_ensures(fp_ensures),
        "proven_facts": _encode_proven_facts(proven_facts, base_ir=base_ir),
    }


def decode_cached_function_result(
    data: dict[str, Any],
    *,
    fn_loc: SourceLoc | None,
    base_ir: int,
    callee_locs: dict[str, SourceLoc | None],
    file_bases: dict[str, int] | None = None,
) -> CachedFunctionResult | None:
    """Decode and line-remap a cached payload, returning `None` on any corruption."""
    try:
        from mover.prover import AxiomRecord

        obs: list[ObligationResult] = []
        for raw_ob in data["obligations"]:
            kind = raw_ob["kind"]
            status = raw_ob["status"]
            if kind not in _VALID_OB_KINDS or status not in _VALID_OB_STATUSES:
                return None
            ce_raw = raw_ob.get("counterexample", {})
            if not isinstance(ce_raw, dict):
                return None
            ce = {str(k): int(v) for k, v in ce_raw.items()}
            cands: list[CandidatePrecondition] = []
            for raw_c in raw_ob.get("candidate_preconditions", []):
                cat = raw_c["category"]
                conf = raw_c["confidence"]
                if cat not in _VALID_CAND_CATEGORIES or conf not in _VALID_CAND_CONFIDENCES:
                    return None
                contract_mojo = str(raw_c["contract_mojo"])
                contract_comment = str(raw_c["contract_comment"])
                if "axiom" in contract_mojo.lower() or "axiom" in contract_comment.lower():
                    return None
                cands.append(
                    CandidatePrecondition(
                        contract_mojo=contract_mojo,
                        contract_comment=contract_comment,
                        category=cast(CandidatePreconditionCategory, cat),
                        confidence=cast(Literal["high", "medium", "low"], conf),
                        rationale=str(raw_c["rationale"]),
                    )
                )
            if status == "PROVEN" and cands:
                return None
            obs.append(
                ObligationResult(
                    kind=cast(ObligationKind, kind),
                    function=str(raw_ob["function"]),
                    loc=_decode_loc(raw_ob.get("loc"), fn_loc=fn_loc, file_bases=file_bases),
                    status=cast(ObligationStatus, status),
                    detail=str(raw_ob["detail"]),
                    counterexample=ce,
                    callee_loc=_decode_loc(
                        raw_ob.get("callee_loc"),
                        fn_loc=fn_loc,
                        callee_locs=callee_locs,
                        file_bases=file_bases,
                    ),
                    callee_snippet=(
                        str(raw_ob["callee_snippet"])
                        if raw_ob.get("callee_snippet") is not None
                        else None
                    ),
                    unknown_reason=(
                        str(raw_ob["unknown_reason"])
                        if raw_ob.get("unknown_reason") is not None
                        else None
                    ),
                    hint=str(raw_ob["hint"]) if raw_ob.get("hint") is not None else None,
                    candidate_preconditions=tuple(cands),
                )
            )

        axioms: list[AxiomRecord] = []
        for raw_ax in data["axioms"]:
            axioms.append(
                AxiomRecord(
                    function=str(raw_ax["function"]),
                    loc=_decode_loc(raw_ax.get("loc"), fn_loc=fn_loc, file_bases=file_bases),
                    reason=str(raw_ax["reason"]),
                )
            )

        called_raw = data["called_functions"]
        if not isinstance(called_raw, list):
            return None
        called_functions = [str(c) for c in called_raw]
        ensures_verified = _require_bool(data["ensures_verified"], "ensures_verified")
        fp_ensures = deserialize_fp_ensures(data.get("fp_ensures"))
        proven_facts = _decode_proven_facts(data.get("proven_facts"), base_ir=base_ir)
        return CachedFunctionResult(
            obligations=obs,
            axioms=axioms,
            called_functions=called_functions,
            ensures_verified=ensures_verified,
            fp_ensures=fp_ensures,
            proven_facts=proven_facts,
        )
    except (KeyError, TypeError, ValueError):
        return None

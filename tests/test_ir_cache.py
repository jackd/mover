"""Unit and soundness tests for the content-addressed LLVM IR emit cache."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from mover.pipeline import (
    _compute_ir_cache_key,
    default_mojo_include_dir,
    emit_verify_llvm,
    find_mojo_binary,
    verify_file,
)


def _write_simple_mojo(path: Path, *, rhs: int = 1) -> None:
    path.write_text(
        f"""from mover import requires, prove

def add_pos(x: Int) -> Int:
    requires(x >= 0)
    var y = x + {rhs}
    prove(y >= {rhs})
    return y
""",
        encoding="utf-8",
    )


def test_ir_cache_miss_then_hit_skips_mojo_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "sample.mojo"
    cache_dir = tmp_path / "cache"
    _write_simple_mojo(src, rhs=1)

    real_run = subprocess.run
    mojo_calls = 0

    def spy_run(*args, **kwargs):
        nonlocal mojo_calls
        cmd = args[0] if args else kwargs.get("args", [])
        if cmd and "mojo" in str(cmd[0]) and "--emit" in cmd:
            mojo_calls += 1
        return real_run(*args, **kwargs)

    monkeypatch.setattr("mover.pipeline.subprocess.run", spy_run)

    ll1 = emit_verify_llvm(src, cache_dir=cache_dir, use_cache=True)
    assert ll1.is_file()
    assert mojo_calls == 1

    ll2 = emit_verify_llvm(src, cache_dir=cache_dir, use_cache=True)
    assert ll2 == ll1
    assert mojo_calls == 1

    # Editing source must invalidate the IR cache and re-invoke mojo.
    _write_simple_mojo(src, rhs=2)
    ll3 = emit_verify_llvm(src, cache_dir=cache_dir, use_cache=True)
    assert ll3.is_file()
    assert ll3 != ll1
    assert mojo_calls == 2


def test_ir_cache_sibling_import_invalidation_and_relative_import_fail_closed(
    tmp_path: Path,
) -> None:
    mojo = find_mojo_binary()
    inc_dirs = [default_mojo_include_dir()]

    helper = tmp_path / "my_helper.mojo"
    helper.write_text("def k() -> Int:\n    return 1\n", encoding="utf-8")
    main_file = tmp_path / "main.mojo"
    main_file.write_text(
        "from my_helper import k\ndef f() -> Int:\n    return k()\n", encoding="utf-8"
    )

    k1 = _compute_ir_cache_key(
        main_file.resolve(), mojo=mojo, inc_dirs=inc_dirs, target_accelerator=None
    )
    assert k1 is not None

    # Mutating sibling module must change the cache key.
    helper.write_text("def k() -> Int:\n    return 2\n", encoding="utf-8")
    k2 = _compute_ir_cache_key(
        main_file.resolve(), mojo=mojo, inc_dirs=inc_dirs, target_accelerator=None
    )
    assert k2 is not None
    assert k2 != k1

    # Relative imports must fail closed (bypass cache).
    rel_file = tmp_path / "rel.mojo"
    rel_file.write_text("from .my_helper import k\n", encoding="utf-8")
    assert (
        _compute_ir_cache_key(
            rel_file.resolve(), mojo=mojo, inc_dirs=inc_dirs, target_accelerator=None
        )
        is None
    )


def test_ir_cache_corrupt_entry_recovers_fail_closed(tmp_path: Path) -> None:
    src = tmp_path / "corrupt_test.mojo"
    cache_dir = tmp_path / "cache"
    _write_simple_mojo(src, rhs=3)

    ll1 = emit_verify_llvm(src, cache_dir=cache_dir, use_cache=True)
    entry_dir = ll1.parent
    manifest_path = entry_dir / "manifest.json"
    assert manifest_path.is_file()

    # Corrupt the cached .ll file so SHA-256 verification fails.
    ll1.write_text("; corrupted IR\n", encoding="utf-8")
    ll2 = emit_verify_llvm(src, cache_dir=cache_dir, use_cache=True)
    assert ll2.is_file()
    assert "; corrupted IR" not in ll2.read_text(encoding="utf-8")

    # Corrupt manifest.json as well.
    manifest_path.write_text("{not valid json", encoding="utf-8")
    ll3 = emit_verify_llvm(src, cache_dir=cache_dir, use_cache=True)
    assert ll3.is_file()
    data = json.loads((ll3.parent / "manifest.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == 1


def test_ir_cache_no_cache_bypasses_ir_cache_dir(tmp_path: Path) -> None:
    src = tmp_path / "nocache.mojo"
    cache_dir = tmp_path / "cache"
    _write_simple_mojo(src, rhs=4)

    rep = verify_file(src, cache_dir=cache_dir, use_cache=False)
    assert rep.ok
    assert not (cache_dir / "ir_cache").exists()
    assert not (cache_dir / "z3_cache").exists()


def test_ir_cache_gpu_sidecar_hit_and_corrupt_sidecar_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mover.pipeline import _sidecar_ll_paths

    gpu_src = (
        Path(__file__).resolve().parents[1] / "benchmarks" / "max_kernels" / "max_gpu_rmsnorm.mojo"
    )
    if not gpu_src.is_file():
        pytest.skip("max_gpu_rmsnorm.mojo fixture not present")

    cache_dir = tmp_path / "gpu_cache"
    real_run = subprocess.run
    mojo_calls = 0

    def spy_run(*args, **kwargs):
        nonlocal mojo_calls
        cmd = args[0] if args else kwargs.get("args", [])
        if cmd and "mojo" in str(cmd[0]) and "--emit" in cmd:
            mojo_calls += 1
        return real_run(*args, **kwargs)

    monkeypatch.setattr("mover.pipeline.subprocess.run", spy_run)

    ll1 = emit_verify_llvm(gpu_src, cache_dir=cache_dir, target_accelerator="sm_80", use_cache=True)
    sidecars1 = _sidecar_ll_paths(ll1)
    assert len(sidecars1) >= 1
    assert mojo_calls == 1

    ll2 = emit_verify_llvm(gpu_src, cache_dir=cache_dir, target_accelerator="sm_80", use_cache=True)
    assert ll2 == ll1
    assert _sidecar_ll_paths(ll2) == sidecars1
    assert mojo_calls == 1

    # Corrupting a GPU sidecar must fail closed and re-emit cleanly.
    sidecars1[0].write_text("; corrupted sidecar\n", encoding="utf-8")
    ll3 = emit_verify_llvm(gpu_src, cache_dir=cache_dir, target_accelerator="sm_80", use_cache=True)
    assert mojo_calls == 2
    sidecars3 = _sidecar_ll_paths(ll3)
    assert len(sidecars3) == len(sidecars1)
    assert "; corrupted sidecar" not in sidecars3[0].read_text(encoding="utf-8")


def test_ir_cache_transitive_local_import_invalidation(tmp_path: Path) -> None:
    """Soundness: mutating depth-2+ local import `c.mojo` (`a -> b -> c`) must invalidate
    `a.mojo`'s cached verification IR so broken transitive `@always_inline` helpers are caught.
    """
    cache_dir = tmp_path / "cache"
    mod_c = tmp_path / "mod_c.mojo"
    mod_b = tmp_path / "mod_b.mojo"
    mod_a = tmp_path / "mod_a.mojo"

    mod_c.write_text("@always_inline\ndef leaf_val() -> Int:\n    return 16\n", encoding="utf-8")
    mod_b.write_text(
        "from mod_c import leaf_val\n"
        "@always_inline\ndef mid_val() -> Int:\n    return leaf_val()\n",
        encoding="utf-8",
    )
    mod_a.write_text(
        "from mover import prove\nfrom mod_b import mid_val\n"
        "def main():\n    prove(mid_val() == 16)\n",
        encoding="utf-8",
    )

    rep1 = verify_file(mod_a, cache_dir=cache_dir, use_cache=True)
    assert rep1.ok, rep1.format_text()

    # Mutate transitive dependency `mod_c.mojo` without touching `mod_a.mojo` or `mod_b.mojo`.
    mod_c.write_text("@always_inline\ndef leaf_val() -> Int:\n    return 0\n", encoding="utf-8")

    rep2 = verify_file(mod_a, cache_dir=cache_dir, use_cache=True)
    assert not rep2.ok, "Expected stale IR cache invalidation when transitive import mod_c changed"
    assert rep2.failed_count == 1

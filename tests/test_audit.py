"""Unit and integration tests for F28: Repo-Wide `mover audit`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mover.audit import audit_directory, discover_mojo_files
from mover.cli import main as cli_main

EXPECTED_AUDIT_TOP_KEYS = {
    "root",
    "ok",
    "files_scanned",
    "files_passed",
    "files_failed",
    "files_errored",
    "functions_checked",
    "obligations",
    "axioms_total",
    "entrypoint_preconditions_total",
    "warnings_total",
    "cache",
    "files",
    "axioms_by_file",
    "top_suggestions",
}


def test_discover_mojo_files_skips_ignored_dirs_and_desugared(tmp_path: Path) -> None:
    (tmp_path / "a.mojo").write_text("def a(): pass\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.mojo").write_text("def b(): pass\n", encoding="utf-8")
    (tmp_path / "foo.desugared.mojo").write_text("def x(): pass\n", encoding="utf-8")

    for skip_dir in (".git", ".venv", "venv", ".mover-cache", "tmp", "bazel-out", ".agents"):
        d = tmp_path / skip_dir
        d.mkdir()
        (d / "ignored.mojo").write_text("def ignored(): pass\n", encoding="utf-8")

    found = discover_mojo_files(tmp_path)
    rels = [p.relative_to(tmp_path).as_posix() for p in found]
    assert rels == ["a.mojo", "sub/b.mojo"]

    # Single-file discovery
    assert discover_mojo_files(tmp_path / "a.mojo") == [(tmp_path / "a.mojo").resolve()]
    assert discover_mojo_files(tmp_path / "foo.desugared.mojo") == []


def test_discover_mojo_files_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_mojo_files(tmp_path / "does_not_exist")


def test_audit_mixed_pure_mojo_and_comments_auto_detect_and_read_only(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pure.mojo").write_text(
        """from mover import prove, requires

@export
def pure_fn(n: Int) -> Int:
    requires(n >= 0 and n <= 100)
    prove(n + 1 > 0)
    return n + 1
""",
        encoding="utf-8",
    )
    (repo / "commented.mojo").write_text(
        """@export
def commented_fn(n: Int) -> Int:
    # @requires(n >= 0 and n <= 100)
    # @prove(n + 1 > 0)
    return n + 1
""",
        encoding="utf-8",
    )

    before_snapshot = sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*"))

    report = audit_directory(repo, cache_dir=tmp_path / "cache", use_cache=True)
    assert report.ok is True
    assert report.files_scanned == 2
    assert report.files_passed == 2
    assert report.files_failed == 0
    assert report.files_errored == 0

    data = report.to_dict()
    assert set(data.keys()) == EXPECTED_AUDIT_TOP_KEYS
    by_path = {f["path"]: f for f in data["files"]}
    assert by_path["pure.mojo"]["comments_desugared"] is False
    assert by_path["commented.mojo"]["comments_desugared"] is True

    # Strictly read-only on target repo!
    after_snapshot = sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*"))
    assert after_snapshot == before_snapshot


def test_audit_policy_forbid_axioms_and_no_auto_comments_deny_warnings(tmp_path: Path) -> None:
    repo = tmp_path / "repo_policy"
    repo.mkdir()
    (repo / "with_axiom.mojo").write_text(
        """from mover import axiom, prove

@export
def ax_fn(n: Int) -> Int:
    axiom["external host guarantee"](n > 0)
    prove(n > 0)
    return n
""",
        encoding="utf-8",
    )
    (repo / "with_comments.mojo").write_text(
        """@export
def c_fn(n: Int) -> Int:
    # @requires(n >= 0)
    # @prove(n >= 0)
    return n
""",
        encoding="utf-8",
    )

    r_ax = audit_directory(
        repo,
        forbid_axioms=True,
        include_suggest=False,
        use_cache=False,
    )
    assert not r_ax.ok
    assert r_ax.axioms_total >= 1
    assert "with_axiom.mojo" in r_ax.axioms_by_file

    r_warn = audit_directory(
        repo,
        comments_mode="off",
        deny_warnings=True,
        include_suggest=False,
        use_cache=False,
    )
    assert not r_warn.ok
    assert r_warn.warnings_total >= 1


def test_audit_compile_error_isolation(tmp_path: Path) -> None:
    repo = tmp_path / "repo_err"
    repo.mkdir()
    (repo / "good.mojo").write_text(
        """from mover import prove, requires

@export
def good_fn(n: Int) -> Int:
    requires(n >= 0)
    prove(n >= 0)
    return n
""",
        encoding="utf-8",
    )
    (repo / "broken.mojo").write_text("def broken( -> ???:\n", encoding="utf-8")

    report = audit_directory(repo, include_suggest=False, use_cache=False)
    assert not report.ok
    assert report.files_scanned == 2
    assert report.files_passed == 1
    assert report.files_errored == 1
    by_path = {f.path: f for f in report.files}
    assert by_path["good.mojo"].status == "passed"
    assert by_path["broken.mojo"].status == "error"
    assert by_path["broken.mojo"].error is not None


def test_audit_top_no_suggest_and_format_text(tmp_path: Path) -> None:
    repo = tmp_path / "repo_sug"
    repo.mkdir()
    (repo / "div_mod.mojo").write_text(
        """@export
def div_pair(a: Int, b: Int) -> Int:
    return (a // 4) + (b // 8)
""",
        encoding="utf-8",
    )

    r_top1 = audit_directory(repo, top=1, include_suggest=True, use_cache=False)
    assert r_top1.ok
    assert len(r_top1.top_suggestions) <= 1
    txt = r_top1.format_text()
    assert "mover audit:" in txt
    assert "Audit result: PASS" in txt

    r_nosug = audit_directory(repo, include_suggest=False, use_cache=False)
    assert r_nosug.ok
    assert r_nosug.top_suggestions == []


def test_audit_shared_z3_cache_hits_on_repeat_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo_cache"
    repo.mkdir()
    (repo / "k.mojo").write_text(
        """@export
def inc(n: Int) -> Int:
    # @requires(n >= 0 and n <= 100)
    # @prove(n + 1 > 0)
    return n + 1
""",
        encoding="utf-8",
    )
    cdir = tmp_path / "shared_cache"

    rc1 = cli_main(["audit", str(repo), "--cache-dir", str(cdir), "--json"])
    assert rc1 == 0
    d1 = json.loads(capsys.readouterr().out)
    assert d1["cache"]["enabled"] is True
    assert d1["cache"]["misses"] >= 1 and d1["cache"]["hits"] == 0

    rc2 = cli_main(["audit", str(repo), "--cache-dir", str(cdir), "--json"])
    assert rc2 == 0
    d2 = json.loads(capsys.readouterr().out)
    assert d2["cache"]["enabled"] is True
    assert d2["cache"]["hits"] >= 1 and d2["cache"]["misses"] == 0

    rc3 = cli_main(["audit", str(repo), "--no-cache", "--json"])
    assert rc3 == 0
    d3 = json.loads(capsys.readouterr().out)
    assert d3["cache"]["enabled"] is False
    assert d3["cache"]["hits"] == 0 and d3["cache"]["misses"] == 0


def test_audit_cli_missing_path_exits_2_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli_main(["audit", str(tmp_path / "missing_dir"), "--json"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["passed"] is False
    assert payload["error"]["type"] == "FileNotFoundError"


def test_audit_empty_directory_fails_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "empty_repo"
    empty.mkdir()
    rc = cli_main(["audit", str(empty), "--json"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["files_scanned"] == 0

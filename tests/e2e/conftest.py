"""Opaque-box E2E harness, session cache, and pytest stats hook for `tests/e2e/`.

STRICT OPAQUE-BOX INVARIANT:
This file and all modules under `tests/e2e/` import ZERO modules from `mover` or
`src/mover/*`. All interactions with `mover` happen exclusively via subprocess CLI
execution, exit codes, stdout/stderr, `--json` payloads, and emitted binary/IR
artifacts.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import pytest

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
TESTS_DIR: Path = Path(__file__).resolve().parents[1]
E2E_DIR: Path = Path(__file__).resolve().parent
FIXTURES_DIR: Path = E2E_DIR / "fixtures"
REPO_TMP_DIR: Path = REPO_ROOT / "tmp"
REPO_TMP_DIR.mkdir(parents=True, exist_ok=True)

if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

_SESSION_TMP_DIR: Path | None = None
_CREATED_SESSION_DIRS: list[Path] = []


def _cleanup_created_session_dirs() -> None:
    global _SESSION_TMP_DIR
    while _CREATED_SESSION_DIRS:
        d = _CREATED_SESSION_DIRS.pop()
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
    if _SESSION_TMP_DIR is not None and _SESSION_TMP_DIR.exists():
        shutil.rmtree(_SESSION_TMP_DIR, ignore_errors=True)
    _SESSION_TMP_DIR = None


atexit.register(_cleanup_created_session_dirs)


def _ensure_session_tmp_dir() -> Path:
    global _SESSION_TMP_DIR
    hook_mod = sys.modules.get("conftest")
    if hook_mod is not None and hook_mod is not sys.modules.get(__name__):
        existing = getattr(hook_mod, "_SESSION_TMP_DIR", None)
        if isinstance(existing, Path) and existing.exists():
            _SESSION_TMP_DIR = existing
            return existing
    if _SESSION_TMP_DIR is None or not _SESSION_TMP_DIR.exists():
        REPO_TMP_DIR.mkdir(parents=True, exist_ok=True)
        raw = tempfile.mkdtemp(prefix="e2e_session_", dir=str(REPO_TMP_DIR))
        os.chmod(raw, 0o700)
        _SESSION_TMP_DIR = Path(raw)
        _CREATED_SESSION_DIRS.append(_SESSION_TMP_DIR)
    return _SESSION_TMP_DIR


def pytest_sessionstart(session: pytest.Session) -> None:
    _ = session
    _ensure_session_tmp_dir()


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    _ = (session, exitstatus)
    _cleanup_created_session_dirs()


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter,
    exitstatus: int,
    config: pytest.Config,
) -> None:
    _ = config
    stats_path = os.environ.get("MOVER_E2E_STATS_FILE")
    if not stats_path:
        return
    stats = terminalreporter.stats
    passed = len(stats.get("passed", []))
    failed = len(stats.get("failed", []))
    error = len(stats.get("error", []))
    skipped = len(stats.get("skipped", []))
    xfailed = len(stats.get("xfailed", []))
    xpassed = len(stats.get("xpassed", []))
    session = terminalreporter._session
    collected = len(session.items) if (session is not None and session.items) else 0
    if collected == 0:
        num_collected = getattr(terminalreporter, "_numcollected", 0)
        collected = (
            int(num_collected)
            if num_collected
            else (passed + failed + error + skipped + xfailed + xpassed)
        )
    payload = {
        "exitstatus": int(exitstatus),
        "collected": collected,
        "passed": passed,
        "failed": failed,
        "error": error,
        "skipped": skipped,
        "xfailed": xfailed,
        "xpassed": xpassed,
    }
    Path(stats_path).write_text(json.dumps(payload), encoding="utf-8")


@dataclass(frozen=True)
class MoverCliResult:
    """Captured result of an opaque-box `mover` CLI subprocess invocation."""

    args: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    elapsed_s: float

    def json(self) -> dict[str, Any]:
        try:
            parsed = json.loads(self.stdout)
        except json.JSONDecodeError as exc:
            raise AssertionError(
                f"Expected valid JSON on stdout from mover {self.args!r} "
                f"(rc={self.returncode}): {exc}\n"
                f"--- STDOUT ---\n{self.stdout}\n"
                f"--- STDERR ---\n{self.stderr}"
            ) from exc
        if not isinstance(parsed, dict):
            raise AssertionError(
                f"Expected JSON object on stdout from mover {self.args!r}, "
                f"got {type(parsed).__name__}"
            )
        return parsed

    def obligations_for(self, fn_name: str) -> list[dict[str, Any]]:
        obligations = self.json().get("obligations", [])
        exact = [ob for ob in obligations if ob.get("function") == fn_name]
        if exact:
            return exact
        return [ob for ob in obligations if fn_name in str(ob.get("function", ""))]

    def diff_row_for(self, fn_name: str) -> dict[str, Any]:
        rows = self.json().get("codegen_diff", [])
        for row in rows:
            if row.get("function") == fn_name or row.get("display_name") == fn_name:
                return row
        for row in rows:
            if fn_name in str(row.get("function", "")) or fn_name in str(
                row.get("display_name", "")
            ):
                return row
        available = [row.get("function") for row in rows]
        raise AssertionError(f"Function {fn_name!r} not found in codegen_diff rows: {available!r}")


class RunMoverFn(Protocol):
    def __call__(
        self,
        *args: str | Path,
        use_console_script: bool = False,
        python_exe: str | Path | None = None,
        cwd: Path | None = None,
        env_overrides: dict[str, str] | None = None,
        timeout: float = 180.0,
    ) -> MoverCliResult: ...


class CachedMoverFn(Protocol):
    def __call__(
        self,
        *args: str | Path,
        use_console_script: bool = False,
        timeout: float = 180.0,
    ) -> MoverCliResult: ...


class CachedArtifactFn(Protocol):
    def __call__(
        self,
        subcommand: Literal["lower", "build"],
        source: Path,
        *,
        emit: str,
        extra_args: Sequence[str] = (),
        suffix: str = "",
    ) -> tuple[MoverCliResult, Path]: ...


def build_isolated_env(env_overrides: dict[str, str] | None = None) -> dict[str, str]:
    """Construct a subprocess environment strictly isolated inside `REPO_TMP_DIR`."""
    env = dict(os.environ)
    env["TMPDIR"] = str(REPO_TMP_DIR)
    venv_bin = str(Path(sys.prefix) / "bin")
    current_path = env.get("PATH", "")
    path_parts = [p for p in current_path.split(os.pathsep) if p]
    if venv_bin not in path_parts:
        env["PATH"] = os.pathsep.join([venv_bin, *path_parts])
    if env_overrides:
        env.update(env_overrides)
    return env


@pytest.fixture(scope="session")
def e2e_session_dir() -> Path:
    return _ensure_session_tmp_dir()


@pytest.fixture(scope="session")
def run_mover(e2e_session_dir: Path) -> RunMoverFn:
    def _run(
        *args: str | Path,
        use_console_script: bool = False,
        python_exe: str | Path | None = None,
        cwd: Path | None = None,
        env_overrides: dict[str, str] | None = None,
        timeout: float = 180.0,
    ) -> MoverCliResult:
        str_args = tuple(str(a) for a in args)
        if use_console_script:
            mover_bin = Path(sys.prefix) / "bin" / "mover"
            cmd = [str(mover_bin), *str_args]
        else:
            exe = str(python_exe) if python_exe is not None else sys.executable
            cmd = [exe, "-m", "mover.cli", *str_args]

        env = build_isolated_env(env_overrides)
        run_cwd = cwd if cwd is not None else e2e_session_dir
        t0 = time.monotonic()
        proc = subprocess.run(
            cmd,
            cwd=str(run_cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        elapsed = time.monotonic() - t0
        return MoverCliResult(
            args=str_args,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            elapsed_s=elapsed,
        )

    return _run


@pytest.fixture(scope="session")
def cached_mover(run_mover: RunMoverFn) -> CachedMoverFn:
    cache: dict[tuple[tuple[str, ...], bool], MoverCliResult] = {}

    def _cached(
        *args: str | Path,
        use_console_script: bool = False,
        timeout: float = 180.0,
    ) -> MoverCliResult:
        norm_args: list[str] = []
        for a in args:
            if isinstance(a, Path):
                norm_args.append(str(a.resolve()))
            else:
                norm_args.append(str(a))
        if "-o" in norm_args or "--output" in norm_args:
            raise ValueError(
                "cached_mover is only for read-only CLI invocations; use cached_artifact for -o"
            )
        key = (tuple(norm_args), use_console_script)
        if key not in cache:
            cache[key] = run_mover(
                *norm_args, use_console_script=use_console_script, timeout=timeout
            )
        return cache[key]

    return _cached


@pytest.fixture(scope="session")
def cached_artifact(
    run_mover: RunMoverFn,
    e2e_session_dir: Path,
) -> CachedArtifactFn:
    cache: dict[tuple[str, str, str, tuple[str, ...], str], tuple[MoverCliResult, Path]] = {}

    def _cached_art(
        subcommand: Literal["lower", "build"],
        source: Path,
        *,
        emit: str,
        extra_args: Sequence[str] = (),
        suffix: str = "",
    ) -> tuple[MoverCliResult, Path]:
        resolved = str(source.resolve())
        extra_tuple = tuple(str(x) for x in extra_args)
        key = (subcommand, resolved, emit, extra_tuple, suffix)
        if key not in cache:
            digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:12]
            out_dir = e2e_session_dir / f"art_{digest}"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{source.stem}{suffix}"
            res = run_mover(
                subcommand,
                resolved,
                "--emit",
                emit,
                "-o",
                str(out_path),
                *extra_tuple,
            )
            cache[key] = (res, out_path)
        return cache[key]

    return _cached_art


def run_mojo_build(
    *args: str | Path,
    cwd: Path | None = None,
    timeout: float = 180.0,
) -> subprocess.CompletedProcess[str]:
    """Run stock `mojo build` inside the repo-isolated temp directory."""
    mojo_bin = Path(sys.prefix) / "bin" / "mojo"
    cmd = [str(mojo_bin), "build", *(str(a) for a in args)]
    run_cwd = cwd if cwd is not None else _ensure_session_tmp_dir()
    return subprocess.run(
        cmd,
        cwd=str(run_cwd),
        env=build_isolated_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def run_native_binary(
    exe_path: Path,
    *args: str,
    cwd: Path | None = None,
    timeout: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    """Execute a compiled native binary inside the repo-isolated temp directory."""
    run_cwd = cwd if cwd is not None else _ensure_session_tmp_dir()
    return subprocess.run(
        [str(exe_path), *args],
        cwd=str(run_cwd),
        env=build_isolated_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def get_lower_stats(payload: dict[str, Any]) -> dict[str, Any]:
    """Return lowering stats dict from `mover lower --json` (`lowering_stats` or `stats`)
    or `mover diff --lower --json` (`lower_stats`).
    """
    stats = (
        payload.get("lowering_stats")
        if isinstance(payload.get("lowering_stats"), dict)
        else payload.get("stats")
        if isinstance(payload.get("stats"), dict)
        else payload.get("lower_stats")
        if isinstance(payload.get("lower_stats"), dict)
        else None
    )
    assert isinstance(stats, dict), (
        f"Expected top-level 'lowering_stats', 'stats', or 'lower_stats' dict in payload, "
        f"got keys: {sorted(payload.keys())}"
    )
    return stats


def find_max_kernel_file(fn_name: str) -> Path:
    """Scan `benchmarks/max_kernels/*.mojo` for a kernel function definition `fn_name`."""
    max_dir = REPO_ROOT / "benchmarks" / "max_kernels"
    pattern = re.compile(rf"^\s*(?:def|fn)\s+{re.escape(fn_name)}\b", re.MULTILINE)
    for mojo_file in sorted(max_dir.glob("*.mojo")):
        text = mojo_file.read_text(encoding="utf-8")
        if pattern.search(text):
            return mojo_file
    raise AssertionError(
        f"Expected upstream MAX kernel {fn_name!r} in benchmarks/max_kernels/*.mojo"
    )


def max_kernel_gpu_args(kfile: Path) -> tuple[str, ...]:
    """Return `('--target-accelerator', 'sm_80')` when `kfile` uses `max.gpu` / `DeviceContext`."""
    text = kfile.read_text(encoding="utf-8")
    if "max.gpu" in text or "DeviceContext" in text:
        return ("--target-accelerator", "sm_80")
    return ()


def assert_zero_axiom_max_swiglu_report(data: dict[str, Any]) -> bool:
    """Validate `max_swiglu_fused` zero-axiom & proven `disjoint_slices` invariants.

    Returns `True` if the entire module has zero axioms and zero entrypoint preconditions
    (so whole-file `--forbid-axioms` applies directly), or `False` if sibling kernels /
    host benchmark harnesses carry axioms outside `max_swiglu_fused`.
    """
    assert data.get("ok") is True, data
    assert data["summary"]["failed"] == 0, data
    assert data["summary"]["unknown"] == 0, data
    assert data.get("warnings", []) == [], data
    assert any("max_swiglu_fused" in str(fn) for fn in data.get("functions_checked", [])), (
        f"Expected max_swiglu_fused in functions_checked: {data.get('functions_checked')}"
    )
    swiglu_axioms = [
        ax for ax in data.get("axioms", []) if "max_swiglu_fused" in str(ax.get("function", ""))
    ]
    assert swiglu_axioms == [], f"Expected zero axioms inside max_swiglu_fused, got {swiglu_axioms}"
    has_proven_disjoint_slices = any(
        (
            "disjoint_slices" in str(ob.get("kind", ""))
            or "disjoint_slices" in str(ob.get("detail", ""))
        )
        and ob.get("status") == "PROVEN"
        for ob in data.get("obligations", [])
    )
    assert has_proven_disjoint_slices, (
        f"Expected >= 1 PROVEN disjoint_slices obligation, got {data.get('obligations')}"
    )
    if data.get("axioms") == [] and data.get("entrypoint_preconditions") == []:
        return True
    swiglu_eps = [
        ep
        for ep in data.get("entrypoint_preconditions", [])
        if "max_swiglu_fused" in str(ep.get("function", ""))
    ]
    assert swiglu_eps == [], (
        f"Expected zero unverified entrypoint_preconditions on max_swiglu_fused, got {swiglu_eps}"
    )
    return False


def has_warning(payload: dict[str, Any], code: str) -> bool:
    """Check whether JSON `'warnings'` includes `code` under `'code'` or `'kind'`."""
    return any(w.get("code") == code or w.get("kind") == code for w in payload.get("warnings", []))


def assert_exit1_verification_or_policy(res: MoverCliResult) -> dict[str, Any]:
    """Assert a genuine exit-code-1 verification/policy failure (not an exit-code-2 crash)."""
    assert res.returncode == 1, (
        f"Expected exit code 1, got {res.returncode} for {res.args!r}\n"
        f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )
    data = res.json()
    assert not data.get("error"), f"Unexpected tool error envelope on exit 1: {data.get('error')}"
    assert data.get("passed", data.get("ok")) is False, (
        f"Expected passed/ok False on exit 1, got ok={data.get('ok')!r}, "
        f"passed={data.get('passed')!r}"
    )
    summary = data.get("summary", {})
    has_failure = (
        summary.get("failed", 0) > 0
        or summary.get("unknown", 0) > 0
        or len(data.get("policy_violations", [])) > 0
    )
    assert has_failure, f"Exit 1 JSON lacked failed/unknown/policy_violations: {data}"
    return data


def assert_exit2_json_error(
    res: MoverCliResult,
    expected_types: str | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Assert `PROJECT.md:101` exit-code-2 `--json` structured error envelope on stdout."""
    assert res.returncode == 2, (
        f"Expected exit code 2, got {res.returncode} for {res.args!r}\n"
        f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )
    data = res.json()
    assert data.get("ok") is False, f"Expected ok=False on exit 2, got {data}"
    assert data.get("passed") is False, f"Expected passed=False on exit 2, got {data}"
    err = data.get("error")
    assert isinstance(err, dict), f"Expected error dict on exit 2, got {err!r}"
    err_type = err.get("type")
    err_msg = err.get("message")
    assert isinstance(err_type, str) and err_type, f"Missing error.type in {data}"
    assert isinstance(err_msg, str) and err_msg, f"Missing error.message in {data}"
    if expected_types is not None:
        allowed = (expected_types,) if isinstance(expected_types, str) else expected_types
        assert err_type in allowed, f"Expected error.type in {allowed!r}, got {err_type!r}: {data}"
    return data


def extract_llvm_fn(ir_text: str, fn_sub: str) -> tuple[str, str]:
    """Return `(define_header, full_function_ir)` for the LLVM function matching `fn_sub`.

    Matches direct symbol substring on `define ...` first, and falls back to resolving
    attached `!dbg !<id>` -> `!DISubprogram(... name: "<mojo_name>" ...)` metadata
    for truncated Mojo 1.3.0 NVPTX kernel symbol names.
    """
    lines = ir_text.splitlines()
    for idx, line in enumerate(lines):
        if line.startswith("define ") and "@" in line and fn_sub in line:
            block_lines = [line]
            for j in range(idx + 1, len(lines)):
                block_lines.append(lines[j])
                if lines[j] == "}":
                    return line, "\n".join(block_lines)
            return line, "\n".join(block_lines)

    # Fallback: resolve !dbg !<id> -> !DISubprogram(name: "...") per module chunk
    # (concatenated `.nvptx.ll` sidecars each restart metadata numbering at !0).
    chunks: list[list[str]] = []
    cur_chunk: list[str] = []
    for line in lines:
        if (
            cur_chunk
            and (line.startswith("; ModuleID = ") or line.startswith("source_filename = "))
            and not (len(cur_chunk) == 1 and cur_chunk[0].startswith("; ModuleID = "))
        ):
            chunks.append(cur_chunk)
            cur_chunk = []
        cur_chunk.append(line)
    if cur_chunk:
        chunks.append(cur_chunk)

    sp_pat = re.compile(r"^!(\d+)\s*=\s*(?:distinct\s+)?!DISubprogram\([^)]*name:\s*\"([^\"]+)\"")
    dbg_pat = re.compile(r"!dbg\s*!(\d+)\b")
    for chunk in chunks:
        subprogram_names: dict[str, str] = {}
        for line in chunk:
            m_sp = sp_pat.match(line)
            if m_sp is not None:
                subprogram_names[m_sp.group(1)] = m_sp.group(2)
        if not subprogram_names:
            continue
        for idx, line in enumerate(chunk):
            if line.startswith("define ") and "@" in line:
                m_dbg = dbg_pat.search(line)
                if m_dbg is not None:
                    sp_name = subprogram_names.get(m_dbg.group(1), "")
                    if fn_sub in sp_name:
                        block_lines = [line]
                        for j in range(idx + 1, len(chunk)):
                            block_lines.append(chunk[j])
                            if chunk[j] == "}":
                                return line, "\n".join(block_lines)
                        return line, "\n".join(block_lines)

    defs = [ln for ln in lines if ln.startswith("define ")]
    raise AssertionError(
        f"LLVM function containing {fn_sub!r} not found. Available defines: {defs[:15]!r}"
    )


def _is_local_asm_label(label_name: str) -> bool:
    """Return True if an x86_64 ELF label is a compiler-local or block label."""
    return label_name.startswith((".L", "LBB", "$L")) or label_name.endswith("$local")


def extract_asm_fn(asm_text: str, fn_sub: str) -> str:
    """Extract the host x86_64 assembly or NVPTX function body matching `fn_sub`."""
    if ".version" in asm_text or ".target sm_" in asm_text:
        header_pat = re.compile(
            r"\.(?:visible\s+|weak\s+)*(?:entry|func)\b[^;{]*\{",
            re.MULTILINE,
        )
        headers = list(header_pat.finditer(asm_text))
        exact_word = [hm for hm in headers if re.search(rf"\b{re.escape(fn_sub)}\b", hm.group(0))]
        exact = (
            exact_word if len(exact_word) == 1 else [hm for hm in headers if fn_sub in hm.group(0)]
        )
        target_match: re.Match[str] | None = None
        if len(exact) == 1:
            target_match = exact[0]
        elif len(exact) > 1:
            raise AssertionError(
                f"Ambiguous PTX entry/func matching {fn_sub!r} ({len(exact)} matches)"
            )
        elif len(fn_sub) > 10:
            prefix10 = [hm for hm in headers if fn_sub[:10] in hm.group(0)]
            if len(prefix10) == 1:
                target_match = prefix10[0]
            elif len(prefix10) > 1:
                for k in range(len(fn_sub) - 1, 10, -1):
                    narrowed = [hm for hm in prefix10 if fn_sub[:k] in hm.group(0)]
                    if len(narrowed) == 1:
                        target_match = narrowed[0]
                        break
                if target_match is None:
                    raise AssertionError(
                        f"Ambiguous PTX entry/func matching {fn_sub[:10]!r} for {fn_sub!r} "
                        f"({len(prefix10)} matches)"
                    )
        if target_match is None:
            raise AssertionError(f"PTX entry/func matching {fn_sub!r} not found")
        depth = 0
        start = target_match.start()
        for pos in range(target_match.end() - 1, len(asm_text)):
            ch = asm_text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return asm_text[start : pos + 1]
        return asm_text[start:]

    lines = asm_text.splitlines()
    any_label_pat = re.compile(r'^(?:"([^"]+)"|([A-Za-z0-9_.$@]+)):\s*(?:[#;@].*)?$')
    for idx, line in enumerate(lines):
        m = any_label_pat.match(line.strip())
        if not m:
            continue
        label_name = m.group(1) or m.group(2) or ""
        if _is_local_asm_label(label_name) or fn_sub not in label_name:
            continue
        body = [line]
        for j in range(idx + 1, len(lines)):
            cur = lines[j]
            stripped = cur.strip()
            next_m = any_label_pat.match(stripped)
            if next_m:
                next_label = next_m.group(1) or next_m.group(2) or ""
                if not _is_local_asm_label(next_label):
                    break
            if re.match(r"^\.(?:globl|global|section|text)\b", stripped):
                break
            body.append(cur)
            if stripped.startswith(".Lfunc_end") or re.match(
                r"^\.(?:cfi_endproc|size)\b", stripped
            ):
                break
        return "\n".join(body)
    raise AssertionError(f"Assembly function label matching {fn_sub!r} not found")


def find_ptx_artifact(base_out: Path) -> Path:
    """Locate the emitted `.ptx` file (direct `-o` path or `.nvptx.ptx`/`.ptx` sidecar)."""
    candidates = [
        base_out,
        base_out.with_suffix(".ptx"),
        base_out.with_name(f"{base_out.stem}.nvptx.ptx"),
        Path(f"{base_out}.nvptx.ptx"),
    ]
    for cand in candidates:
        if cand.exists() and cand.stat().st_size > 0:
            text = cand.read_text(encoding="utf-8", errors="replace")
            if ".version" in text or ".entry" in text:
                return cand
    for sibling in sorted(base_out.parent.glob("*.ptx")):
        if sibling.stat().st_size > 0:
            return sibling
    for cand in candidates:
        if cand.exists() and cand.stat().st_size > 0:
            return cand
    raise AssertionError(
        f"No emitted PTX artifact found near {base_out} (dir contents: "
        f"{[p.name for p in base_out.parent.iterdir()] if base_out.parent.exists() else []})"
    )


def read_elf_e_type(path: Path) -> int:
    """Verify `path` is a valid ELF binary and return its 16-bit `e_type` field."""
    assert path.exists(), f"Expected ELF artifact at {path}, but file does not exist"
    header = path.read_bytes()[:20]
    assert len(header) >= 20, f"ELF file {path} truncated ({len(header)} bytes)"
    assert header[:4] == b"\x7fELF", f"Expected ELF magic b'\\x7fELF' in {path}, got {header[:4]!r}"
    (e_type,) = struct.unpack("<H", header[16:18])
    return int(e_type)


EXPECTED_AUDIT_TOP_KEYS: frozenset[str] = frozenset(
    {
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
)

CANDIDATE_PRECONDITION_KEYS: frozenset[str] = frozenset(
    {
        "contract_mojo",
        "contract_comment",
        "category",
        "confidence",
        "rationale",
    }
)

ALLOWED_CANDIDATE_CONFIDENCES: frozenset[str] = frozenset({"high", "medium", "low"})


def assert_audit_json_schema(data: dict[str, Any]) -> None:
    """Assert required top-level schema for `mover audit --json` output."""
    missing = EXPECTED_AUDIT_TOP_KEYS - set(data.keys())
    assert not missing, f"mover audit --json missing keys {sorted(missing)}: {data}"
    assert isinstance(data["obligations"], dict), data["obligations"]
    for key in ("proven", "failed", "unknown"):
        assert isinstance(data["obligations"].get(key), int), data["obligations"]
    cache = data["cache"]
    assert isinstance(cache, dict), cache
    assert isinstance(cache.get("enabled"), bool), cache
    assert isinstance(cache.get("hits"), int), cache
    assert isinstance(cache.get("misses"), int), cache
    assert isinstance(data["files"], list), data["files"]
    assert isinstance(data["axioms_by_file"], dict), data["axioms_by_file"]
    assert isinstance(data["top_suggestions"], list), data["top_suggestions"]


def assert_candidate_preconditions_schema(
    ob: dict[str, Any],
    *,
    require_nonempty: bool = False,
) -> list[dict[str, Any]]:
    """Validate `candidate_preconditions` on an obligation object and enforce never-axiom."""
    cands = ob.get("candidate_preconditions")
    assert isinstance(cands, list), f"Missing candidate_preconditions list on {ob}"
    if require_nonempty:
        assert len(cands) >= 1, f"Expected >= 1 candidate_preconditions on {ob}"
    for cand in cands:
        assert isinstance(cand, dict), f"Candidate must be dict: {cand!r}"
        missing = CANDIDATE_PRECONDITION_KEYS - set(cand.keys())
        assert not missing, f"Candidate missing keys {sorted(missing)}: {cand}"
        assert cand["confidence"] in ALLOWED_CANDIDATE_CONFIDENCES, cand
        for field in ("contract_mojo", "contract_comment", "category", "rationale"):
            assert isinstance(cand[field], str) and cand[field].strip(), cand
        assert "axiom" not in cand["contract_mojo"].lower(), (
            f"Candidate precondition must NEVER suggest axiom: {cand}"
        )
        assert "axiom" not in cand["contract_comment"].lower(), (
            f"Candidate precondition must NEVER suggest axiom: {cand}"
        )
    return cands


PHASE6_7_FIXTURES_DIR: Path = FIXTURES_DIR / "phase6_7"

EXPECTED_SYNTH_SWIZZLE_KEYS: frozenset[str] = frozenset(
    {
        "status",
        "kind",
        "params",
        "pad_elems",
        "smem_overhead_pct",
        "mojo_expr",
        "z3_verified",
        "elapsed_ms",
    }
)


def assert_synth_swizzle_json_schema(
    data: dict[str, Any],
    *,
    require_verified: bool = True,
) -> None:
    """Validate `mover synth-swizzle --json` output against Interface Contract 3."""
    missing = EXPECTED_SYNTH_SWIZZLE_KEYS - set(data.keys())
    assert not missing, f"mover synth-swizzle --json missing keys {sorted(missing)}: {data}"
    assert isinstance(data["status"], str) and data["status"], data
    assert isinstance(data["kind"], str), data
    assert isinstance(data["params"], dict), data
    assert isinstance(data["pad_elems"], int) and data["pad_elems"] >= 0, data
    assert isinstance(data["smem_overhead_pct"], int | float) and data["smem_overhead_pct"] >= 0, (
        data
    )
    assert isinstance(data["mojo_expr"], str), data
    assert isinstance(data["z3_verified"], bool), data
    assert isinstance(data["elapsed_ms"], int | float) and data["elapsed_ms"] >= 0, data
    if require_verified:
        assert data["z3_verified"] is True, f"Expected z3_verified=True: {data}"
        assert data["mojo_expr"].strip(), f"Expected non-empty mojo_expr: {data}"


def assert_race_free_witness(ob: dict[str, Any]) -> dict[str, Any]:
    """Validate a FAILED `prove_race_free` obligation and its 2-thread CTA witness."""
    assert ob.get("status") == "FAILED", f"Expected FAILED race obligation, got: {ob}"
    combined = " ".join(
        str(ob.get(field, "")) for field in ("kind", "detail", "error_code", "message")
    ).upper()
    assert "RACE" in combined or "SHARED_MEM_RACE" in combined, (
        f"Expected SHARED_MEM_RACE marker in obligation: {ob}"
    )
    cx = ob.get("counterexample")
    assert isinstance(cx, dict), f"Expected counterexample dict on race failure: {ob}"
    for key in ("tid1", "tid2", "offset"):
        assert key in cx, f"Race witness missing {key!r}: {cx}"
        assert isinstance(cx[key], int), f"Race witness {key!r} must be int: {cx}"
    assert cx["tid1"] != cx["tid2"], f"Race witness must identify distinct threads: {cx}"
    return cx


def assert_mma_fragment_witness(ob: dict[str, Any]) -> dict[str, Any]:
    """Validate a FAILED `prove_mma_fragment_layout` obligation and its coordinate witness."""
    assert ob.get("status") == "FAILED", f"Expected FAILED MMA obligation, got: {ob}"
    cx = ob.get("counterexample")
    assert isinstance(cx, dict), f"Expected counterexample dict on MMA failure: {ob}"
    required = ("lane_id", "reg_idx", "got_row", "got_col", "expected_row", "expected_col")
    for key in required:
        assert key in cx, f"MMA witness missing {key!r}: {cx}"
        assert isinstance(cx[key], int), f"MMA witness {key!r} must be int: {cx}"
    assert (cx["got_row"], cx["got_col"]) != (cx["expected_row"], cx["expected_col"]), (
        f"MMA witness got/expected coordinates must differ: {cx}"
    )
    return cx


def assert_tune_json_schema(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate `mover tune --json` output against Interface Contract 7."""
    assert data.get("ok") is True, f"Expected ok=True from mover tune --json: {data}"
    variants = data.get("variants")
    assert isinstance(variants, list) and len(variants) >= 1, (
        f"Expected non-empty variants list in mover tune --json: {data}"
    )
    assert "recommended" in data or "pareto_frontier" in data, (
        f"Expected 'recommended' or 'pareto_frontier' in mover tune --json: {data}"
    )
    for var in variants:
        assert isinstance(var, dict), f"Variant entry must be dict: {var!r}"
        assert isinstance(var.get("name"), str) and var["name"], f"Variant missing name: {var}"
    return variants


def run_python_script(
    script_path: Path,
    *args: str | Path,
    cwd: Path | None = None,
    env_overrides: dict[str, str] | None = None,
    timeout: float = 180.0,
) -> MoverCliResult:
    """Execute a standalone repo Python script inside the repo-isolated environment."""
    str_args = tuple(str(a) for a in args)
    cmd = [sys.executable, str(script_path), *str_args]
    run_cwd = cwd if cwd is not None else REPO_ROOT
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(run_cwd),
        env=build_isolated_env(env_overrides),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    elapsed = time.monotonic() - t0
    return MoverCliResult(
        args=(str(script_path), *str_args),
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        elapsed_s=elapsed,
    )


_PYTHON_SCRIPT_CACHE: dict[tuple[str, tuple[str, ...]], MoverCliResult] = {}


def cached_python_script(
    script_path: Path,
    *args: str | Path,
    cwd: Path | None = None,
    env_overrides: dict[str, str] | None = None,
    timeout: float = 600.0,
) -> MoverCliResult:
    """Session-cached wrapper around `run_python_script` for read-only repo scripts."""
    str_args = tuple(str(a) for a in args)
    key = (str(script_path.resolve()), str_args)
    cached = _PYTHON_SCRIPT_CACHE.get(key)
    if cached is not None:
        return cached
    res = run_python_script(
        script_path,
        *args,
        cwd=cwd,
        env_overrides=env_overrides,
        timeout=timeout,
    )
    _PYTHON_SCRIPT_CACHE[key] = res
    return res


PHASE8_FIXTURES_DIR: Path = FIXTURES_DIR / "phase8"


def assert_multiversion_host_json_schema(
    data: dict[str, Any],
    *,
    expected_kernel: str | None = None,
) -> list[dict[str, Any]]:
    """Validate `mover multiversion --dispatch host --json` output against Contract 8.1."""
    assert data.get("ok") is True, f"Expected ok=True from host multiversion: {data}"
    assert data.get("dispatch") == "host", f"Expected dispatch='host', got: {data.get('dispatch')}"
    functions = data.get("functions")
    assert isinstance(functions, list) and len(functions) >= 1, (
        f"Expected non-empty functions list in host multiversion: {data}"
    )
    for fn in functions:
        assert isinstance(fn, dict), f"Function entry must be dict: {fn!r}"
        name = fn.get("name")
        assert isinstance(name, str) and name, f"Function entry missing name: {fn}"
        assert fn.get("aligned_name") == f"{name}_aligned", (
            f"Expected aligned_name='{name}_aligned', got: {fn}"
        )
        assert fn.get("fallback_name") == f"{name}_fallback", (
            f"Expected fallback_name='{name}_fallback', got: {fn}"
        )
    if expected_kernel is not None:
        names = {str(fn["name"]) for fn in functions}
        assert expected_kernel in names, (
            f"Expected kernel {expected_kernel!r} in multiversion functions {names}: {data}"
        )
    return functions


def assert_tune_empirical_json_schema(
    data: dict[str, Any],
    *,
    expected_backend: str | None = None,
) -> list[dict[str, Any]]:
    """Validate `mover tune --json` empirical output against Contract 8.2."""
    variants = assert_tune_json_schema(data)
    assert data.get("selection_mode") == "empirical", (
        f"Expected selection_mode='empirical', got: {data.get('selection_mode')}"
    )
    assert data.get("verify_passes") == 1, (
        f"Expected single Z3 verify pass (verify_passes==1), got: {data.get('verify_passes')}"
    )
    if expected_backend is not None:
        assert data.get("bench_backend") == expected_backend, (
            f"Expected bench_backend={expected_backend!r}, got: {data.get('bench_backend')!r}"
        )
    for var in variants:
        assert "latency_us" in var, f"Variant missing latency_us: {var}"
        assert "bench_ok" in var, f"Variant missing bench_ok: {var}"
        assert "speedup_vs_native" in var, f"Variant missing speedup_vs_native: {var}"
    return variants


def assert_audit_ptx_json_schema(
    data: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate `mover audit --ptx --json` output against Contract 8.3."""
    assert_audit_json_schema(data)
    assert "ptx_summary" in data, f"Missing 'ptx_summary' in audit --ptx JSON: {sorted(data)}"
    assert "ptx_opportunities" in data, (
        f"Missing 'ptx_opportunities' in audit --ptx JSON: {sorted(data)}"
    )
    ptx_summary = data["ptx_summary"]
    ptx_opps = data["ptx_opportunities"]
    assert isinstance(ptx_summary, dict), f"ptx_summary must be dict: {ptx_summary!r}"
    assert isinstance(ptx_opps, list), f"ptx_opportunities must be list: {ptx_opps!r}"
    for opp in ptx_opps:
        assert isinstance(opp, dict), f"PTX opportunity entry must be dict: {opp!r}"
        metrics = (
            opp["ptx_metrics"]
            if isinstance(opp.get("ptx_metrics"), dict)
            else opp["metrics"]
            if isinstance(opp.get("metrics"), dict)
            else opp
        )
        score = opp.get("opportunity_score")
        assert isinstance(score, int | float) and score >= 0, opp
        total_insns = metrics.get("total_ptx_insns")
        assert isinstance(total_insns, int) and total_insns >= 0, opp
    return ptx_summary, ptx_opps

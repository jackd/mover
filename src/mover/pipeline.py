"""End-to-end orchestration for `mover verify` and `mover build`."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from mover.cache import VerificationCache
from mover.desugar import (
    DesugarResult,
    desugar_mojo_source,
    find_unparsed_comment_directives,
)
from mover.diagnostics import read_source_line
from mover.divergence import DivergenceWarning, VerificationWarning
from mover.ir_lower import (
    IRLoweringError,
    LoweringStats,
    compile_llvm_ir_to_asm,
    compile_llvm_ir_to_object,
    link_object_with_mojo_rt,
    lower_llvm_ir,
    optimize_llvm_ir,
    validate_host_mcpu,
    validate_loop_unroll,
    validate_mcpu,
    verify_llvm_ir_syntax,
)
from mover.llvm_parser import parse_llvm_ir
from mover.prover import (
    AxiomRecord,
    EntrypointPrecondition,
    ObligationResult,
    ProvenModuleFacts,
    VerificationReport,
    verify_module,
)
from mover.suggest import (
    ContractSuggestion,
    SuggestReport,
    suggest_contracts_for_module,
)
from mover.vir import SourceLoc, VIRModule

__all__ = [
    "IRLoweringError",
    "LowerReport",
    "MojoCompileError",
    "build_verified",
    "default_mojo_include_dir",
    "emit_verify_llvm",
    "find_modular_lib_dir",
    "find_mojo_binary",
    "lower_verified",
    "suggest_file",
    "verify_file",
]


class MojoCompileError(RuntimeError):
    """Raised when the underlying `mojo build` invocation fails."""


def _iter_modular_roots() -> list[Path]:
    """Return candidate Modular SDK root directories for the active Python environment."""
    roots: list[Path] = []
    spec = importlib.util.find_spec("modular")
    if spec is not None:
        if spec.submodule_search_locations is not None:
            for loc in spec.submodule_search_locations:
                p = Path(loc)
                if p not in roots:
                    roots.append(p)
        elif spec.origin is not None:
            p = Path(spec.origin).resolve().parent
            if p not in roots:
                roots.append(p)
    prefix = Path(sys.prefix)
    for sp_mod in sorted(prefix.glob("lib/python*/site-packages/modular")):
        if sp_mod not in roots:
            roots.append(sp_mod)
    if prefix not in roots:
        roots.append(prefix)
    return roots


def find_mojo_binary(explicit: Path | None = None) -> Path:
    """Locate the `mojo` binary (preferring the active virtual environment via `sys.prefix`)."""
    if explicit is not None:
        return explicit
    for candidate in (
        Path(sys.prefix) / "bin" / "mojo",
        Path(sys.executable).parent / "mojo",
        *(root / "bin" / "mojo" for root in _iter_modular_roots()),
    ):
        if candidate.is_file():
            return candidate
    which_mojo = shutil.which("mojo")
    if which_mojo is not None:
        return Path(which_mojo)
    raise FileNotFoundError(
        "Could not locate `mojo` executable in sys.prefix, modular package, or PATH"
    )


def find_modular_lib_dir() -> Path:
    """Locate the Modular SDK `lib/` directory containing `libKGENCompilerRTShared`."""
    rt_names = ("libKGENCompilerRTShared.so", "libKGENCompilerRTShared.dylib")
    candidates = [root / "lib" for root in _iter_modular_roots()]
    prefix_mojo = Path(sys.prefix) / "bin" / "mojo"
    if prefix_mojo.is_file():
        candidates.append(prefix_mojo.resolve().parent.parent / "lib")
    which_mojo = shutil.which("mojo")
    if which_mojo is not None:
        candidates.append(Path(which_mojo).resolve().parent.parent / "lib")
    for lib_dir in candidates:
        if lib_dir.is_dir() and any((lib_dir / name).is_file() for name in rt_names):
            return lib_dir
    raise FileNotFoundError(
        "Could not locate Modular SDK `lib` directory (libKGENCompilerRTShared)"
    )


def default_mojo_include_dir() -> Path:
    """Return the bundled `mojo/` directory containing the `mover` Mojo package."""
    # src/mover/pipeline.py -> repo_root/mojo
    candidate = Path(__file__).resolve().parents[2] / "mojo"
    if candidate.is_dir():
        return candidate
    return Path.cwd() / "mojo"


def _accel_slug(target_accelerator: str | None) -> str:
    if not target_accelerator:
        return "host"
    return "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in target_accelerator)


def _sidecar_ll_paths(ll_path: Path) -> list[Path]:
    """Return sorted GPU kernel sidecar `.ll` files emitted alongside `ll_path`."""
    prefix = f"{ll_path.stem}_"
    return sorted(p for p in ll_path.parent.glob(f"{prefix}*.ll") if p != ll_path)


def _merge_sidecar_vir(vir_module: VIRModule, side_mod: VIRModule) -> None:
    """Merge a GPU sidecar `VIRModule` (functions and shared-memory globals) into `vir_module`."""
    for fn_name, fn_obj in side_mod.functions.items():
        if fn_name not in vir_module.functions or fn_obj.is_user_defined:
            vir_module.functions[fn_name] = fn_obj
    vir_module.global_aligns.update(side_mod.global_aligns)
    if side_mod.shared_globals:
        vir_module.shared_globals = vir_module.shared_globals | side_mod.shared_globals
    if side_mod.external_shared_globals:
        vir_module.external_shared_globals = (
            vir_module.external_shared_globals | side_mod.external_shared_globals
        )
    if side_mod.global_strings:
        for g_name, g_val in side_mod.global_strings.items():
            vir_module.global_strings.setdefault(g_name, g_val)


IR_CACHE_SCHEMA_VERSION = 1
_IR_CACHE_MAX_INCLUDE_FILES = 200
_FROM_IMPORT_RE = re.compile(r"^\s*from\s+(\.+[A-Za-z0-9_.]*|[A-Za-z_][A-Za-z0-9_.]*)\s+import\b")
_PLAIN_IMPORT_RE = re.compile(r"^\s*import\s+(.+)$")


def _extract_local_import_top_mods(
    src_text: str, *, allow_single_dot_pkg: bool = False
) -> list[str] | None:
    """Return ordered top-level imported module names, or None to fail closed (relative import)."""
    mods: list[str] = []
    for raw_line in src_text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        m_from = _FROM_IMPORT_RE.match(line)
        if m_from is not None:
            mod_spec = m_from.group(1)
            if mod_spec.startswith("."):
                if allow_single_dot_pkg and not mod_spec.startswith(".."):
                    continue
                return None
            top_mod = mod_spec.split(".", 1)[0]
            if top_mod:
                mods.append(top_mod)
            continue
        m_imp = _PLAIN_IMPORT_RE.match(line)
        if m_imp is not None:
            clause = m_imp.group(1)
            for part in clause.split(","):
                tokens = part.strip().split()
                if not tokens:
                    continue
                mod_spec = tokens[0]
                if mod_spec.startswith("."):
                    return None
                top_mod = mod_spec.split(".", 1)[0]
                if top_mod and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", top_mod):
                    mods.append(top_mod)
    return mods


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_dir_mojo_hashes(directory: Path, *, max_files: int) -> list[tuple[str, str]] | None:
    """Return sorted `(rel_path, sha256)` for `.mojo`/`.🔥` files in `directory`, or None."""
    if not directory.is_dir():
        return []
    entries: list[tuple[str, str]] = []
    try:
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix not in (".mojo", ".🔥"):
                continue
            entries.append((str(path.relative_to(directory)), _sha256_file(path)))
            if len(entries) > max_files:
                return None
    except OSError:
        return None
    return entries


def _compute_ir_cache_key(
    src_abs: Path,
    *,
    mojo: Path,
    inc_dirs: list[Path],
    target_accelerator: str | None,
    import_root_dir: Path | None = None,
) -> str | None:
    """Compute a fail-closed content hash for `emit_verify_llvm`, or None to bypass cache."""
    import os
    from collections import deque

    try:
        src_bytes = src_abs.read_bytes()
        src_text = src_bytes.decode("utf-8")
        mojo_resolved = mojo.resolve()
        mojo_stat = mojo_resolved.stat()
    except (OSError, UnicodeDecodeError):
        return None

    h = hashlib.sha256()
    h.update(f"ir_cache_v{IR_CACHE_SCHEMA_VERSION}:rev2\0".encode())
    h.update(f"src_path={src_abs}\0".encode())
    h.update(f"src_sha={hashlib.sha256(src_bytes).hexdigest()}\0".encode())
    h.update(f"mojo={mojo_resolved}:{mojo_stat.st_size}:{mojo_stat.st_mtime_ns}\0".encode())
    h.update(f"accel={target_accelerator or 'host'}\0".encode())

    for env_k, env_v in sorted(os.environ.items()):
        if env_k.startswith(("MOJO_", "MODULAR_")):
            h.update(f"env:{env_k}={env_v}\0".encode())

    # Hash bundled mojo/mover/ and all explicit include_dirs.
    for inc in inc_dirs:
        inc_resolved = inc.resolve()
        h.update(f"inc={inc_resolved}\0".encode())
        dir_hashes = _collect_dir_mojo_hashes(inc_resolved, max_files=_IR_CACHE_MAX_INCLUDE_FILES)
        if dir_hashes is None:
            return None
        for rel_p, file_sha in dir_hashes:
            h.update(f"{rel_p}={file_sha}\0".encode())

    # Transitive BFS over local modules reachable from `base_dir`: fail closed on relative imports.
    base_dir = (import_root_dir or src_abs.parent).resolve()
    seen_local: set[str] = set()
    scanned_files_count = 1
    worklist: deque[tuple[str, bool]] = deque([(src_text, False)])

    while worklist:
        cur_text, in_pkg_dir = worklist.popleft()
        top_mods = _extract_local_import_top_mods(cur_text, allow_single_dot_pkg=in_pkg_dir)
        if top_mods is None:
            return None
        for top_mod in top_mods:
            if top_mod in seen_local:
                continue
            seen_local.add(top_mod)
            matched_file = False
            for ext in (".mojo", ".🔥"):
                sibling_file = base_dir / f"{top_mod}{ext}"
                if sibling_file.is_file():
                    matched_file = True
                    scanned_files_count += 1
                    if scanned_files_count > _IR_CACHE_MAX_INCLUDE_FILES:
                        return None
                    try:
                        sib_bytes = sibling_file.read_bytes()
                        sib_sha = hashlib.sha256(sib_bytes).hexdigest()
                        sib_text = sib_bytes.decode("utf-8")
                    except (OSError, UnicodeDecodeError):
                        return None
                    h.update(f"local_file={sibling_file}:{sib_sha}\0".encode())
                    worklist.append((sib_text, False))
            if matched_file:
                continue
            sibling_dir = base_dir / top_mod
            if sibling_dir.is_dir():
                sub_hashes = _collect_dir_mojo_hashes(sibling_dir, max_files=50)
                if sub_hashes is None:
                    return None
                for rel_p, file_sha in sub_hashes:
                    scanned_files_count += 1
                    if scanned_files_count > _IR_CACHE_MAX_INCLUDE_FILES:
                        return None
                    h.update(f"local_dir={top_mod}/{rel_p}:{file_sha}\0".encode())
                    try:
                        pkg_text = (sibling_dir / rel_p).read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError):
                        return None
                    worklist.append((pkg_text, True))
                continue
            for pkg_ext in (".mojoc", ".mojopkg"):
                sibling_pkg = base_dir / f"{top_mod}{pkg_ext}"
                if sibling_pkg.is_file():
                    try:
                        h.update(f"local_pkg={sibling_pkg}:{_sha256_file(sibling_pkg)}\0".encode())
                    except OSError:
                        return None

    return h.hexdigest()


def _is_safe_filename(name: object) -> bool:
    return (
        isinstance(name, str)
        and bool(name)
        and "/" not in name
        and "\\" not in name
        and name not in (".", "..")
    )


def _load_cached_ir(entry_dir: Path, expected_key: str) -> Path | None:
    """Validate and return cached host `.ll` path from `entry_dir`, or None on miss/corruption."""
    import json

    manifest_path = entry_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("schema_version") != IR_CACHE_SCHEMA_VERSION or data.get("key") != expected_key:
        return None
    host_ll_name = data.get("host_ll")
    host_sha = data.get("host_sha256")
    sidecars = data.get("sidecars")
    if (
        not _is_safe_filename(host_ll_name)
        or not isinstance(host_sha, str)
        or not isinstance(sidecars, list)
    ):
        return None
    assert isinstance(host_ll_name, str)
    host_path = entry_dir / host_ll_name
    try:
        if not host_path.is_file() or _sha256_file(host_path) != host_sha:
            return None
        expected_sidecar_names: set[str] = set()
        for item in sidecars:
            if not isinstance(item, dict):
                return None
            sc_name = item.get("name")
            sc_sha = item.get("sha256")
            if not _is_safe_filename(sc_name) or not isinstance(sc_sha, str):
                return None
            assert isinstance(sc_name, str)
            sc_path = entry_dir / sc_name
            if not sc_path.is_file() or _sha256_file(sc_path) != sc_sha:
                return None
            expected_sidecar_names.add(sc_name)
        # Ensure no unexpected stale sidecar `.ll` files exist in `entry_dir`.
        actual_sidecar_names = {p.name for p in _sidecar_ll_paths(host_path)}
        if actual_sidecar_names != expected_sidecar_names:
            return None
    except OSError:
        return None
    return host_path


def _with_orig_source_include(
    orig_source: Path,
    compile_src: Path,
    include_dirs: list[Path] | None,
) -> list[Path]:
    """Ensure `orig_source`'s parent directory is on `-I` when compiling a shadow desugared file."""
    orig_parent = orig_source.resolve().parent
    base_list = list(include_dirs or [])
    if compile_src.resolve().parent != orig_parent and all(
        p.resolve() != orig_parent for p in base_list
    ):
        return [orig_parent, *base_list]
    return base_list


def emit_verify_llvm(
    source: Path,
    *,
    cache_dir: Path | None = None,
    include_dirs: list[Path] | None = None,
    mojo_bin: Path | None = None,
    target_accelerator: str | None = None,
    use_cache: bool = True,
    import_root_dir: Path | None = None,
) -> Path:
    """Compile `source` with `-D MOVER_MODE=verify --emit llvm -g1` into a cache `.ll` file."""
    import json
    import os

    src_abs = source.resolve()
    if not src_abs.exists():
        raise FileNotFoundError(f"Mojo source file not found: {src_abs}")

    out_dir = cache_dir if cache_dir is not None else Path.cwd() / ".mover-cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    mojo = find_mojo_binary(mojo_bin)
    inc_dirs = [default_mojo_include_dir(), *(include_dirs or [])]

    def _run_mojo_emit(target_ll: Path) -> None:
        cmd = [
            str(mojo),
            "build",
            "--emit",
            "llvm",
            "-g1",
            "-D",
            "MOVER_MODE=verify",
        ]
        if target_accelerator:
            cmd.extend(["--target-accelerator", target_accelerator])
        for inc in inc_dirs:
            cmd.extend(["-I", str(inc)])
        cmd.extend([str(src_abs), "-o", str(target_ll)])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            msg = proc.stderr.strip() or proc.stdout.strip() or "mojo build failed"
            raise MojoCompileError(f"mojo --emit llvm failed (exit {proc.returncode}):\n{msg}")

    ir_key = (
        _compute_ir_cache_key(
            src_abs,
            mojo=mojo,
            inc_dirs=inc_dirs,
            target_accelerator=target_accelerator,
            import_root_dir=import_root_dir,
        )
        if use_cache
        else None
    )

    if ir_key is not None:
        ir_root = out_dir / "ir_cache" / f"v{IR_CACHE_SCHEMA_VERSION}" / ir_key[:2]
        entry_dir = ir_root / ir_key
        cached_ll = _load_cached_ir(entry_dir, ir_key)
        if cached_ll is not None:
            return cached_ll

        ir_root.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".{ir_key[:8]}_", dir=str(ir_root)))
        try:
            tmp_ll = tmp_dir / f"{src_abs.stem}.verify.ll"
            _run_mojo_emit(tmp_ll)
            sidecars = _sidecar_ll_paths(tmp_ll)
            manifest = {
                "schema_version": IR_CACHE_SCHEMA_VERSION,
                "key": ir_key,
                "host_ll": tmp_ll.name,
                "host_sha256": _sha256_file(tmp_ll),
                "sidecars": [{"name": sc.name, "sha256": _sha256_file(sc)} for sc in sidecars],
            }
            (tmp_dir / "manifest.json").write_text(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            try:
                os.rename(tmp_dir, entry_dir)
                return entry_dir / tmp_ll.name
            except OSError:
                # Another worker may have populated `entry_dir` concurrently, or it is corrupt.
                cached_ll = _load_cached_ir(entry_dir, ir_key)
                if cached_ll is not None:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    return cached_ll
                # Corrupt pre-existing directory: move aside and retry atomic publish once.
                stale_dir = Path(tempfile.mkdtemp(prefix=".stale_", dir=str(ir_root)))
                stale_dir.rmdir()
                try:
                    os.rename(entry_dir, stale_dir)
                    shutil.rmtree(stale_dir, ignore_errors=True)
                    os.rename(tmp_dir, entry_dir)
                    return entry_dir / tmp_ll.name
                except OSError:
                    # Fall back to returning the valid compiled IR inside `tmp_dir`.
                    return tmp_ll
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    digest = hashlib.sha256(str(src_abs).encode()).hexdigest()[:12]
    accel = _accel_slug(target_accelerator)
    ll_path = out_dir / f"{src_abs.stem}_{digest}_{accel}.verify.ll"

    # Remove stale GPU kernel sidecar IR files from prior runs of this source/target.
    for old_sidecar in _sidecar_ll_paths(ll_path):
        old_sidecar.unlink(missing_ok=True)

    _run_mojo_emit(ll_path)
    return ll_path


def _prepare_source(
    source: Path,
    *,
    desugar_comments: bool,
    cache_dir: Path | None,
) -> tuple[Path, DesugarResult | None]:
    import os

    src_abs = source.resolve()
    if not src_abs.exists():
        raise FileNotFoundError(f"Mojo source file not found: {src_abs}")
    if not desugar_comments:
        return src_abs, None

    out_dir = cache_dir if cache_dir is not None else Path.cwd() / ".mover-cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(str(src_abs).encode()).hexdigest()[:12]
    desugared_path = out_dir / f"{src_abs.stem}_{digest}.desugared.mojo"
    res = desugar_mojo_source(
        src_abs.read_text(encoding="utf-8"),
        source_name=str(src_abs),
    )
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{src_abs.stem}_", suffix=".desugared.tmp", dir=str(out_dir)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(res.source)
        os.replace(tmp_path, desugared_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return desugared_path, res


_ORIG_COMMENT_DIR_RE = re.compile(
    r'^(\s*#\s*@[A-Za-z_][A-Za-z0-9_]*(?:\[(?:[^\]"]|"(?:\\.|[^"\\])*")*\])?)(.*)$'
)
_ORIG_AXIOM_PAREN_RE = re.compile(r'^(\s*\(\s*"(?:\\.|[^"\\])*"\s*\)\s*)(.+)$')
_SHADOW_CALL_RE = re.compile(
    r'^(\s*[A-Za-z_][A-Za-z0-9_]*(?:\[(?:[^\]"]|"(?:\\.|[^"\\])*")*\])?)\('
)


def _remap_column(orig_line: str, shadow_line: str, shadow_col: int) -> int:
    """Map a 1-indexed column from `shadow_line` back onto `orig_line`."""
    if shadow_col <= 0 or not orig_line:
        return 0
    if orig_line == shadow_line:
        return min(shadow_col, len(orig_line))

    m_orig = _ORIG_COMMENT_DIR_RE.match(orig_line)
    m_sh = _SHADOW_CALL_RE.match(shadow_line)
    if m_orig is not None and m_sh is not None:
        sh_paren_idx = len(m_sh.group(1))
        orig_head = m_orig.group(1)
        orig_rest = m_orig.group(2)
        m_ax = _ORIG_AXIOM_PAREN_RE.match(orig_rest)
        if m_ax is not None and orig_head.lstrip().lstrip("#").lstrip().startswith("@axiom"):
            orig_cond_idx = len(orig_head) + len(m_ax.group(1))
            delta = max(0, (shadow_col - 1) - (sh_paren_idx + 1))
            mapped = orig_cond_idx + 1 + delta
        elif orig_rest.startswith("("):
            orig_paren_idx = len(orig_head)
            delta = (shadow_col - 1) - sh_paren_idx
            mapped = orig_paren_idx + 1 + delta
        elif orig_rest.strip():
            ws_len = len(orig_rest) - len(orig_rest.lstrip())
            orig_expr_idx = len(orig_head) + ws_len
            delta = max(0, (shadow_col - 1) - (sh_paren_idx + 1))
            mapped = orig_expr_idx + 1 + delta
        else:
            at_idx = orig_line.find("@")
            mapped = (at_idx + 1) if at_idx >= 0 else 1
        return max(1, min(mapped, len(orig_line)))

    if "var __mover_result = " in shadow_line and "return " in orig_line:
        sh_idx = shadow_line.index("var __mover_result = ") + len("var __mover_result = ")
        or_idx = orig_line.index("return ") + len("return ")
        if shadow_col - 1 >= sh_idx:
            mapped = or_idx + 1 + ((shadow_col - 1) - sh_idx)
        else:
            mapped = len(orig_line) - len(orig_line.lstrip()) + 1
        return max(1, min(mapped, len(orig_line)))

    return max(1, min(shadow_col, len(orig_line)))


def _remap_report_locs(
    report: VerificationReport,
    *,
    orig_source: Path,
    shadow_source: Path,
    desugar: DesugarResult,
) -> VerificationReport:
    orig_resolved = orig_source.resolve()
    orig_str = str(orig_resolved)
    shadow_str = str(shadow_source.resolve())
    try:
        orig_lines = orig_resolved.read_text(encoding="utf-8").splitlines()
    except OSError:
        orig_lines = []
    shadow_lines = desugar.source.splitlines()

    def remap(loc: SourceLoc | None) -> SourceLoc | None:
        if loc is None:
            return None
        if loc.file == shadow_str or loc.file.endswith(shadow_source.name):
            mapped_line = desugar.line_map.get(loc.line, loc.line)
            mapped_col = loc.column
            if (
                loc.column > 0
                and 1 <= mapped_line <= len(orig_lines)
                and 1 <= loc.line <= len(shadow_lines)
            ):
                mapped_col = _remap_column(
                    orig_lines[mapped_line - 1],
                    shadow_lines[loc.line - 1],
                    loc.column,
                )
            return SourceLoc(file=orig_str, line=mapped_line, column=mapped_col)
        return loc

    remapped_obligations: list[ObligationResult] = []
    for ob in report.obligations:
        new_loc = remap(ob.loc)
        new_callee_loc = remap(ob.callee_loc)
        new_callee_snippet = (
            read_source_line(new_callee_loc) if new_callee_loc is not None else ob.callee_snippet
        )
        new_hint = ob.hint
        if (
            new_hint is not None
            and ob.callee_snippet
            and new_callee_snippet
            and ob.callee_snippet != new_callee_snippet
        ):
            new_hint = new_hint.replace(ob.callee_snippet, new_callee_snippet)
        new_cands = ob.candidate_preconditions
        if (
            new_cands
            and ob.callee_snippet
            and new_callee_snippet
            and ob.callee_snippet != new_callee_snippet
        ):
            new_cands = tuple(
                replace(c, rationale=c.rationale.replace(ob.callee_snippet, new_callee_snippet))
                for c in new_cands
            )
        remapped_obligations.append(
            ObligationResult(
                kind=ob.kind,
                function=ob.function,
                loc=new_loc,
                status=ob.status,
                detail=ob.detail,
                counterexample=dict(ob.counterexample),
                callee_loc=new_callee_loc,
                callee_snippet=new_callee_snippet,
                unknown_reason=ob.unknown_reason,
                hint=new_hint,
                candidate_preconditions=new_cands,
            )
        )

    return VerificationReport(
        source_file=orig_str,
        functions_checked=list(report.functions_checked),
        obligations=remapped_obligations,
        axioms=[
            AxiomRecord(function=ax.function, loc=remap(ax.loc), reason=ax.reason)
            for ax in report.axioms
        ],
        entrypoint_preconditions=[
            EntrypointPrecondition(
                function=ep.function,
                loc=remap(ep.loc),
                requires_count=ep.requires_count,
            )
            for ep in report.entrypoint_preconditions
        ],
        warnings=[
            DivergenceWarning(
                function=w.function,
                loc=remap(w.loc),
                kind=w.kind,
                reason=w.reason,
                code=w.code,
            )
            for w in report.warnings
        ],
        function_symbols=dict(report.function_symbols),
        proven_facts=report.proven_facts,
        cache_stats=report.cache_stats,
    )


def _append_unparsed_comment_warnings(report: VerificationReport, source: Path) -> None:
    """Emit `UNPARSED_COMMENT_CONTRACTS` when `# @...` contracts exist without `--comments`."""
    src_abs = source.resolve()
    try:
        source_text = src_abs.read_text(encoding="utf-8")
    except OSError:
        return
    unparsed = find_unparsed_comment_directives(source_text)
    if not unparsed:
        return
    raw_lines = source_text.splitlines()
    first_line, first_stripped = unparsed[0]
    col = 1
    if 1 <= first_line <= len(raw_lines):
        hash_idx = raw_lines[first_line - 1].find("#")
        col = (hash_idx + 1) if hash_idx >= 0 else 1
    report.warnings.append(
        VerificationWarning(
            function="<module>",
            loc=SourceLoc(file=str(src_abs), line=first_line, column=col),
            kind="UNPARSED_COMMENT_CONTRACTS",
            reason=(
                f"Found {len(unparsed)} unparsed `# @...` comment contract directive(s) "
                f"(first: `{first_stripped}` at line {first_line}), but `--comments` "
                "was not passed; comment contracts were ignored"
            ),
            code="UNPARSED_COMMENT_CONTRACTS",
        )
    )


def verify_file(
    source: Path,
    *,
    cache_dir: Path | None = None,
    include_dirs: list[Path] | None = None,
    mojo_bin: Path | None = None,
    timeout_ms: int = 5000,
    desugar_comments: bool = False,
    target_accelerator: str | None = None,
    collect_facts: bool = False,
    use_cache: bool = True,
) -> VerificationReport:
    """Extract unoptimized LLVM IR from `source` and verify all mover contracts with Z3."""
    compile_src, desugar_res = _prepare_source(
        source, desugar_comments=desugar_comments, cache_dir=cache_dir
    )
    eff_inc_dirs = _with_orig_source_include(source, compile_src, include_dirs)
    ll_path = emit_verify_llvm(
        compile_src,
        cache_dir=cache_dir,
        include_dirs=eff_inc_dirs,
        mojo_bin=mojo_bin,
        target_accelerator=target_accelerator,
        use_cache=use_cache,
        import_root_dir=source.resolve().parent,
    )
    target_src_str = str(compile_src.resolve())
    ir_text = ll_path.read_text(encoding="utf-8")
    vir_module = parse_llvm_ir(ir_text, target_source=target_src_str)
    for sidecar in _sidecar_ll_paths(ll_path):
        side_mod = parse_llvm_ir(sidecar.read_text(encoding="utf-8"), target_source=target_src_str)
        _merge_sidecar_vir(vir_module, side_mod)
    z3_cache = VerificationCache(cache_dir) if use_cache else None
    report = verify_module(
        vir_module, timeout_ms=timeout_ms, collect_facts=collect_facts, cache=z3_cache
    )
    if desugar_res is not None:
        return _remap_report_locs(
            report,
            orig_source=source,
            shadow_source=compile_src,
            desugar=desugar_res,
        )
    _append_unparsed_comment_warnings(report, source)
    return report


def build_verified(
    source: Path,
    output: Path,
    *,
    emit: str = "exe",
    opt_level: int = 3,
    cache_dir: Path | None = None,
    include_dirs: list[Path] | None = None,
    mojo_bin: Path | None = None,
    timeout_ms: int = 5000,
    desugar_comments: bool = False,
    forbid_axioms: bool = False,
    deny_warnings: bool = False,
    target_accelerator: str | None = None,
    use_cache: bool = True,
) -> VerificationReport:
    """Verify `source`, and if obligations pass policy, compile with `MOVER_MODE=assume`."""
    compile_src, desugar_res = _prepare_source(
        source, desugar_comments=desugar_comments, cache_dir=cache_dir
    )
    report = verify_file(
        source,
        cache_dir=cache_dir,
        include_dirs=include_dirs,
        mojo_bin=mojo_bin,
        timeout_ms=timeout_ms,
        desugar_comments=desugar_comments,
        target_accelerator=target_accelerator,
        use_cache=use_cache,
    )
    if not report.passes_policy(forbid_axioms=forbid_axioms, deny_warnings=deny_warnings):
        return report

    src_abs = compile_src.resolve()
    mojo = find_mojo_binary(mojo_bin)
    eff_inc_dirs = _with_orig_source_include(source, compile_src, include_dirs)
    inc_dirs = [default_mojo_include_dir(), *eff_inc_dirs]
    _ = desugar_res

    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(mojo),
        "build",
        f"-O{opt_level}",
        "--emit",
        emit,
        "-D",
        "MOVER_MODE=assume",
    ]
    if target_accelerator:
        cmd.extend(["--target-accelerator", target_accelerator])
    for inc in inc_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.extend([str(src_abs), "-o", str(output)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip() or "mojo build failed"
        raise MojoCompileError(f"verified mojo build failed (exit {proc.returncode}):\n{msg}")
    return report


@dataclass
class LowerReport:
    """Result of `mover lower` (Phase 2A verified LLVM IR lowering + opt/llc)."""

    verification: VerificationReport
    stats: LoweringStats
    output_paths: list[Path]


def _suppress_resolved_lowering_warnings(report: VerificationReport) -> None:
    """Suppress `DIVERGENT_ASSUME` and `PURE_FN_ASSUME` warnings resolved by `ir_lower.py`."""
    if not report.ok or report.proven_facts is None:
        return
    suppressed_div_fns = {
        ("main" if ff.display_name == "__mojo_main_prototype" else ff.display_name)
        for ff in report.proven_facts.functions.values()
        if ff.divergent_ir_lines
    }
    suppressed_pure_fns = {
        ("main" if ff.display_name == "__mojo_main_prototype" else ff.display_name)
        for ff in report.proven_facts.functions.values()
        if ff.is_pure_value_fn
    }
    if suppressed_div_fns or suppressed_pure_fns:
        report.warnings = [
            w
            for w in report.warnings
            if not (
                (w.code == "DIVERGENT_ASSUME" and w.function in suppressed_div_fns)
                or (w.code == "PURE_FN_ASSUME" and w.function in suppressed_pure_fns)
            )
        ]


def lower_verified(
    source: Path,
    output: Path,
    *,
    emit: str = "llvm",
    opt_level: int = 3,
    cache_dir: Path | None = None,
    include_dirs: list[Path] | None = None,
    mojo_bin: Path | None = None,
    timeout_ms: int = 5000,
    desugar_comments: bool = False,
    forbid_axioms: bool = False,
    deny_warnings: bool = False,
    target_accelerator: str | None = None,
    mcpu: str | None = "native",
    loop_unroll: str = "auto",
    use_cache: bool = True,
) -> LowerReport:
    """Verify `source`, apply Phase 2A Z3-proven LLVM IR lowering, and run `opt-22`/`llc-22`.

    Refuses to lower or emit any output if verification or policy fails.
    """
    validate_loop_unroll(loop_unroll)
    if target_accelerator is None:
        validate_host_mcpu(mcpu)
    else:
        validate_mcpu(mcpu)

    emit_mode = "object" if emit == "obj" else emit
    valid_emits = ("llvm", "asm", "object", "shared-lib", "exe")
    if emit_mode not in valid_emits:
        raise ValueError(
            f"Unsupported `mover lower --emit` mode: {emit!r} "
            "(expected one of llvm, asm, object, obj, shared-lib, exe)"
        )
    if target_accelerator and emit_mode in ("object", "shared-lib", "exe"):
        raise ValueError(
            f"Unsupported `mover lower --emit` mode {emit!r} for GPU target "
            f"{target_accelerator!r} (only 'llvm' and 'asm' are supported for GPU targets)"
        )

    compile_src, desugar_res = _prepare_source(
        source, desugar_comments=desugar_comments, cache_dir=cache_dir
    )
    eff_inc_dirs = _with_orig_source_include(source, compile_src, include_dirs)
    ll_path = emit_verify_llvm(
        compile_src,
        cache_dir=cache_dir,
        include_dirs=eff_inc_dirs,
        mojo_bin=mojo_bin,
        target_accelerator=target_accelerator,
        use_cache=use_cache,
        import_root_dir=source.resolve().parent,
    )
    target_src_str = str(compile_src.resolve())
    sidecars = _sidecar_ll_paths(ll_path)

    # Parse host IR + GPU sidecars into a unified VIRModule for sound verification + fact export.
    host_ir = ll_path.read_text(encoding="utf-8")
    vir_module = parse_llvm_ir(host_ir, target_source=target_src_str)
    for sidecar in sidecars:
        side_mod = parse_llvm_ir(sidecar.read_text(encoding="utf-8"), target_source=target_src_str)
        _merge_sidecar_vir(vir_module, side_mod)

    z3_cache = VerificationCache(cache_dir) if use_cache else None
    report = verify_module(vir_module, timeout_ms=timeout_ms, collect_facts=True, cache=z3_cache)
    if desugar_res is not None:
        report = _remap_report_locs(
            report,
            orig_source=source,
            shadow_source=compile_src,
            desugar=desugar_res,
        )
    else:
        _append_unparsed_comment_warnings(report, source)

    _suppress_resolved_lowering_warnings(report)

    agg_stats = LoweringStats()
    if not report.passes_policy(forbid_axioms=forbid_axioms, deny_warnings=deny_warnings):
        return LowerReport(verification=report, stats=agg_stats, output_paths=[])

    facts = report.proven_facts or ProvenModuleFacts()
    output.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def _lower_and_opt(raw_ir: str, *, accel: str | None) -> str:
        eff_mcpu = None if accel else mcpu
        lowered = lower_llvm_ir(raw_ir, facts, mcpu=eff_mcpu, loop_unroll=loop_unroll)
        agg_stats.merge(lowered.stats)
        verify_llvm_ir_syntax(lowered.ir_text)
        return optimize_llvm_ir(lowered.ir_text, opt_level=opt_level, mcpu=eff_mcpu)

    def _process_text(raw_ir: str, *, accel: str | None) -> str:
        opt_ir = _lower_and_opt(raw_ir, accel=accel)
        if emit_mode == "asm":
            return compile_llvm_ir_to_asm(
                opt_ir,
                opt_level=opt_level,
                target_accelerator=accel,
                mcpu=None if accel else mcpu,
            )
        return opt_ir

    if emit_mode == "object":
        opt_ir = _lower_and_opt(host_ir, accel=None)
        compile_llvm_ir_to_object(opt_ir, output, opt_level=opt_level, mcpu=mcpu)
        written.append(output)
    elif emit_mode in ("shared-lib", "exe"):
        try:
            lib_dir = find_modular_lib_dir()
        except FileNotFoundError as exc:
            raise IRLoweringError(str(exc)) from exc
        opt_ir = _lower_and_opt(host_ir, accel=None)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp_dir:
            obj_path = Path(tmp_dir) / f"{output.stem}.o"
            compile_llvm_ir_to_object(opt_ir, obj_path, opt_level=opt_level, mcpu=mcpu)
            link_object_with_mojo_rt(
                obj_path,
                output,
                lib_dir=lib_dir,
                shared=(emit_mode == "shared-lib"),
            )
        written.append(output)
    elif target_accelerator and sidecars:
        if len(sidecars) == 1:
            rendered = _process_text(
                sidecars[0].read_text(encoding="utf-8"), accel=target_accelerator
            )
            output.write_text(rendered, encoding="utf-8")
            written.append(output)
        else:
            asm_ext = ".s" if target_accelerator.startswith("gfx") else ".ptx"
            ext = asm_ext if emit_mode == "asm" else ".ll"
            prefix = f"{ll_path.stem}_"
            combined_parts: list[str] = []
            for sidecar in sidecars:
                slug = (
                    sidecar.stem.removeprefix(prefix).removesuffix(".nvptx").removesuffix(".amdgpu")
                )
                rendered = _process_text(
                    sidecar.read_text(encoding="utf-8"), accel=target_accelerator
                )
                out_p = output.parent / f"{output.stem}_{slug}{ext}"
                out_p.write_text(rendered, encoding="utf-8")
                written.append(out_p)
                combined_parts.append(f"// === {slug} ===\n{rendered}")
            output.write_text("\n".join(combined_parts), encoding="utf-8")
    else:
        rendered = _process_text(host_ir, accel=None)
        output.write_text(rendered, encoding="utf-8")
        written.append(output)

    return LowerReport(verification=report, stats=agg_stats, output_paths=written)


def _make_shadow_loc_remapper(
    *,
    orig_source: Path,
    shadow_source: Path,
    desugar: DesugarResult,
) -> tuple[str, Callable[[SourceLoc | None], SourceLoc | None]]:
    orig_resolved = orig_source.resolve()
    orig_str = str(orig_resolved)
    shadow_str = str(shadow_source.resolve())
    try:
        orig_lines = orig_resolved.read_text(encoding="utf-8").splitlines()
    except OSError:
        orig_lines = []
    shadow_lines = desugar.source.splitlines()

    def remap(loc: SourceLoc | None) -> SourceLoc | None:
        if loc is None:
            return None
        if loc.file == shadow_str or loc.file.endswith(shadow_source.name):
            mapped_line = desugar.line_map.get(loc.line, loc.line)
            mapped_col = loc.column
            if (
                loc.column > 0
                and 1 <= mapped_line <= len(orig_lines)
                and 1 <= loc.line <= len(shadow_lines)
            ):
                mapped_col = _remap_column(
                    orig_lines[mapped_line - 1],
                    shadow_lines[loc.line - 1],
                    loc.column,
                )
            return SourceLoc(file=orig_str, line=mapped_line, column=mapped_col)
        return loc

    return orig_str, remap


def _remap_vir_module_locs(
    vir_module: VIRModule,
    *,
    orig_source: Path,
    shadow_source: Path,
    desugar: DesugarResult,
) -> None:
    """Remap `SourceLoc` entries on `vir_module` back to `orig_source` in place.

    Ensures `extract_mojo_param_names(fn.loc)` and `read_source_line(loc)` read from the
    live original `.mojo` file even if Mojo's internal compiler cache emits a `!DIFile`
    referencing a deleted temporary directory from an earlier invocation.
    """
    orig_str, remap = _make_shadow_loc_remapper(
        orig_source=orig_source,
        shadow_source=shadow_source,
        desugar=desugar,
    )
    vir_module.source_file = orig_str
    for fn in vir_module.functions.values():
        fn.loc = remap(fn.loc)
        for blk in fn.blocks:
            blk.instructions = [
                replace(inst, loc=remap(inst.loc)) if inst.loc is not None else inst
                for inst in blk.instructions
            ]
            if blk.terminator is not None and blk.terminator.loc is not None:
                blk.terminator = replace(blk.terminator, loc=remap(blk.terminator.loc))


def _remap_suggest_report_locs(
    report: SuggestReport,
    *,
    orig_source: Path,
    shadow_source: Path,
    desugar: DesugarResult,
) -> SuggestReport:
    orig_str, remap = _make_shadow_loc_remapper(
        orig_source=orig_source,
        shadow_source=shadow_source,
        desugar=desugar,
    )

    remapped_suggestions: list[ContractSuggestion] = []
    for s in report.suggestions:
        new_loc = remap(s.loc)
        new_fn_loc = remap(s.fn_loc)
        new_snippet = read_source_line(new_loc) if new_loc is not None else s.snippet
        remapped_suggestions.append(
            ContractSuggestion(
                category=s.category,
                function=s.function,
                loc=new_loc,
                fn_loc=new_fn_loc,
                ir_line=s.ir_line,
                snippet=new_snippet,
                contract_comment=s.contract_comment,
                contract_mojo=s.contract_mojo,
                reason=s.reason,
                expected_unlock=s.expected_unlock,
                trust_note=s.trust_note,
            )
        )

    return SuggestReport(
        source_file=orig_str,
        functions_scanned=list(report.functions_scanned),
        suggestions=remapped_suggestions,
        already_proven_summary=dict(report.already_proven_summary),
    )


def suggest_file(
    source: Path,
    *,
    cache_dir: Path | None = None,
    include_dirs: list[Path] | None = None,
    mojo_bin: Path | None = None,
    timeout_ms: int = 5000,
    target_accelerator: str | None = None,
    desugar_comments: bool = False,
) -> SuggestReport:
    """Read-only contract discovery on `source` (cleans up any temporary compilation artifacts)."""
    src_abs = source.resolve()
    if not src_abs.exists():
        raise FileNotFoundError(f"Mojo source file not found: {src_abs}")

    def _run_in_dir(work_dir: Path) -> SuggestReport:
        compile_src, desugar_res = _prepare_source(
            src_abs, desugar_comments=desugar_comments, cache_dir=work_dir
        )
        eff_inc_dirs = _with_orig_source_include(src_abs, compile_src, include_dirs)
        ll_path = emit_verify_llvm(
            compile_src,
            cache_dir=work_dir,
            include_dirs=eff_inc_dirs,
            mojo_bin=mojo_bin,
            target_accelerator=target_accelerator,
            import_root_dir=src_abs.parent,
        )
        target_src_str = str(compile_src.resolve())
        ir_text = ll_path.read_text(encoding="utf-8")
        vir_module = parse_llvm_ir(ir_text, target_source=target_src_str)
        for sidecar in _sidecar_ll_paths(ll_path):
            side_mod = parse_llvm_ir(
                sidecar.read_text(encoding="utf-8"), target_source=target_src_str
            )
            _merge_sidecar_vir(vir_module, side_mod)

        if desugar_res is not None:
            _remap_vir_module_locs(
                vir_module,
                orig_source=src_abs,
                shadow_source=compile_src,
                desugar=desugar_res,
            )

        v_report = verify_module(vir_module, timeout_ms=timeout_ms, collect_facts=True)
        s_report = suggest_contracts_for_module(
            vir_module,
            source_file=str(src_abs),
            timeout_ms=timeout_ms,
            report=v_report,
        )
        if desugar_res is not None:
            return _remap_suggest_report_locs(
                s_report,
                orig_source=src_abs,
                shadow_source=compile_src,
                desugar=desugar_res,
            )
        return s_report

    if cache_dir is not None:
        return _run_in_dir(cache_dir)

    with tempfile.TemporaryDirectory(prefix="mover_suggest_") as tmp_dir:
        return _run_in_dir(Path(tmp_dir))

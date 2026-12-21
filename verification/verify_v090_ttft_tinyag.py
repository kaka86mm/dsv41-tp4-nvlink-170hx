#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unified verifier for v0.9.0 Track W1.

CPU selftest:
  * `patch_lmcache_shortcircuit.py` apply / idempotency / --check / --dry-run
    / --revert / malformed-marker rejection / mode preservation / py_compile;
    mocked `build_connector_meta` skip (env=1) and non-skip (env unset/0);
  * `patch_v090_tiny_ag.py` apply / idempotency / --check / --dry-run /
    --revert / malformed-marker rejection / mode preservation / py_compile;
    static CUDA/Python checks; mocked `should_host_ag` and `host_all_gather`
    dispatch (tiny non-16B vs 16B-aligned, non-contiguous, env disable).

GPU test (launched with `torchrun --nproc_per_node=4`):
  * `flat_ag_4_bytes` / `flat_ag_4` bit-exactness across arbitrary byte counts
    and `float32 (C, 2)` shapes, plus non-contiguous inputs;
  * CUDA Graph capture + 40x replay;
  * interleaved 16B/non-16B gathers verifying `seq_ag_flat` uniformity;
  * latency A/B vs `torch.distributed.all_gather` at C = 1, 3, 5, 8, 32.

Usage:
  python3 opt20pct/verify_v090_ttft_tinyag.py --cpu-selftest
  torchrun --nproc_per_node=4 opt20pct/verify_v090_ttft_tinyag.py --gpu-test
"""

from __future__ import annotations

import argparse
import ast
import copy
import os
import py_compile
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)
LMC_NAME = "lmcache_mp_connector.py"
HOST_NAME = "host_shm_all_reduce.py"
LMC_PATCHER = HERE / "patch_lmcache_shortcircuit.py"
TINY_PATCHER = HERE / "patch_v090_tiny_ag.py"

LMC_TAG1 = "LMCACHE_LOCAL_SHORT_CIRCUIT_PATCH"
LMC_TAG2 = "V090_LMCACHE_SKIP_ALLOC_REPORT"
TINY_TAG = "V090_TINY_AG"
TINY_BYTES = (1, 4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 72, 248, 256, 1000, 4096)
FLOAT_CS = (1, 2, 3, 5, 7, 8, 32)


class Checks:
    def __init__(self) -> None:
        self.passed = 0

    def ok(self, cond, msg: str) -> None:
        if not cond:
            raise AssertionError(msg)
        self.passed += 1
        print(f"   ok  {msg}")

    def eq(self, got, want, msg: str) -> None:
        if got != want:
            raise AssertionError(f"{msg}: got {got!r}, want {want!r}")
        self.passed += 1
        print(f"   ok  {msg}")


def _run_py(script: Path, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def _tmp_compile(path: Path, tag: str) -> None:
    with tempfile.TemporaryDirectory(prefix="v090_pyc_") as td:
        py_compile.compile(
            str(path), cfile=str(Path(td) / (tag + ".pyc")), doraise=True
        )


def _compile_text(text: str, name: str) -> None:
    with tempfile.TemporaryDirectory(prefix="v090_text_pyc_") as td:
        p = Path(td) / name
        p.write_text(text, encoding="utf-8")
        py_compile.compile(str(p), cfile=str(p) + "c", doraise=True)


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def _set_env(key: str, value: str | None) -> str | None:
    old = os.environ.get(key)
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value
    return old


class _StripAnnotations(ast.NodeTransformer):
    def visit_arg(self, node: ast.arg):
        node.annotation = None
        node.type_comment = None
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        node.returns = None
        node.type_comment = None
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        node.returns = None
        node.type_comment = None
        return self.generic_visit(node)


def _extract_methods(
    text: str, class_name: str, names: list[str], ns: dict
) -> dict:
    tree = ast.parse(text)
    cls = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name),
        None,
    )
    if cls is None:
        raise AssertionError(f"class {class_name} not found")
    selected = []
    for node in cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            fnode = copy.deepcopy(node)
            fnode.decorator_list = []
            selected.append(fnode)
    if len(selected) != len(names):
        raise AssertionError(
            f"expected methods {names}, found {[n.name for n in selected]}"
        )
    mod = ast.Module(body=selected, type_ignores=[])
    mod = _StripAnnotations().visit(mod)
    ast.fix_missing_locations(mod)
    exec(compile(mod, "<extracted_methods>", "exec"), ns)
    return {name: ns[name] for name in names}


# ---------------------------------------------------------------------------
# 1. lmcache patcher tests
# ---------------------------------------------------------------------------
def test_lmcache_patcher(c: Checks, overlays: Path, td: Path) -> str:
    print("\n== 1. patch_lmcache_shortcircuit.py")
    _tmp_compile(LMC_PATCHER, "pl")

    src = td / LMC_NAME
    out_dir = td / "lmc_out"
    out_dir.mkdir()
    out = out_dir / LMC_NAME
    shutil.copyfile(overlays / LMC_NAME, src)
    _rev = _run_py(LMC_PATCHER, ["--src", str(src), "--revert"])
    c.eq(_rev.returncode, 0, "lmcache prepare clean unpatched temp base")
    os.chmod(src, 0o751)
    orig = src.read_text(encoding="utf-8")
    orig_region1 = f"{LMC_TAG1}:" in orig

    r = _run_py(LMC_PATCHER, ["--src", str(src), "--output", str(out), "--dry-run"])
    c.eq(r.returncode, 0, "lmcache --dry-run exit 0")
    c.ok(not out.exists(), "lmcache --dry-run writes nothing")
    c.eq(src.read_text(encoding="utf-8"), orig, "lmcache --dry-run leaves source unchanged")

    r = _run_py(LMC_PATCHER, ["--src", str(src), "--output", str(out)])
    c.eq(r.returncode, 0, f"lmcache apply --src/--output: {r.stderr or r.stdout}")
    c.eq(src.read_text(encoding="utf-8"), orig, "lmcache --output leaves source untouched")
    c.eq(_mode(out), 0o751, "lmcache preserves mode (0o751)")
    patched = out.read_text(encoding="utf-8")
    c.ok(patched != orig, "lmcache patched output differs")
    _tmp_compile(out, "lmcache_out")
    c.ok("import os\n" in patched, "lmcache has import os")
    for name in ("import_os", "local_covered_guard", "skip_end_session"):
        c.eq(
            patched.count(f"{LMC_TAG1}:{name} BEGIN"),
            1,
            f"lmcache Region 1 {name} BEGIN once (no duplication)",
        )
        c.eq(
            patched.count(f"{LMC_TAG1}:{name} END"),
            1,
            f"lmcache Region 1 {name} END once (no duplication)",
        )
    c.eq(
        patched.count(f"{LMC_TAG2} BEGIN"),
        1,
        "lmcache Region 2 BEGIN once",
    )
    c.eq(
        patched.count(f"{LMC_TAG2} END"),
        1,
        "lmcache Region 2 END once",
    )
    c.ok(
        "VLLM_LMCACHE_SKIP_LOCAL_COVERED_LOOKUP" in patched,
        "lmcache Region 1 env gate present",
    )
    c.ok(
        'os.environ.get("VLLM_LMCACHE_SKIP_BLOCK_ALLOC_REPORT", "0").strip() != "1"'
        in patched,
        "lmcache Region 2 env gate present",
    )
    r = _run_py(LMC_PATCHER, ["--src", str(out), "--check"])
    c.eq(r.returncode, 0, "lmcache --check passes after apply")
    r = _run_py(LMC_PATCHER, ["--src", str(out)])
    c.eq(r.returncode, 0, "lmcache second apply exit 0")
    c.eq(out.read_text(encoding="utf-8"), patched, "lmcache second apply byte-idempotent")

    # Upgrading an already Region-1-patched source without duplicating Region 1.
    if orig_region1:
        c.eq(
            patched.count(f"{LMC_TAG1}:import_os BEGIN"),
            1,
            "Region 1 upgrade did not duplicate import_os",
        )
    # Stale Region 2 upgrade.
    stale = patched.replace(
        'os.environ.get("VLLM_LMCACHE_SKIP_BLOCK_ALLOC_REPORT", "0").strip() != "1"',
        "True",
        1,
    )
    c.ok(stale != patched, "built stale Region 2 copy")
    stale_dir = td / "lmc_stale"
    stale_dir.mkdir()
    stale_p = stale_dir / LMC_NAME
    stale_p.write_text(stale, encoding="utf-8")
    r = _run_py(LMC_PATCHER, ["--src", str(stale_p), "--check"])
    c.ok(r.returncode != 0, "lmcache stale Region 2 fails --check")
    r = _run_py(LMC_PATCHER, ["--src", str(stale_p)])
    c.eq(r.returncode, 0, "lmcache stale upgrade exits 0")
    c.eq(stale_p.read_text(encoding="utf-8"), patched, "lmcache stale block upgraded")

    # Malformed marker rejection.
    bad_missing_end = patched.replace(
        f"        # <<< {LMC_TAG2} END\n", "", 1
    )
    bad_dup_begin = patched.replace(
        f"        # >>> {LMC_TAG2} BEGIN\n",
        f"        # >>> {LMC_TAG2} BEGIN\n        # >>> {LMC_TAG2} BEGIN\n",
        1,
    )
    bad_region1 = patched.replace(
        f"        # <<< {LMC_TAG1}:local_covered_guard END\n", "", 1
    )
    for idx, bad in enumerate((bad_missing_end, bad_dup_begin, bad_region1)):
        c.ok(bad != patched, f"built malformed lmcache copy {idx}")
        bad_dir = td / f"lmc_bad_{idx}"
        bad_dir.mkdir()
        bad_p = bad_dir / LMC_NAME
        bad_p.write_text(bad, encoding="utf-8")
        r = _run_py(LMC_PATCHER, ["--src", str(bad_p), "--dry-run"])
        c.ok(r.returncode != 0, f"lmcache malformed marker {idx} rejected")

    # Revert, --revert --check, idempotent revert.
    rev_dir = td / "lmc_revert"
    rev_dir.mkdir()
    rev_p = rev_dir / LMC_NAME
    shutil.copyfile(out, rev_p)
    os.chmod(rev_p, 0o751)
    r = _run_py(LMC_PATCHER, ["--src", str(rev_p), "--revert"])
    c.eq(r.returncode, 0, f"lmcache --revert exit 0: {r.stderr or r.stdout}")
    reverted = rev_p.read_text(encoding="utf-8")
    c.ok(LMC_TAG1 not in reverted, "lmcache revert removed Region 1 markers")
    c.ok(LMC_TAG2 not in reverted, "lmcache revert removed Region 2 markers")
    c.ok("VLLM_LMCACHE_SKIP_BLOCK_ALLOC_REPORT" not in reverted,
         "lmcache revert removed Region 2 gate")
    c.ok(
        "        self._report_block_allocation_deltas(scheduler_output)\n"
        in reverted,
        "lmcache revert restored unconditional report call",
    )
    c.ok(
        "        self.scheduler_adapter.end_session(request.request_id)\n"
        in reverted,
        "lmcache revert restored end_session call",
    )
    c.eq(_mode(rev_p), 0o751, "lmcache revert preserves mode")
    _tmp_compile(rev_p, "lmcache_revert")
    r = _run_py(LMC_PATCHER, ["--src", str(rev_p), "--revert", "--check"])
    c.eq(r.returncode, 0, "lmcache --revert --check passes")
    r = _run_py(LMC_PATCHER, ["--src", str(rev_p), "--revert"])
    c.eq(r.returncode, 0, "lmcache second revert exit 0")
    c.eq(rev_p.read_text(encoding="utf-8"), reverted, "lmcache revert idempotent")

    # Re-apply after revert restores canonical bytes.
    r = _run_py(LMC_PATCHER, ["--src", str(rev_p)])
    c.eq(r.returncode, 0, "lmcache re-apply after revert exit 0")
    c.eq(rev_p.read_text(encoding="utf-8"), patched, "lmcache re-apply canonical")

    # overlays-dir mode on a fresh copy.
    ovr = td / "lmc_ovr"
    ovr.mkdir()
    shutil.copyfile(overlays / LMC_NAME, ovr / LMC_NAME)
    r = _run_py(LMC_PATCHER, ["--overlays-dir", str(ovr)])
    c.eq(r.returncode, 0, "lmcache --overlays-dir applies")
    r = _run_py(LMC_PATCHER, ["--overlays-dir", str(ovr), "--check"])
    c.eq(r.returncode, 0, "lmcache --overlays-dir --check passes")
    r = _run_py(LMC_PATCHER, ["--overlays-dir", str(ovr), "--revert"])
    c.eq(r.returncode, 0, "lmcache --overlays-dir --revert applies")
    r = _run_py(LMC_PATCHER, ["--overlays-dir", str(ovr), "--check"])
    c.ok(r.returncode != 0, "lmcache --check fails on reverted file")
    r = _run_py(LMC_PATCHER, ["--overlays-dir", str(ovr), "--revert", "--check"])
    c.eq(r.returncode, 0, "lmcache --overlays-dir --revert --check passes")
    return patched


def test_lmcache_build_meta_mock(c: Checks, patched: str) -> None:
    print("\n== 2. mocked build_connector_meta skip / non-skip")

    class FakeMeta:
        def __init__(self):
            self.need_flush_before_forward = None

        def __len__(self):
            return 0

    class FakeLogger:
        def debug(self, *args, **kwargs):
            pass

    ns = {
        "os": os,
        "LMCacheMPConnectorMetadata": FakeMeta,
        "_has_preemption_reqs": lambda scheduler_output: False,
        "logger": FakeLogger(),
    }
    fn = _extract_methods(
        patched, "LMCacheMPConnector", ["build_connector_meta"], ns
    )["build_connector_meta"]

    class DummyConn:
        def __init__(self):
            self.processed = []
            self.reported = []

        def _process_retrieve_requests(self, metadata):
            self.processed.append("retrieve")

        def _process_new_requests(self, scheduler_output, metadata):
            self.processed.append("new")

        def _process_cached_requests(self, scheduler_output, metadata):
            self.processed.append("cached")

        def _report_block_allocation_deltas(self, scheduler_output):
            self.reported.append(scheduler_output)

    key = "VLLM_LMCACHE_SKIP_BLOCK_ALLOC_REPORT"
    old = os.environ.get(key)
    try:
        for val, should_skip in (
            (None, False),
            ("0", False),
            ("true", False),
            ("", False),
            ("1", True),
            (" 1 ", True),
        ):
            _set_env(key, val)
            conn = DummyConn()
            method = fn.__get__(conn)
            sched = object()
            meta = method(sched)
            c.ok(isinstance(meta, FakeMeta), f"build_connector_meta returns meta (env={val!r})")
            c.eq(conn.processed, ["retrieve", "new", "cached"],
                 f"build_connector_meta still processes requests (env={val!r})")
            if should_skip:
                c.eq(conn.reported, [],
                     f"build_connector_meta skips report (env={val!r})")
            else:
                c.eq(conn.reported, [sched],
                     f"build_connector_meta reports deltas (env={val!r})")
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


# ---------------------------------------------------------------------------
# 3. Tiny-AG patcher tests + static & mocked Python dispatch
# ---------------------------------------------------------------------------
def test_tiny_ag_patcher(c: Checks, overlays: Path, td: Path) -> str:
    print("\n== 3. patch_v090_tiny_ag.py")
    _tmp_compile(TINY_PATCHER, "pv")

    src_file = overlays / HOST_NAME
    raw_current = src_file.read_text(encoding="utf-8")
    sys.path.insert(0, str(HERE))
    import patch_v090_tiny_ag as pv  # type: ignore

    original = (
        pv.revert_text(raw_current)
        if f">>> {TINY_TAG}:" in raw_current
        else raw_current
    )
    canonical = pv.patch_text(original)
    c.ok(canonical != original, "patch_text changes original")
    c.eq(pv.patch_text(canonical), canonical, "patch_text idempotent")
    c.eq(pv.revert_text(canonical), original, "revert_text byte-exact")

    tdir = td / "tiny_ovr"
    tdir.mkdir()
    target = tdir / HOST_NAME
    target.write_text(original, encoding="utf-8")
    os.chmod(target, 0o751)

    r = _run_py(TINY_PATCHER, ["--overlays-dir", str(tdir), "--dry-run"])
    c.eq(r.returncode, 0, "tiny-ag --dry-run exit 0")
    c.eq(target.read_text(encoding="utf-8"), original, "tiny-ag --dry-run unchanged")
    c.eq(sorted(p.name for p in tdir.iterdir() if p.is_file()), [HOST_NAME],
         "tiny-ag --dry-run leaves no scratch files")
    r = _run_py(TINY_PATCHER, ["--overlays-dir", str(tdir), "--check"])
    c.ok(r.returncode != 0, "tiny-ag --check fails before patch")

    r = _run_py(TINY_PATCHER, ["--overlays-dir", str(tdir)])
    c.eq(r.returncode, 0, f"tiny-ag apply: {r.stderr or r.stdout}")
    patched = target.read_text(encoding="utf-8")
    c.eq(patched, canonical, "CLI apply matches patch_text")
    c.eq(_mode(target), 0o751, "tiny-ag preserves mode (0o751)")
    _tmp_compile(target, "host_patched")
    for region in ("kernel", "launch", "py_route"):
        c.eq(patched.count(f"{TINY_TAG}:{region} BEGIN"), 1,
             f"tiny-ag {region} BEGIN once")
        c.eq(patched.count(f"{TINY_TAG}:{region} END"), 1,
             f"tiny-ag {region} END once")

    r = _run_py(TINY_PATCHER, ["--overlays-dir", str(tdir), "--check"])
    c.eq(r.returncode, 0, f"tiny-ag --check passes: {r.stderr}")
    r = _run_py(TINY_PATCHER, ["--overlays-dir", str(tdir)])
    c.eq(r.returncode, 0, "tiny-ag second apply exit 0")
    c.eq(target.read_text(encoding="utf-8"), patched, "tiny-ag second apply idempotent")

    # Stale upgrade.
    stale = patched.replace("st_cg_4(&mine_u32[w], v);", "STALE_BODY;", 1)
    c.ok(stale != patched, "built stale tiny-ag copy")
    target.write_text(stale, encoding="utf-8")
    r = _run_py(TINY_PATCHER, ["--overlays-dir", str(tdir), "--check"])
    c.ok(r.returncode != 0, "tiny-ag stale fails --check")
    r = _run_py(TINY_PATCHER, ["--overlays-dir", str(tdir)])
    c.eq(r.returncode, 0, f"tiny-ag stale upgrade: {r.stderr}")
    c.eq(target.read_text(encoding="utf-8"), patched, "tiny-ag stale canonical")

    # Malformed markers.
    malformed = {
        "missing_end": patched.replace(
            f"// <<< {TINY_TAG}:kernel END\n", "", 1
        ),
        "duplicate_begin": patched.replace(
            f"// >>> {TINY_TAG}:kernel BEGIN\n",
            f"// >>> {TINY_TAG}:kernel BEGIN\n// >>> {TINY_TAG}:kernel BEGIN\n",
            1,
        ),
        "unknown": patched.replace(
            f"{TINY_TAG}:launch BEGIN", f"{TINY_TAG}:unknown BEGIN", 1
        ),
        "wrong_prefix": patched.replace(
            f"    # >>> {TINY_TAG}:py_route BEGIN",
            f"    // >>> {TINY_TAG}:py_route BEGIN",
            1,
        ),
        "arrow_kind": patched.replace(
            f"// >>> {TINY_TAG}:kernel BEGIN",
            f"// <<< {TINY_TAG}:kernel BEGIN",
            1,
        ),
    }
    for name, bad_text in malformed.items():
        c.ok(bad_text != patched, f"built malformed tiny-ag {name}")
        try:
            pv.patch_text(bad_text)
        except pv.PatchError:
            c.ok(True, f"tiny-ag malformed {name} rejected")
        else:
            c.ok(False, f"tiny-ag malformed {name} accepted")
        bad_file = tdir / HOST_NAME
        saved = bad_file.read_text(encoding="utf-8")
        try:
            bad_file.write_text(bad_text, encoding="utf-8")
            r = _run_py(TINY_PATCHER, ["--overlays-dir", str(tdir), "--dry-run"])
            c.ok(r.returncode != 0, f"tiny-ag CLI rejects malformed {name}")
        finally:
            bad_file.write_text(saved, encoding="utf-8")

    # Revert.
    r = _run_py(TINY_PATCHER, ["--overlays-dir", str(tdir), "--revert"])
    c.eq(r.returncode, 0, f"tiny-ag revert: {r.stderr or r.stdout}")
    c.eq(target.read_text(encoding="utf-8"), original, "tiny-ag revert byte-exact")
    c.eq(_mode(target), 0o751, "tiny-ag revert preserves mode")
    r = _run_py(TINY_PATCHER, ["--overlays-dir", str(tdir), "--revert", "--check"])
    c.eq(r.returncode, 0, "tiny-ag --revert --check passes")
    r = _run_py(TINY_PATCHER, ["--overlays-dir", str(tdir), "--revert"])
    c.eq(r.returncode, 0, "tiny-ag second revert exit 0")
    c.eq(target.read_text(encoding="utf-8"), original, "tiny-ag revert idempotent")

    # Standalone patcher --cpu-selftest.
    r = _run_py(TINY_PATCHER, ["--cpu-selftest", "--overlays-dir", str(overlays)])
    c.eq(r.returncode, 0, f"patch_v090_tiny_ag.py --cpu-selftest: {r.stderr or r.stdout}")

    # Static CUDA/Python checks on patched text.
    k_start = patched.index(f"// >>> {TINY_TAG}:kernel BEGIN")
    k_end = patched.index(f"// <<< {TINY_TAG}:kernel END")
    kernel = patched[k_start:k_end]
    l_start = patched.index(f"// >>> {TINY_TAG}:launch BEGIN")
    l_end = patched.index(f"// <<< {TINY_TAG}:launch END")
    launch = patched[l_start:l_end]
    p_start = patched.index(f"# >>> {TINY_TAG}:py_route BEGIN")
    p_end = patched.index(f"# <<< {TINY_TAG}:py_route END")
    py_route = patched[p_start:p_end]
    flat_ag_pos = patched.index("__global__ void __launch_bounds__(512, 2)\nflat_ag_4(")
    bytes_pos = patched.index("flat_ag_4_bytes(const uint8_t*")
    stage_pos = patched.index("ag_stage1_nv12(")
    c.ok(flat_ag_pos < bytes_pos < stage_pos,
         "flat_ag_4_bytes placed after flat_ag_4 before ag_stage1_nv12")
    c.ok("__launch_bounds__(256, 2)" in kernel, "bytes kernel launch bounds 256,2")
    c.ok("int64_t nbytes" in kernel and "ag_flat_slot" in kernel,
         "bytes kernel takes nbytes and slot")
    c.ok("seq_ag_flat[0]" in kernel and "ag_flat_arr[p][rank]" in kernel,
         "bytes kernel shares seq_ag_flat/ag_flat_arr protocol")
    c.ok("record_err(h0, rank, gen)" in kernel and "spin_eq(" in kernel,
         "bytes kernel keeps timeout/error handling")
    c.ok("st_cg_4(" in kernel, "bytes kernel uses coalesced 32-bit st_cg_4")
    c.ok("st.global.cg.u8" not in kernel and "st_cg_2(" not in kernel,
         "bytes kernel avoids PTX u8 stores")
    c.ok("cudaMalloc" not in kernel and "malloc(" not in kernel and "new " not in kernel,
         "bytes kernel does zero allocations")
    c.ok("const int64_t nwords = (nbytes + 3) >> 2;" in kernel,
         "bytes kernel packs tail bytes into 32-bit words")
    c.ok("nbytes > 0 && nbytes <= ag_flat_slot" in launch,
         "launcher checks bounds")
    c.ok("flat_ag_4<<<1, 512" in launch and "flat_ag_4_bytes<<<1, 256" in launch,
         "launcher dispatches 16B path vs byte path")
    c.ok("(nbytes % 16 == 0)" in launch, "launcher checks 16B multiple")
    c.ok("at::empty" not in launch and "torch::empty" not in launch,
         "launcher allocates nothing")
    c.ok('VLLM_HIER_AG_TINY_BYTES", "1"' in py_route,
         "py route has VLLM_HIER_AG_TINY_BYTES default 1")
    c.ok("nbytes > self.hier_ag_flat_max or (nbytes % 16) == 0" in py_route,
         "py route skips _aligned for non-16B tiny payloads")
    c.ok("if not inp.is_contiguous():" in py_route,
         "host_all_gather normalizes non-contiguous input")

    # Ensure real overlay untouched.
    c.eq(src_file.read_text(encoding="utf-8"), raw_current,
         "real host_shm_all_reduce.py untouched")
    return patched


def test_tiny_ag_mock(c: Checks, patched: str) -> None:
    print("\n== 4. mocked should_host_ag / host_all_gather dispatch")

    class FakeTensor:
        def __init__(
            self,
            numel,
            esize,
            shape=None,
            *,
            cuda=True,
            contiguous=True,
            dtype="f32",
            device="cuda",
            tag="inp",
        ):
            self._numel = int(numel)
            self._esize = int(esize)
            self.shape = tuple(shape if shape is not None else (numel,))
            self._cuda = cuda
            self._contig = contiguous
            self.dtype = dtype
            self.device = device
            self.tag = tag
            self.contiguous_calls = 0

        @property
        def is_cuda(self):
            return self._cuda

        def numel(self):
            return self._numel

        def element_size(self):
            return self._esize

        def is_contiguous(self):
            return self._contig

        def contiguous(self):
            self.contiguous_calls += 1
            return FakeTensor(
                self._numel,
                self._esize,
                self.shape,
                cuda=self._cuda,
                contiguous=True,
                dtype=self.dtype,
                device=self.device,
                tag=self.tag + "_contig",
            )

        def dim(self):
            return len(self.shape)

    class FakeTorch:
        @staticmethod
        def empty(shape, dtype=None, device=None):
            n = 1
            for d in shape:
                n *= int(d)
            esize = 4 if dtype in (None, "f32", "float32") else 1
            return FakeTensor(
                n, esize, tuple(shape), contiguous=True, dtype=dtype,
                device=device, tag="out",
            )

    class FakeMod:
        def __init__(self):
            self.flat_calls = []
            self.h1_calls = []
            self.dma_calls = []

        def launch_ag_flat(self, *args):
            self.flat_calls.append(args)

        def launch_ag_h1(self, *args):
            self.h1_calls.append(args)

        def launch_ag_dma(self, *args):
            self.dma_calls.append(args)

    class DummyConn:
        def __init__(self):
            self.disabled = False
            self._hier_mode = True
            self.hier_ag_flat_max = 48 * 1024
            self.hier_ag_max = 4 * 1024 * 1024
            self.hier_ag_h1 = True
            self.hier_ag_h1_max = 2 * 1024 * 1024
            self.world_size = 4
            self.rank = 1
            self._hier_local_ipc = 11
            self._hier_peer_ipc = 22
            self._hier_host_devs = (33, 44)
            self._hier_seq_ag_flat = 55
            self.hier_ipc_ag_flat_base = 66
            self.hier_host_ag_flat_base = 77
            self.hier_ag_flat_slot_bytes = 65536
            self.spin_cycles = 123
            self._hier_my_host_dev = 88
            self._hier_peer_host_dev = 99
            self._hier_seq_ag_h1 = 111
            self.hier_ipc_ag_h1_base = 222
            self.hier_host_ag_h1_base = 333
            self.hier_ag_h1_blocks = 16
            self._hier_my_host_ptr = 444
            self._hier_peer_host_ptr = 555
            self._hier_seq_ag_dma = 666
            self.hier_ipc_ag_dma_base = 777
            self.hier_host_ag_dma_base = 888
            self.hier_ag_dma_slot_bytes = 4096
            self.hier_ag_blocks = 8
            self._hier_h2d_stream = 999
            self._hier_ev_rs = 1010
            self._hier_ev_h2d = 1111
            self.calls = 0
            self.check_every = 1000000
            self.mod = FakeMod()
            self.aligned_calls = []
            self.aligned_return = None

        def _aligned(self, t):
            self.aligned_calls.append(t)
            return t if self.aligned_return is None else self.aligned_return

        def _check_error_flags(self):
            pass

    ns = {"os": os, "torch": FakeTorch}
    methods = _extract_methods(
        patched, "HostShmAllreduce", ["should_host_ag", "host_all_gather"], ns
    )

    def make_conn():
        conn = DummyConn()
        conn.should_host_ag = methods["should_host_ag"].__get__(conn)
        conn.host_all_gather = methods["host_all_gather"].__get__(conn)
        return conn

    key_tiny = "VLLM_HIER_AG_TINY_BYTES"
    key_disable = "VLLM_HIER_AG_DISABLE"
    old_tiny = os.environ.get(key_tiny)
    old_disable = os.environ.get(key_disable)
    try:
        os.environ.pop(key_tiny, None)
        os.environ.pop(key_disable, None)
        conn = make_conn()
        cases = (
            (FakeTensor(1, 1), True, "1 B"),
            (FakeTensor(2, 4, (1, 2)), True, "8 B float32 C=1"),
            (FakeTensor(6, 4, (3, 2)), True, "24 B float32 C=3"),
            (FakeTensor(12, 1), True, "12 B"),
            (FakeTensor(3, 4, (3, 1)), True, "12 B float32"),
            (FakeTensor(4, 4, (2, 2)), True, "16 B"),
            (FakeTensor(32, 1), True, "32 B"),
            (FakeTensor(48 * 1024 - 1, 1), True, "48 KiB - 1 (non-16B)"),
            (FakeTensor(48 * 1024, 1), True, "48 KiB (16B multiple)"),
            (FakeTensor(48 * 1024 + 1, 1), False, "48 KiB + 1 non-16B over flat"),
            (FakeTensor(49 * 1024, 1), True, "49 KiB 16B multiple <= hier_ag_max"),
            (FakeTensor(4 * 1024 * 1024, 1), True, "4 MiB 16B multiple at max"),
            (FakeTensor(4 * 1024 * 1024 + 16, 1), False, "over hier_ag_max"),
            (FakeTensor(0, 4, (0,)), False, "0 B"),
            (FakeTensor(8, 1, cuda=False), False, "non-CUDA"),
        )
        for tensor, expected, label in cases:
            c.eq(conn.should_host_ag(tensor), expected,
                 f"should_host_ag {label}")

        conn.disabled = True
        c.ok(not conn.should_host_ag(FakeTensor(8, 1)), "should_host_ag disabled")
        conn.disabled = False
        conn._hier_mode = False
        c.ok(not conn.should_host_ag(FakeTensor(8, 1)), "should_host_ag non-hier")
        conn._hier_mode = True
        os.environ[key_disable] = "1"
        c.ok(not conn.should_host_ag(FakeTensor(8, 1)),
             "should_host_ag VLLM_HIER_AG_DISABLE=1")
        os.environ.pop(key_disable, None)

        os.environ[key_tiny] = "0"
        c.ok(not conn.should_host_ag(FakeTensor(2, 4, (1, 2))),
             "tiny env=0 rejects 8 B")
        c.ok(not conn.should_host_ag(FakeTensor(6, 4, (3, 2))),
             "tiny env=0 rejects 24 B")
        c.ok(conn.should_host_ag(FakeTensor(4, 4, (2, 2))),
             "tiny env=0 keeps 16 B")
        c.ok(not conn.should_host_ag(FakeTensor(48 * 1024 - 1, 1)),
             "tiny env=0 rejects 48 KiB - 1")
        c.ok(conn.should_host_ag(FakeTensor(48 * 1024, 1)),
             "tiny env=0 keeps 48 KiB")
        os.environ[key_tiny] = "false"
        c.ok(conn.should_host_ag(FakeTensor(2, 4, (1, 2))),
             "tiny env only exact 0 disables")
        os.environ.pop(key_tiny, None)

        # host_all_gather: tiny non-16 skips _aligned and passes src=inp.
        conn = make_conn()
        inp = FakeTensor(2, 4, (1, 2))
        out = conn.host_all_gather(inp)
        c.eq(len(conn.aligned_calls), 0, "tiny non-16 skips _aligned staging")
        c.eq(len(conn.mod.flat_calls), 1, "tiny non-16 uses launch_ag_flat")
        args = conn.mod.flat_calls[0]
        c.ok(args[0] is inp, "tiny non-16 passes src=inp directly")
        c.eq(args[1].shape, (4, 1, 2), "host_all_gather output shape (4, *inp.shape)")
        c.eq(args[6], 55, "host_all_gather forwards seq_ag_flat")
        c.eq(args[7], 1, "host_all_gather forwards rank")
        c.eq(conn.calls, 1, "host_all_gather increments calls")

        # tiny 16B multiple keeps _aligned staging.
        conn = make_conn()
        inp16 = FakeTensor(8, 4, (8,))
        out16 = conn.host_all_gather(inp16)
        c.eq(len(conn.aligned_calls), 1, "tiny 16B multiple calls _aligned")
        c.eq(len(conn.mod.flat_calls), 1, "tiny 16B multiple uses launch_ag_flat")
        c.ok(conn.mod.flat_calls[0][0] is inp16, "aligned returns inp unchanged")
        c.eq(out16.shape, (4, 8), "16B output shape")

        # non-contiguous tiny input is made contiguous first, then skips _aligned.
        conn = make_conn()
        inp_nc = FakeTensor(6, 4, (3, 2), contiguous=False)
        out_nc = conn.host_all_gather(inp_nc)
        c.eq(inp_nc.contiguous_calls, 1, "non-contiguous input .contiguous() called")
        c.eq(len(conn.aligned_calls), 0, "non-contiguous tiny skips _aligned")
        c.ok(conn.mod.flat_calls[0][0] is not inp_nc,
             "non-contiguous source is contiguous copy")
        c.ok(conn.mod.flat_calls[0][0].is_contiguous(),
             "forwarded source is contiguous")
        c.eq(out_nc.shape, (4, 3, 2), "non-contiguous output shape")

        # Existing large 16B-multiple route still reaches h1.
        conn = make_conn()
        inp_big = FakeTensor(2 * 1024 * 1024, 1)
        conn.host_all_gather(inp_big)
        c.eq(len(conn.aligned_calls), 1, "large 16B multiple calls _aligned")
        c.eq(len(conn.mod.flat_calls), 0, "large payload skips flat path")
        c.eq(len(conn.mod.h1_calls), 1, "large payload keeps h1 route")
    finally:
        if old_tiny is None:
            os.environ.pop(key_tiny, None)
        else:
            os.environ[key_tiny] = old_tiny
        if old_disable is None:
            os.environ.pop(key_disable, None)
        else:
            os.environ[key_disable] = old_disable


def run_cpu_selftest(overlays_dir: str | None = None) -> int:
    overlays = Path(overlays_dir) if overlays_dir else DEFAULT_OVERLAYS
    if not overlays.is_dir():
        raise SystemExit(f"overlays directory not found: {overlays}")
    print(f"overlays={overlays}")
    c = Checks()
    lmc_orig = (overlays / LMC_NAME).read_text(encoding="utf-8")
    host_orig = (overlays / HOST_NAME).read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="v090_verify_") as tds:
        td = Path(tds)
        patched_lmc = test_lmcache_patcher(c, overlays, td)
        test_lmcache_build_meta_mock(c, patched_lmc)
        patched_host = test_tiny_ag_patcher(c, overlays, td)
        test_tiny_ag_mock(c, patched_host)
    c.eq((overlays / LMC_NAME).read_text(encoding="utf-8"), lmc_orig,
         "real lmcache_mp_connector.py untouched")
    c.eq((overlays / HOST_NAME).read_text(encoding="utf-8"), host_orig,
         "real host_shm_all_reduce.py untouched")
    print(f"\nCPU selftest passed: {c.passed} checks")
    return 0


# ---------------------------------------------------------------------------
# 5. 4-GPU torchrun verification
# ---------------------------------------------------------------------------
def _gpu_resolve_host(overlays_dir: str | None) -> tuple[Path, str | None]:
    base = Path(overlays_dir) if overlays_dir else DEFAULT_OVERLAYS
    host = base / HOST_NAME
    if not host.is_file():
        raise SystemExit(f"host_shm_all_reduce.py not found under {base}")
    text = host.read_text(encoding="utf-8")
    if f">>> {TINY_TAG}:kernel BEGIN" in text:
        return host, None
    sys.path.insert(0, str(HERE))
    import patch_v090_tiny_ag as pv  # type: ignore

    patched = pv.patch_text(text)
    td = tempfile.mkdtemp(prefix="v090_tiny_ag_gpu_")
    out = Path(td) / HOST_NAME
    out.write_text(patched, encoding="utf-8")
    return out, td


def gpu_test(overlays_dir: str | None = None) -> int:
    import torch
    import torch.distributed as dist

    rank = int(os.environ.get("RANK", "-1"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if rank < 0:
        raise SystemExit(
            "gpu-test must be launched with: torchrun --nproc_per_node=4 "
            "opt20pct/verify_v090_ttft_tinyag.py --gpu-test"
        )
    if world != 4:
        raise SystemExit(f"gpu-test requires world=4, got {world}")
    if not torch.cuda.is_available():
        raise SystemExit("gpu-test requires CUDA")
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    os.environ["VLLM_HOST_ALLREDUCE"] = "1"
    os.environ["VLLM_HOST_ALLREDUCE_MAX_SIZE"] = str(40 * 1024 * 1024)
    os.environ["VLLM_HIER_AG_FLAT_MAX"] = str(48 * 1024)
    os.environ["VLLM_HIER_AG_MAX_SIZE"] = str(4 * 1024 * 1024)
    os.environ.setdefault("VLLM_HIER_AG_TINY_BYTES", "1")
    os.environ.setdefault("VLLM_HIER_AG_H1", "1")
    os.environ.setdefault("VLLM_HIER_AR_FLAT_MAX", str(32 * 1024))
    os.environ.setdefault("VLLM_HIER_AR_H1_MAX", str(2 * 1024 * 1024))
    os.environ.setdefault("VLLM_HIER_AR_H1_INT8_MIN", str(61440))
    os.environ.setdefault("VLLM_HIER_AR_H1_INT8_FD_MIN", str(1572864))
    os.environ.setdefault("VLLM_HIER_V9_BF16_MAX_ROWS", "6")
    os.environ.setdefault("VLLM_HIER_V9_AR_DTYPE", "int8")
    os.environ.setdefault("VLLM_HIER_V9_FLAT_INT6", "0")
    os.environ.setdefault("VLLM_HIER_V9_INT6_COALESCED", "1")
    os.environ.setdefault("VLLM_HIER_V9_INT6_COALESCED_T2", "0")
    os.environ.setdefault("VLLM_HIER_V9_INT6_FD", "0")
    os.environ.setdefault("VLLM_HIER_AG_H1_BLOCKS", "16")

    host_file, tmpdir = _gpu_resolve_host(overlays_dir)
    sys.path.insert(0, str(host_file.parent))
    import host_shm_all_reduce as hs  # type: ignore
    from host_shm_all_reduce import HostShmAllreduce  # type: ignore

    if not dist.is_initialized():
        dist.init_process_group("gloo", rank=rank, world_size=world)
    if rank == 0:
        hs._load_hier_module()
    dist.barrier()

    def print0(*args, **kwargs):
        if rank == 0:
            print(*args, **kwargs)
            sys.stdout.flush()

    ar = HostShmAllreduce(
        dist.group.WORLD,
        device=device,
        max_size=40 * 1024 * 1024,
        spin_timeout_s=30.0,
    )
    assert getattr(ar, "_hier_mode", False) and not getattr(ar, "disabled", True), (
        f"rank {rank}: HierNv12 not enabled: "
        f"{getattr(ar, '_local_error', None)}"
    )
    for name in ("launch_ag_flat",):
        assert hasattr(ar.mod, name), f"missing pybind entry: {name}"
    assert ar.hier_ag_flat_max >= max(TINY_BYTES), (
        f"hier_ag_flat_max={ar.hier_ag_flat_max} too small"
    )
    print0(
        f"[gpu] V090_TINY_AG ready: flat_max={ar.hier_ag_flat_max} B, "
        f"tiny_bytes={os.environ.get('VLLM_HIER_AG_TINY_BYTES')}"
    )

    def raw_bytes(t: torch.Tensor) -> bytes:
        return t.detach().cpu().contiguous().numpy().tobytes()

    def expected_bytes(local_t: torch.Tensor) -> list[bytes]:
        parts = [None] * world
        dist.all_gather_object(parts, raw_bytes(local_t))
        return parts

    def check_gather(out: torch.Tensor, inp: torch.Tensor, label: str) -> None:
        torch.cuda.synchronize()
        assert out.shape == (world,) + tuple(inp.shape), (
            f"{label}: shape {tuple(out.shape)} != "
            f"{(world,) + tuple(inp.shape)}"
        )
        exp = expected_bytes(inp)
        for r in range(world):
            got = raw_bytes(out[r])
            assert got == exp[r], f"{label}: rank slice {r} not bit-exact"
        assert not any(ar.error_flags()), (
            f"{label}: error flags {ar.error_flags()}"
        )

    # 1) Arbitrary byte counts and float32 (C, 2).
    print0("\n== 1. flat_ag_4_bytes / flat_ag_4 bit-exactness")
    for nbytes in TINY_BYTES:
        gen = torch.Generator(device=device)
        gen.manual_seed(9000 + 13 * nbytes + rank)
        inp = torch.randint(
            0, 256, (nbytes,), dtype=torch.uint8, device=device, generator=gen
        )
        assert ar.should_host_ag(inp), f"should_host_ag false for {nbytes} B"
        out = ar.host_all_gather(inp)
        check_gather(out, inp, f"uint8 nbytes={nbytes}")
    print0(f"   ok  byte counts {TINY_BYTES} bit-exact")

    for C in FLOAT_CS:
        gen = torch.Generator(device=device)
        gen.manual_seed(12000 + 17 * C + rank)
        inp = torch.randn((C, 2), dtype=torch.float32, device=device, generator=gen)
        assert ar.should_host_ag(inp), f"should_host_ag false for C={C}"
        out = ar.host_all_gather(inp)
        check_gather(out, inp, f"float32 C={C}")
    print0(f"   ok  float32 (C,2) C={FLOAT_CS} bit-exact")

    # Non-contiguous inputs: 24 B (non-16B) and 32 B (16B multiple).
    for rows, cols in ((3, 2), (4, 2)):
        base = (
            torch.arange(rows * cols, dtype=torch.float32, device=device)
            + float(rank * 1000)
        ).reshape(cols, rows)
        inp = base.t()
        assert not inp.is_contiguous(), "expected non-contiguous view"
        assert ar.should_host_ag(inp), "should_host_ag false for non-contiguous"
        out = ar.host_all_gather(inp)
        check_gather(out, inp, f"non-contiguous shape={tuple(inp.shape)}")
    print0("   ok  non-contiguous float32 (C,2) bit-exact")

    # 2) CUDA Graph capture + 40x replay.
    print0("\n== 2. CUDA Graph capture + 40x replay")

    def graph_replay_case(C: int) -> None:
        x = torch.zeros((C, 2), dtype=torch.float32, device=device)
        for it in range(3):
            x.copy_(
                torch.arange(C * 2, dtype=torch.float32, device=device).reshape(C, 2)
                + float(rank * 10000 + it)
            )
            ar.host_all_gather(x)
            torch.cuda.synchronize()
        dist.barrier()
        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                ar.host_all_gather(x)
        torch.cuda.current_stream().wait_stream(warmup_stream)
        torch.cuda.synchronize()
        dist.barrier()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cap_out = ar.host_all_gather(x)
        for it in range(40):
            vals = (
                torch.arange(C * 2, dtype=torch.float32, device=device).reshape(C, 2)
                + float(rank * 10000 + it * 7 + 1)
            )
            x.copy_(vals)
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            got = raw_bytes(cap_out)
            exp = []
            for r in range(world):
                ev = (
                    torch.arange(C * 2, dtype=torch.float32)
                    .reshape(C, 2)
                    + float(r * 10000 + it * 7 + 1)
                )
                exp.append(ev.contiguous().numpy().tobytes())
            for r in range(world):
                sl = cap_out[r].detach().cpu().contiguous().numpy().tobytes()
                assert sl == exp[r], (
                    f"graph C={C} replay {it}: rank slice {r} mismatch"
                )
            assert len(got) == C * 2 * 4 * world
            dist.barrier()
        assert not any(ar.error_flags()), (
            f"graph C={C}: flags {ar.error_flags()}"
        )
        if rank == 0:
            print(f"   ok  C={C} ({C * 8} B) graph capture + 40x replay bit-exact")

    graph_replay_case(1)
    graph_replay_case(3)

    # 3) Interleaved 16B flat_ag_4 and non-16B flat_ag_4_bytes.
    print0("\n== 3. Interleaved 16B/non-16B gathers + seq_ag_flat uniformity")

    def seq0() -> int:
        return int(ar._hier_seq_ag_flat.cpu().tolist()[0])

    start_seq = seq0()
    start_all = [None] * world
    dist.all_gather_object(start_all, start_seq)
    assert len(set(start_all)) == 1, f"seq_ag_flat not uniform at start: {start_all}"

    interleave = (
        16, 1, 32, 8, 48, 24, 64, 1000, 56, 12, 72, 7,
        248, 20, 256, 40, 4096, 3, 16, 23, 36, 13, 52, 9,
    )
    for idx, nbytes in enumerate(interleave):
        gen = torch.Generator(device=device)
        gen.manual_seed(30000 + idx * 101 + rank)
        inp = torch.randint(
            0, 256, (nbytes,), dtype=torch.uint8, device=device, generator=gen
        )
        assert ar.should_host_ag(inp), f"interleave {idx} not routed to host AG"
        out = ar.host_all_gather(inp)
        check_gather(out, inp, f"interleave idx={idx} nbytes={nbytes}")
    end_seq = seq0()
    end_all = [None] * world
    dist.all_gather_object(end_all, end_seq)
    assert len(set(end_all)) == 1, f"seq_ag_flat not uniform at end: {end_all}"
    assert end_seq == start_seq + len(interleave), (
        f"seq_ag_flat delta {end_seq - start_seq} != {len(interleave)}"
    )
    assert not any(ar.error_flags()), f"interleave flags: {ar.error_flags()}"
    print0(
        f"   ok  {len(interleave)} interleaved gathers bit-exact, "
        f"seq_ag_flat[0] uniform={end_seq}"
    )

    # 4) Latency A/B vs torch.distributed.all_gather.
    print0("\n== 4. Latency A/B vs torch.distributed.all_gather")
    nccl_group = None
    try:
        nccl_group = dist.new_group(backend="nccl")
    except Exception as exc:  # pragma: no cover - box dependent
        print0(f"   [warn] NCCL group unavailable, skipping latency A/B: {exc}")

    if nccl_group is not None:

        def bench(fn, warmup=20, iters=100):
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            dist.barrier()
            st = torch.cuda.Event(enable_timing=True)
            en = torch.cuda.Event(enable_timing=True)
            st.record()
            for _ in range(iters):
                fn()
            en.record()
            torch.cuda.synchronize()
            dist.barrier()
            return st.elapsed_time(en) * 1000.0 / iters

        for C in (1, 3, 5, 8, 32):
            gen = torch.Generator(device=device)
            gen.manual_seed(50000 + C * 23 + rank)
            inp = torch.randn(
                (C, 2), dtype=torch.float32, device=device, generator=gen
            )
            assert ar.should_host_ag(inp), f"latency C={C} not host AG"
            t_hier = bench(lambda: ar.host_all_gather(inp))
            out_list = [torch.empty_like(inp) for _ in range(world)]
            t_nccl = bench(
                lambda: dist.all_gather(out_list, inp, group=nccl_group)
            )
            torch.cuda.synchronize()
            got = ar.host_all_gather(inp)
            torch.cuda.synchronize()
            ref = torch.stack([x.cpu() for x in out_list], dim=0)
            assert torch.equal(got.cpu(), ref), (
                f"latency C={C}: host gather != NCCL all_gather"
            )
            assert not any(ar.error_flags()), (
                f"latency C={C}: flags {ar.error_flags()}"
            )
            if rank == 0:
                sp = t_nccl / t_hier if t_hier > 0 else 0.0
                print(
                    f"   C={C:2d} ({8 * C:4d} B): hier={t_hier:7.2f} us  "
                    f"nccl={t_nccl:7.2f} us  speedup={sp:.2f}x"
                )

    ar.close()
    dist.barrier()
    if tmpdir:
        shutil.rmtree(tmpdir, ignore_errors=True)
    if rank == 0:
        print("\n[PASS] V090_TINY_AG GPU test complete")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify v0.9.0 Track W1 LMCache + Tiny-AG patches"
    )
    parser.add_argument("--cpu-selftest", action="store_true")
    parser.add_argument("--gpu-test", action="store_true")
    parser.add_argument("--overlays-dir", default=None)
    args = parser.parse_args(argv)
    if not args.cpu_selftest and not args.gpu_test:
        args.cpu_selftest = True
    if args.gpu_test:
        if "RANK" not in os.environ and not os.environ.get(
            "V090_TINY_AG_GPU_CHILD"
        ):
            env = os.environ.copy()
            env["V090_TINY_AG_GPU_CHILD"] = "1"
            cmd = [
                sys.executable, "-m", "torch.distributed.run",
                "--nproc_per_node=4", str(Path(__file__).resolve()),
                "--gpu-test",
            ]
            if args.overlays_dir:
                cmd.extend(["--overlays-dir", args.overlays_dir])
            return subprocess.run(cmd, env=env).returncode
        return gpu_test(args.overlays_dir)
    return run_cpu_selftest(args.overlays_dir)


if __name__ == "__main__":
    raise SystemExit(main())

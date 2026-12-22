#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verification suite for patch_lmcache_shortcircuit.py and patch_indexer_v060.py.

Usage:
  python3 opt20pct/verify_v060_ttft_indexer.py --cpu-selftest
  python3 opt20pct/verify_v060_ttft_indexer.py --gpu-test [--mqa-src <patched mqa_logits.py>]
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import os
import py_compile
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_OVERLAYS = (
    REPO / "overlays-1214"
    if (REPO / "overlays-1214").is_dir()
    else REPO / "overlays"
)


def resolve_refs(refs_dir: str | None, overlays_dir: str | None = None) -> Path:
    """Locate reference files without hard-coded user or host paths."""
    if refs_dir:
        return Path(refs_dir)
    env = os.environ.get("V060_REFS_DIR")
    if env:
        return Path(env)
    candidates = []
    if overlays_dir:
        candidates.append(Path(overlays_dir))
    candidates.extend((
        REPO / "overlays-1214",
        REPO / "overlays",
    ))
    for cand in candidates:
        if ((cand / "lmcache_mp_connector.py").is_file()
                and (cand / "mqa_logits.py").is_file()):
            return cand
    raise FileNotFoundError(
        "could not locate reference files (lmcache_mp_connector.py, mqa_logits.py) "
        "under overlays-1214 or overlays; pass --refs-dir or set V060_REFS_DIR"
    )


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
    return subprocess.run([sys.executable, str(script), *args],
                          capture_output=True, text=True)


def _tmp_compile(path: Path, tag: str) -> None:
    with tempfile.TemporaryDirectory(prefix="v060_pyc_") as td:
        py_compile.compile(str(path), cfile=str(Path(td) / (tag + ".pyc")),
                           doraise=True)


# ---------------------------------------------------------------------------
# 1. Patcher tests on temp copies
# ---------------------------------------------------------------------------
def test_patchers(c: Checks, refs: Path, overlays: Path) -> tuple[str, str, str]:
    print("\n== 1. Patcher tests (temp copies only)")
    pl = HERE / "patch_lmcache_shortcircuit.py"
    pi = HERE / "patch_indexer_v060.py"
    v070_superseded = False
    for name in ("mqa_logits.py", "ampere_indexer.py"):
        p = overlays / name
        if p.is_file() and "V070_PATCH:" in p.read_text():
            v070_superseded = True
    _tmp_compile(pl, "pl")
    _tmp_compile(pi, "pi")
    c.ok(True, "both patcher scripts py_compile")

    with tempfile.TemporaryDirectory(prefix="v060_patcher_") as tds:
        td = Path(tds)
        # ---------------- lmcache ----------------
        lmc_src = td / "lmcache_mp_connector.py"
        lmc_out = td / "lmcache_out.py"
        shutil.copyfile(refs / "lmcache_mp_connector.py", lmc_src)
        os.chmod(lmc_src, 0o751)
        orig_lmc = lmc_src.read_text()
        orig_lmc_patched = (
            "LMCACHE_LOCAL_SHORT_CIRCUIT_PATCH:" in orig_lmc
        )

        r = _run_py(pl, ["--src", str(lmc_src), "--output", str(lmc_out), "--dry-run"])
        c.eq(r.returncode, 0, "lmcache --dry-run exit 0")
        c.ok(not lmc_out.exists(), "lmcache --dry-run writes nothing")
        c.eq(lmc_src.read_text(), orig_lmc, "lmcache --dry-run leaves source unchanged")

        r = _run_py(pl, ["--src", str(lmc_src), "--output", str(lmc_out)])
        c.eq(r.returncode, 0, "lmcache --src/--output applies")
        c.ok(lmc_src.read_text() == orig_lmc, "lmcache --output leaves source untouched")
        c.eq(stat.S_IMODE(os.stat(lmc_out).st_mode), 0o751, "lmcache preserves mode")
        patched_lmc = lmc_out.read_text()
        if orig_lmc_patched:
            c.eq(patched_lmc, orig_lmc, "lmcache already patched canonical")
        else:
            c.ok(patched_lmc != orig_lmc, "lmcache content changed")
        _tmp_compile(lmc_out, "lmc_out")
        c.ok(True, "lmcache patched output py_compile")
        c.ok("import os\n" in patched_lmc, "lmcache import os added")
        c.ok("VLLM_LMCACHE_SKIP_LOCAL_COVERED_LOOKUP" in patched_lmc,
             "lmcache env gate present")

        r = _run_py(pl, ["--src", str(lmc_out), "--check"])
        c.eq(r.returncode, 0, "lmcache --check passes after patch")
        r = _run_py(pl, ["--src", str(lmc_out)])
        c.eq(r.returncode, 0, "lmcache second apply exit 0")
        c.eq(lmc_out.read_text(), patched_lmc, "lmcache idempotent second apply")
        r = _run_py(pl, ["--src", str(lmc_src), "--check"])
        if orig_lmc_patched:
            c.eq(r.returncode, 0, "lmcache --check passes on canonical source")
        else:
            c.ok(r.returncode != 0, "lmcache --check fails on unpatched")

        # stale body inside marker -> upgraded to canonical
        stale = patched_lmc.replace(
            "VLLM_LMCACHE_SKIP_LOCAL_COVERED_LOOKUP",
            "VLLM_LMCACHE_SKIP_LOCAL_COVERED_LOOKUP_STALE", 1)
        assert stale != patched_lmc
        stale_p = td / "lmc_stale.py"
        stale_p.write_text(stale)
        r = _run_py(pl, ["--src", str(stale_p), "--check"])
        c.ok(r.returncode != 0, "lmcache stale --check fails")
        r = _run_py(pl, ["--src", str(stale_p)])
        c.eq(r.returncode, 0, "lmcache stale upgrade exits 0")
        c.eq(stale_p.read_text(), patched_lmc, "lmcache stale block upgraded")

        # malformed markers
        lines = patched_lmc.splitlines()
        removed = False
        for i, ln in enumerate(lines):
            if ln.lstrip().startswith("# <<<") and "local_covered_guard" in ln:
                lines.pop(i)
                removed = True
                break
        assert removed
        bad_p = td / "lmc_bad.py"
        bad_p.write_text("\n".join(lines) + "\n")
        r = _run_py(pl, ["--src", str(bad_p), "--dry-run"])
        c.ok(r.returncode != 0, "lmcache malformed END marker rejected")

        # overlays-dir mode on a fresh copy
        ovr_lmc_dir = td / "lmc_ovr"
        ovr_lmc_dir.mkdir()
        shutil.copyfile(refs / "lmcache_mp_connector.py",
                        ovr_lmc_dir / "lmcache_mp_connector.py")
        r = _run_py(pl, ["--overlays-dir", str(ovr_lmc_dir)])
        c.eq(r.returncode, 0, "lmcache --overlays-dir applies")
        r = _run_py(pl, ["--overlays-dir", str(ovr_lmc_dir), "--check"])
        c.eq(r.returncode, 0, "lmcache --overlays-dir --check passes")

        if v070_superseded:
            print(
                "[skip] v0.6.0 indexer patcher roundtrip superseded by "
                "v0.7.0 (use verify_indexer_v070.py)"
            )
            mqa_cur = (overlays / "mqa_logits.py").read_text()
            amp_cur = (overlays / "ampere_indexer.py").read_text()
            return patched_lmc, mqa_cur, amp_cur

        # ---------------- indexer ----------------
        ovr = td / "ovr"
        ovr.mkdir()
        mqa_p = td / "mqa_logits.py"
        amp_p = ovr / "ampere_indexer.py"
        shutil.copyfile(refs / "mqa_logits.py", mqa_p)
        shutil.copyfile(overlays / "ampere_indexer.py", amp_p)
        os.chmod(mqa_p, 0o740)
        os.chmod(amp_p, 0o755)
        orig_mqa = mqa_p.read_text()
        orig_amp = amp_p.read_text()
        iargs = ["--only", "all", "--mqa-src", str(mqa_p), "--overlays-dir", str(ovr)]

        orig_amp_already_patched = "AMPERE_INDEXER_V060_PATCH:" in orig_amp
        r = _run_py(pi, [*iargs, "--dry-run"])
        c.eq(r.returncode, 0, "indexer --dry-run exit 0")
        c.ok(mqa_p.read_text() == orig_mqa and amp_p.read_text() == orig_amp,
             "indexer --dry-run writes nothing")
        r = _run_py(pi, [*iargs, "--check"])
        c.ok(r.returncode != 0, "indexer --check fails before patch")

        r = _run_py(pi, iargs)
        c.eq(r.returncode, 0, f"indexer apply exit 0: {r.stdout.strip()}")
        patched_mqa = mqa_p.read_text()
        patched_amp = amp_p.read_text()
        c.ok(patched_mqa != orig_mqa and (orig_amp_already_patched or patched_amp != orig_amp),
             "indexer files patched or canonical")
        c.eq(stat.S_IMODE(os.stat(mqa_p).st_mode), 0o740, "mqa mode preserved")
        c.eq(stat.S_IMODE(os.stat(amp_p).st_mode), 0o755, "ampere mode preserved")
        _tmp_compile(mqa_p, "mqa")
        _tmp_compile(amp_p, "amp")
        c.ok(True, "patched mqa_logits/ampere_indexer py_compile")

        c.ok("has_row_req_ids: bool = False" in patched_mqa,
             "mqa has_row_req_ids compile flag present")
        c.ok("row_req_ids: torch.Tensor | None = None" in patched_mqa,
             "mqa row_req_ids optional params present")
        c.ok("row_req_ids.data_ptr() if row_req_ids is not None else 0"
             in patched_mqa, "mqa row_starts pointer wired")
        c.ok("request = base_row // next_n" in patched_mqa,
             "mqa fast grouped path present")
        c.ok("row_mask[r] == 1" in patched_mqa,
             "mqa boundary fallback path present")
        c.ok("_indexer_logits_supports_row_req_ids" in patched_amp,
             "ampere support probe present")
        c.ok("VLLM_DSV41_INDEXER_READER_COMPACT_MULTIREQ" in patched_amp,
             "ampere multi-req compact env present")
        c.ok("VLLM_DSV41_INDEXER_C1_SHARD" in patched_amp,
             "ampere C=1 shard env present")
        c.ok("VLLM_DSV41_INDEXER_VARLEN_GROUP" in patched_amp,
             "ampere varlen group env present")

        r = _run_py(pi, [*iargs, "--check"])
        c.eq(r.returncode, 0, "indexer --check passes after patch")
        r = _run_py(pi, iargs)
        c.eq(r.returncode, 0, "indexer second apply exit 0")
        c.ok(mqa_p.read_text() == patched_mqa and amp_p.read_text() == patched_amp,
             "indexer second apply idempotent")

        # stale upgrade mqa
        stale_mqa = patched_mqa.replace(
            "row_req_ids.data_ptr() if row_req_ids is not None else 0",
            "Int64(0)", 1)
        assert stale_mqa != patched_mqa
        mqa_p.write_text(stale_mqa)
        r = _run_py(pi, ["--only", "mqa_logits", "--mqa-src", str(mqa_p),
                         "--overlays-dir", str(ovr)])
        c.eq(r.returncode, 0, "mqa stale upgrade exits 0")
        c.eq(mqa_p.read_text(), patched_mqa, "mqa stale block upgraded")

        # stale upgrade ampere
        stale_amp = patched_amp.replace(
            "VLLM_DSV41_INDEXER_C1_SHARD", "VLLM_DSV41_INDEXER_C1_STALE", 1)
        assert stale_amp != patched_amp
        amp_p.write_text(stale_amp)
        r = _run_py(pi, ["--only", "ampere_indexer", "--mqa-src", str(mqa_p),
                         "--overlays-dir", str(ovr)])
        c.eq(r.returncode, 0, "ampere stale upgrade exits 0")
        c.eq(amp_p.read_text(), patched_amp, "ampere stale blocked upgraded")
 
        # malformed mqa marker
        lines = patched_mqa.splitlines()
        for i, ln in enumerate(lines):
            if ln.lstrip().startswith("# <<<") and "mqa_kernel" in ln:
                lines.pop(i)
                break
        bad_mqa = td / "mqa_bad.py"
        bad_mqa.write_text("\n".join(lines) + "\n")
        r = _run_py(pi, ["--only", "mqa_logits", "--mqa-src", str(bad_mqa),
                         "--dry-run"])
        c.ok(r.returncode != 0, "mqa malformed marker rejected")

        # malformed ampere marker
        lines = patched_amp.splitlines()
        for i, ln in enumerate(lines):
            if ln.lstrip().startswith("# <<<") and "indexer_row_shard" in ln:
                lines.pop(i)
                break
        amp_p.write_text("\n".join(lines) + "\n")
        r = _run_py(pi, ["--only", "ampere_indexer", "--mqa-src", str(mqa_p),
                         "--overlays-dir", str(ovr), "--dry-run"])
        c.ok(r.returncode != 0, "ampere malformed marker rejected")

        # --only separation (fresh copies)
        mqa_only = td / "mqa_only.py"
        ovr_only = td / "ovr_only"
        ovr_only.mkdir()
        amp_only = ovr_only / "ampere_indexer.py"
        shutil.copyfile(refs / "mqa_logits.py", mqa_only)
        shutil.copyfile(overlays / "ampere_indexer.py", amp_only)
        r = _run_py(pi, ["--only", "mqa_logits", "--mqa-src", str(mqa_only)])
        c.eq(r.returncode, 0, "--only mqa_logits exits 0")
        c.ok("MQA_LOGITS_V060_PATCH" in mqa_only.read_text(), "--only mqa patched mqa")
        r = _run_py(pi, ["--only", "ampere_indexer", "--mqa-src", str(mqa_only),
                         "--overlays-dir", str(ovr_only)])
        c.eq(r.returncode, 0, "--only ampere_indexer exits 0")
        c.ok("AMPERE_INDEXER_V060_PATCH" in amp_only.read_text(),
             "--only ampere patched ampere")

    return patched_lmc, patched_mqa, patched_amp


# ---------------------------------------------------------------------------
# 2. Patched LMCacheMPConnector method unit tests
# ---------------------------------------------------------------------------
class _State:
    PREFETCHING = "PREFETCHING"
    READY = "READY"
    WAITING_FOR_LOAD = "WAITING_FOR_LOAD"
    BYPASS_LMCACHE = "BYPASS_LMCACHE"


class _RequestStatus:
    PREEMPTED = "PREEMPTED"


class _Logger:
    def __getattr__(self, _name):
        return lambda *a, **k: None


class _Request:
    def __init__(self, request_id="r1", prompt_len=0):
        self.request_id = request_id
        self.all_token_ids = list(range(prompt_len))
        self.status = "WAITING"


class _Tracker:
    def __init__(self, req):
        self.req = req
        self.state = _State.PREFETCHING
        self.num_stored_tokens = 0
        self.num_vllm_hit_tokens = 0
        self.num_lmcache_hit_tokens = 0
        self.blocks = []
        self.stored_calls = []

    def get_token_ids(self):
        return self.req.all_token_ids

    cache_salt = None
    request_configs = None

    def increase_num_stored_tokens(self, n):
        self.stored_calls.append(n)
        self.num_stored_tokens += n

    def num_allocated_blocks(self):
        return {i: len(b) for i, b in enumerate(self.blocks)}

    def append_block_ids(self, new_block_ids, _window=0):
        if not self.blocks:
            self.blocks = [list(b) for b in new_block_ids]
        else:
            for i, b in enumerate(new_block_ids):
                while i >= len(self.blocks):
                    self.blocks.append([])
                self.blocks[i].extend(list(b))

    def needs_retrieve(self):
        return True


class _Scheduler:
    def __init__(self, chunk=1024):
        self.lmcache_tokens_per_chunk = chunk
        self.lookup_calls = []
        self.cleanup_calls = []
        self.free_calls = []
        self.end_session_calls = []

    def maybe_submit_lookup_request(self, request_id, **kw):
        self.lookup_calls.append(request_id)

    def check_lookup_result(self, request_id):
        return 0

    def cleanup_lookup_result(self, request_id):
        self.cleanup_calls.append(request_id)

    def free_lookup_locks(self, **kw):
        self.free_calls.append(kw)

    def end_session(self, request_id):
        self.end_session_calls.append(request_id)


class _Blocks:
    def __init__(self, ids):
        self._ids = ids

    def get_block_ids(self):
        return self._ids


def _make_lmc_conn(patched_lmc: str, prompt_len, *, chunk=1024, eager=False,
                   align=64):
    tree = ast.parse(patched_lmc)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "LMCacheMPConnector")
    wanted = ("get_num_new_matched_tokens", "update_state_after_alloc", "request_finished")
    fns = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    mod = ast.Module(body=fns, type_ignores=[])
    ns = {"os": os, "LMCacheMPRequestState": _State,
          "RequestStatus": _RequestStatus, "logger": _Logger()}
    exec(compile(mod, "<lmc>", "exec"), ns)
    conn = type("Conn", (), {})()
    conn._eager_prefetch = eager
    conn._hit_alignment_tokens = align
    conn._mamba_relocation_window = 0
    conn.lazy_offload = False
    conn.scheduler_adapter = _Scheduler(chunk)
    req = _Request("r1", prompt_len)
    tracker = _Tracker(req)
    conn.request_trackers = {req.request_id: tracker}
    conn._get_or_create_request_tracker = lambda r: conn.request_trackers[r.request_id]
    conn._get_request_tracker = lambda rid: conn.request_trackers[rid]
    conn._cleanup_request_tracker = lambda rid: conn.request_trackers.pop(rid, None)
    conn.get_num_new_matched_tokens = ns["get_num_new_matched_tokens"].__get__(conn)
    conn.update_state_after_alloc = ns["update_state_after_alloc"].__get__(conn)
    conn.request_finished = ns["request_finished"].__get__(conn)
    conn.request = req
    conn.tracker = tracker
    return conn


def test_lmcache(c: Checks, patched_lmc: str) -> None:
    print("\n== 2. LMCacheMPConnector short-circuit tests")
    env_key = "VLLM_LMCACHE_SKIP_LOCAL_COVERED_LOOKUP"
    os.environ.pop(env_key, None)

    conn = _make_lmc_conn(patched_lmc, 117690)
    ret = conn.get_num_new_matched_tokens(conn.request, 116736)
    c.eq(ret, (0, False), "local-hit short-circuit returns (0, False)")
    c.eq(conn.scheduler_adapter.lookup_calls, [], "local-hit: 0 LMCache lookups")
    c.eq(conn.tracker.num_stored_tokens, 116736, "local-hit: stored=116736")
    c.eq(conn.tracker.stored_calls, [116736], "local-hit: stored increased once")
    c.eq(conn.tracker.num_vllm_hit_tokens, 116736, "local-hit: vllm hit=116736")
    c.eq(conn.tracker.num_lmcache_hit_tokens, 0, "local-hit: lmcache hit=0")
    c.eq(conn.tracker.state, _State.READY, "local-hit: state READY")
    conn.update_state_after_alloc(conn.request, _Blocks(([11, 12, 13],)), 0)
    c.eq(conn.tracker.blocks, [[11, 12, 13]], "update_state_after_alloc appends blocks")
    c.eq(conn.scheduler_adapter.cleanup_calls, [], "update_state: no cleanup_lookup_result")
    c.eq(conn.scheduler_adapter.free_calls, [], "update_state: no free_lookup_locks")
    conn.request_finished(conn.request, [11, 12, 13])
    c.eq(conn.scheduler_adapter.end_session_calls, [], "short-circuited request skips end_session")

    conn = _make_lmc_conn(patched_lmc, 2048)
    ret = conn.get_num_new_matched_tokens(conn.request, 1024)
    c.eq(ret, (0, False), "exact-multiple prompt=2048 computed=1024 short-circuits")
    c.eq(conn.scheduler_adapter.lookup_calls, [], "exact-multiple: 0 LMCache lookups")
    c.eq(conn.tracker.num_stored_tokens, 1024, "exact-multiple: stored=1024")
    conn.request_finished(conn.request, [])
    c.eq(conn.scheduler_adapter.end_session_calls, [], "exact-multiple skips end_session")

    conn = _make_lmc_conn(patched_lmc, 117690)
    ret = conn.get_num_new_matched_tokens(conn.request, 115712)
    c.eq(ret, (0, False), "partial local hit falls through to LMCache lookup")
    c.eq(conn.scheduler_adapter.lookup_calls, ["r1"], "partial hit calls lookup once")
    conn.request_finished(conn.request, [])
    c.eq(conn.scheduler_adapter.end_session_calls, ["r1"], "partial hit calls end_session once")
    c.eq(conn.tracker.num_stored_tokens, 0, "partial hit does not pre-stored")

    conn = _make_lmc_conn(patched_lmc, 117690)
    conn.get_num_new_matched_tokens(conn.request, 0)
    c.eq(conn.scheduler_adapter.lookup_calls, ["r1"], "computed=0 calls lookup")

    conn = _make_lmc_conn(patched_lmc, 117690, eager=True)
    conn.get_num_new_matched_tokens(conn.request, 116736)
    c.eq(conn.scheduler_adapter.lookup_calls, ["r1"], "eager_prefetch=True calls lookup")

    os.environ[env_key] = "0"
    conn = _make_lmc_conn(patched_lmc, 117690)
    conn.get_num_new_matched_tokens(conn.request, 116736)
    c.eq(conn.scheduler_adapter.lookup_calls, ["r1"], "env=0 disables short-circuit")
    os.environ.pop(env_key, None)

    conn = _make_lmc_conn(patched_lmc, 512)
    ret = conn.get_num_new_matched_tokens(conn.request, 128)
    c.eq(ret, (0, False), "prompt < chunk max_possible_ret=0 short-circuits")
    c.eq(conn.scheduler_adapter.lookup_calls, [], "prompt < chunk: 0 lookups")


# ---------------------------------------------------------------------------
# 3. Ampere indexer logic tests
# ---------------------------------------------------------------------------
def test_ampere(c: Checks, patched_amp: str, patched_mqa: str) -> None:
    print("\n== 3. ampere_indexer logic tests")
    for needle in (
        "VLLM_DSV41_INDEXER_READER_COMPACT_MULTIREQ",
        "torch.searchsorted(",
        "chunk.cu_seq_lens[1:]",
        ".clamp_(0, chunk.block_table.shape[0] - 1)",
        "candidate_next_n = 1",
        "VLLM_DSV41_INDEXER_C1_SHARD",
        "VLLM_DSV41_INDEXER_VARLEN_GROUP",
        "_indexer_logits_supports_row_req_ids",
    ):
        c.ok(needle in patched_amp, f"patched ampere contains {needle[:34]!r}")
    c.ok(
        'candidate_kwargs["row_req_ids"] = chunk_row_req_ids[rows]'
        in patched_amp
        or 'candidate_kwargs["row_req_ids"] = run_row_req_ids[rows]'
        in patched_amp,
        "patched ampere contains 'candidate_kwargs[\"row_req_ids\"] = '",
    )

    tree = ast.parse(patched_amp)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == "_decode_row_shard")
    ns = {"os": os, "ROW_SHARD_MIN_REQUESTS": 2}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<shard>", "exec"), ns)
    shard = ns["_decode_row_shard"]
    env_c1 = "VLLM_DSV41_INDEXER_C1_SHARD"
    os.environ.pop(env_c1, None)

    # C=1 rows 1..6 TP4
    c.eq([shard(1, 1, 4, r, True, 0) for r in range(4)], [None] * 4,
         "C=1 rows=1 stays replicated")
    c.eq([shard(2, 1, 4, r, True, 0) for r in range(4)], [None] * 4,
         "C=1 rows=2 stays replicated (rows<world)")
    c.eq([shard(3, 1, 4, r, True, 0) for r in range(4)], [None] * 4,
         "C=1 rows=3 stays replicated (rows<world)")
    c.eq([shard(4, 1, 4, r, True, 0) for r in range(4)],
         [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1)], "C=1 rows=4 TP4 share_rows=1")
    c.eq([shard(5, 1, 4, r, True, 0) for r in range(4)],
         [(0, 2, 2), (2, 4, 2), (4, 5, 2), (5, 5, 2)], "C=1 rows=5 TP4 share_rows=2")
    c.eq([shard(6, 1, 4, r, True, 0) for r in range(4)],
         [(0, 2, 2), (2, 4, 2), (4, 6, 2), (6, 6, 2)], "C=1 rows=6 TP4 [0:2],[2:4],[4:6],[6:6]")
    c.eq([shard(6, 1, 4, r, True, 8) for r in range(4)],
         [(0, 2, 2), (2, 4, 2), (4, 6, 2), (6, 6, 2)], "C=1 max_buffer_rows=8 fits")
    c.eq([shard(6, 1, 4, r, True, 7) for r in range(4)], [None] * 4,
         "C=1 max_buffer_rows=7 rejects")
    os.environ[env_c1] = "0"
    c.eq([shard(6, 1, 4, r, True, 0) for r in range(4)], [None] * 4,
         "C=1 env=0 disables shard")
    os.environ.pop(env_c1, None)

    # uniform C=8 / C=32 and varlen
    c.eq([shard(48, 8, 4, r, True, 0) for r in range(4)],
         [(0, 12, 12), (12, 24, 12), (24, 36, 12), (36, 48, 12)], "C=8 rows=48 TP4")
    c.eq([shard(128, 32, 4, r, True, 0) for r in range(4)],
         [(0, 32, 32), (32, 64, 32), (64, 96, 32), (96, 128, 32)], "C=32 rows=128 TP4")
    c.eq([shard(12, 3, 4, r, True, 0) for r in range(4)],
         [(0, 4, 4), (4, 8, 4), (8, 12, 4), (12, 12, 4)], "C=8 rows=12 reqs=3 TP4")
    c.eq([shard(30, 8, 4, r, False, 0) for r in range(4)],
         [(0, 8, 8), (8, 16, 8), (16, 24, 8), (24, 30, 8)], "varlen mixed rows=30 TP4")
    c.eq([shard(2, 1, 2, r, True, 0) for r in range(2)],
         [(0, 1, 1), (1, 2, 1)], "C=1 rows=2 TP2")
    c.eq([shard(6, 1, 1, r, True, 0) for r in range(1)], [None], "TP1 no shard")

    # searchsorted row_req_ids mapping across 5 requests incl zero-length req
    import torch
    cu_seq_lens = torch.tensor([0, 3, 3, 8, 10, 14], dtype=torch.int32)

    def map_ids(row_ks):
        return (torch.searchsorted(cu_seq_lens[1:], row_ks, right=True)
                .clamp_(0, 4).to(torch.int32).contiguous())

    row_ks = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
                          dtype=torch.int32)
    want = [0, 0, 0, 2, 2, 2, 2, 2, 3, 3, 4, 4, 4, 4]
    c.eq(map_ids(row_ks).tolist(), want, "searchsorted maps 5 requests (zero-length req skipped)")
    for lo, hi in ((0, 14), (2, 10), (7, 14), (10, 14)):
        c.eq(map_ids(row_ks[lo:hi]).tolist(), want[lo:hi],
             f"searchsorted row-shard slice [{lo}:{hi}]")

    # varlen group selection for rows in (1, 2, 4, 6, 12, 24, 48) with max_g=6
    def select_group(rows, max_g=6, heads=16, threads=256):
        group = 1
        varlen_group = False
        if rows >= 2 and 1 == 1:
            max_g = min(max(1, max_g), threads // heads)
            for candidate_g in range(max_g, 1, -1):
                if rows % candidate_g == 0:
                    group = candidate_g
                    varlen_group = True
                    break
        return group, varlen_group

    expected = {1: (1, False), 2: (2, True), 4: (4, True), 6: (6, True),
                12: (6, True), 24: (6, True), 48: (6, True)}
    for rows, exp in expected.items():
        c.eq(select_group(rows), exp, f"varlen group rows={rows} -> {exp}")
    # chunk alignment rule
    for max_chunk, g, exp in [
        (48, 6, (48, 6)), (10, 6, (6, 6)), (5, 6, (5, 1)), (24, 6, (24, 6))
    ]:
        if max_chunk >= g:
            out = (max_chunk // g) * g
            out_g = g
        else:
            out, out_g = max_chunk, 1
        c.eq((out, out_g), exp, f"align chunk={max_chunk} group={g}")

    # pure-Python simulation of varlen grouped kernel vs group=1 baseline
    print("\n== 4. varlen-safe grouped paged_mqa_logits simulation")
    def simulate(req_ids, lens, tables, bs, mode):
        g = len(req_ids)
        out = [dict() for _ in range(g)]
        if mode == "fast":
            base_row = next((r for r in range(g) if lens[r] > 0), 0)
            if any(lens[r] > 0 and req_ids[r] != req_ids[base_row] for r in range(g)):
                return None
            length = max(lens)
            for tile in range((length + 63) // 64):
                for r in range(g):
                    for key in range(tile * 64, min((tile + 1) * 64, length)):
                        if key < lens[r]:
                            out[r][key] = (tables[req_ids[base_row]][key // bs], key % bs)
            return out
        row_mask = [0] * g
        length = max(lens)
        if length <= 0:
            return out
        for pass_i in range(g):
            pass_req = req_ids[pass_i]
            selected = 1 if lens[pass_i] > 0 else 0
            dup = 0
            for r in range(g):
                if pass_i > r and lens[r] > 0 and req_ids[r] == pass_req:
                    dup = 1
            pass_len = 0
            for r in range(g):
                if lens[r] > 0 and req_ids[r] == pass_req:
                    row_mask[r] = 1
                    pass_len = max(pass_len, lens[r])
                else:
                    row_mask[r] = 0
            if selected == 1 and dup == 0 and pass_len > 0:
                for tile in range((pass_len + 63) // 64):
                    for r in range(g):
                        for key in range(tile * 64, min((tile + 1) * 64, pass_len)):
                            if row_mask[r] == 1 and key < lens[r]:
                                out[r][key] = (tables[req_ids[pass_i]][key // bs], key % bs)
        return out

    def baseline(req_ids, lens, tables, bs):
        out = []
        for r in range(len(req_ids)):
            out.append({key: (tables[req_ids[r]][key // bs], key % bs)
                        for key in range(lens[r])})
        return out

    bs = 128
    tables = [[r * 100 + b for b in range(16)] for r in range(6)]
    cases = [
        ("uniform same_req fast path", [0, 0, 0, 0, 0, 0], [130, 0, 64, 129, 65, 256], "fast"),
        ("boundary-straddling [0,0,0,1,1,1]", [0, 0, 0, 1, 1, 1], [200, 129, 1, 65, 0, 130], "fallback"),
        ("boundary-straddling [0,0,1,1,2,2]", [0, 0, 1, 1, 2, 2], [10, 130, 129, 0, 65, 200], "fallback"),
        ("non-adjacent duplicate reqs", [0, 1, 0, 2, 1, 2], [130, 65, 0, 129, 0, 200], "fallback"),
        ("all zero-length padded", [0, 1, 2, 0, 1, 2], [0, 0, 0, 0, 0, 0], "fallback"),
        ("one active row, zeros rest", [0, 1, 2, 3, 4, 5], [0, 0, 129, 0, 0, 0], "fallback"),
    ]
    for name, req_ids, lens, mode in cases:
        exp = baseline(req_ids, lens, tables, bs)
        got_fast = simulate(req_ids, lens, tables, bs, "fast")
        got_fb = simulate(req_ids, lens, tables, bs, "fallback")
        active_reqs = {req_ids[r] for r in range(len(req_ids)) if lens[r] > 0}
        if len(active_reqs) <= 1:
            c.ok(got_fast == exp, f"{name}: fast path bit-exact")
        else:
            c.ok(got_fast is None, f"{name}: fast path rejected (different reqs)")
        c.ok(got_fb == exp, f"{name}: fallback path bit-exact")

def test_mqa_launchers(c: Checks, patched_mqa: str) -> None:
    print("\n== 3b. mqa_logits launcher arg-order tests")
    import torch
    v070_mqa = "MQA_LOGITS_V070_PATCH:" in patched_mqa
    v090_mqa = "MQA_LOGITS_V090_PATCH:" in patched_mqa
    expected_config_args = 11 if v090_mqa else (9 if v070_mqa else 7)
    vstart = patched_mqa.index(
        "        if cutlass.const_expr(\n"
        "            self.paged\n"
        "            and block == 0"
    )
    vend = patched_mqa.index(
        "        else:\n"
        "            tiles = (length + KEYS - 1) // KEYS",
        vstart,
    )
    vblock = patched_mqa[vstart:vend]
    c.eq(vblock.count("smem.allocate(Storage)"), 1,
         "varlen branch allocates smem/Storage once")
    c.eq(vblock.count("sQ = storage.q.get_tensor(q_layout)"), 1,
         "varlen branch loads Q tile once")
    c.eq(vblock.count("if same_req == 1:"), 1,
         "varlen branch has one same_req decision")
    c.eq(patched_mqa.count("smem.allocate(Storage)"), 2,
         "patched kernel has exactly 2 smem allocations (varlen + else)")
    c.ok(vblock.count("req_ids[r] >= 0") >= 3,
         "varlen branch guards negative req_ids in selection/pass loop")

    tree = ast.parse(patched_mqa)
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    ns = {
        "torch": torch,
        "KEYS": 64,
        "THREADS": 256,
        "DIM": 128,
        "MAX_HEADS": 256,
        "Float32": object,
        "TILE_SIZE": 64,
        "TILES_PER_CTA": 8,
        "DEFAULT": None,
        "_check_query": lambda qv, qs, w: (qv.shape[0], qv.shape[1]),
        "_decode_splits_target": lambda dev, group: 8,
        "_pointer": lambda dtype, tensor, align: tensor,
        "Int64": lambda v: v,
        "Int32": lambda v: v,
        "current_cu_stream": lambda: object(),
    }
    if v070_mqa:
        ns["_fast_decode_enabled"] = lambda: False
    if v090_mqa:
        ns["_double_buf_enabled"] = lambda: False
        ns["_cand_hoist_enabled"] = lambda: False
    kernel_calls = []
    launch_calls = []

    def fake_kernel(*kargs):
        kernel_calls.append(kargs)

        def launch(*largs, **lkwargs):
            launch_calls.append((kargs, largs))
            return None

        return launch

    ns["_kernel"] = fake_kernel
    mod = ast.Module(
        body=[defs["paged_mqa_logits"], defs["candidate_mqa_logits"]],
        type_ignores=[],
    )
    exec(compile(mod, "<mqa-launchers-test>", "exec"), ns)

    rows, heads, block_size = 6, 16, 64
    qv = torch.zeros((rows, heads, 64), dtype=torch.uint8)
    qs = torch.zeros((rows, heads, 4), dtype=torch.uint8)
    w = torch.zeros((rows, heads), dtype=torch.float32)
    lens = torch.full((rows,), 64, dtype=torch.int32)
    bt_tok = torch.zeros((rows, 8), dtype=torch.int32)
    req_ids = torch.zeros((rows,), dtype=torch.int32)
    k_cache = torch.zeros((4, block_size, 68), dtype=torch.uint8)

    ns["paged_mqa_logits"](
        qv, qs, k_cache, w, lens, bt_tok, 1, 128,
        splits=1, group=6, row_req_ids=req_ids,
    )
    kargs = kernel_calls[-1]
    c.eq(len(kargs), expected_config_args,
         f"paged _kernel receives {expected_config_args} config args")
    c.eq(kargs[4], 6, "paged _kernel group arg is 6")
    c.eq(kargs[5], False, "paged _kernel fp8 arg is False (not row_req_ids flag)")
    c.eq(kargs[6], True, "paged _kernel has_row_req_ids arg is True")
    c.eq(launch_calls[-1][1][6], req_ids.data_ptr(),
         "paged launch forwards row_req_ids pointer in row_starts slot")

    ns["paged_mqa_logits"](
        qv, qs, k_cache, w, lens, bt_tok, 1, 128,
        splits=1, group=6, row_req_ids=None,
    )
    kargs = kernel_calls[-1]
    c.eq(kargs[5], False, "paged _kernel fp8 arg False when row_req_ids=None")
    c.eq(kargs[6], False, "paged _kernel has_row_req_ids arg False when None")
    c.eq(launch_calls[-1][1][6], 0,
         "paged launch row_starts slot is 0 when row_req_ids=None")

    cands = torch.zeros((rows, 8), dtype=torch.int32)
    ns["candidate_mqa_logits"](
        qv, qs, k_cache, w, lens, bt_tok, 1, cands, 64,
        splits=1, row_req_ids=req_ids,
    )
    kargs = kernel_calls[-1]
    c.eq(len(kargs), expected_config_args,
         f"candidate _kernel receives {expected_config_args} config args")
    c.eq(kargs[3], 64, "candidate _kernel candidate_block arg is 64")
    c.eq(kargs[4], 1, "candidate _kernel group arg is 1")
    c.eq(kargs[5], False, "candidate _kernel fp8 argv is False (MXFP4)")
    c.eq(kargs[6], True, "candidate _kernel has_row_req_ids arg is True")
    c.eq(launch_calls[-1][1][6], req_ids.data_ptr(),
         "candidate launch forwards row_req_ids pointer in row_starts slot")



# ---------------------------------------------------------------------------
# 5. GPU test
# ---------------------------------------------------------------------------
def _load_mqa_for_gpu(mqa_src: str | None):
    pkg_name = "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere"
    if not mqa_src:
        return __import__(pkg_name + ".mqa_logits", fromlist=["*"])
    pkg = __import__(pkg_name, fromlist=["*"])
    name = pkg_name + ".mqa_logits_v060_test"
    spec = importlib.util.spec_from_file_location(name, mqa_src)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = pkg_name
    import sys as _sys
    _sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _gpu_kcache(torch, device, num_reqs, max_len, block_size, seed):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    max_blocks = (max_len + block_size - 1) // block_size + 2
    total = num_reqs * max_blocks
    vals = torch.randint(0, 256, (total, block_size * 64), dtype=torch.uint8,
                         device=device, generator=gen)
    scales = torch.full((total, block_size * 4), 127, dtype=torch.uint8,
                        device=device)
    flat = torch.cat([vals, scales], dim=1).contiguous()
    k_cache = flat.view(total, block_size, 68)
    tables = [
        torch.arange(r * max_blocks, (r + 1) * max_blocks,
                     dtype=torch.int32, device=device)
        for r in range(num_reqs)
    ]
    return k_cache, tables


def _gpu_q(torch, device, rows, heads, seed):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    qv = torch.randint(0, 256, (rows, heads, 64), dtype=torch.uint8,
                       device=device, generator=gen)
    qs = torch.full((rows, heads, 4), 127, dtype=torch.uint8, device=device)
    w = (torch.rand((rows, heads), dtype=torch.float32, device=device,
                    generator=gen) - 0.5) * 0.1
    return qv.contiguous(), qs.contiguous(), w.contiguous()


def run_gpu_test(args) -> int:
    import torch
    if not torch.cuda.is_available():
        print("GPU test requires CUDA device")
        return 1
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    mod = _load_mqa_for_gpu(args.mqa_src)
    max_len = int(args.gpu_max_len)
    block_size = 128
    heads = 16

    def compare(a, b, lens, label):
        width = a.shape[1]
        valid = torch.arange(width, device=device).unsqueeze(0) < lens.unsqueeze(1)
        bits_a = a.view(torch.int32)
        bits_b = b.view(torch.int32)
        ndiff = int(((bits_a != bits_b) & valid).sum().item())
        max_abs = float((a - b).abs()[valid].max().item()) if valid.any() else 0.0
        assert ndiff == 0, f"{label}: {ndiff} bit diffs (max_abs={max_abs})"
        print(f"   ok  {label}: bit-exact (max_abs={max_abs})")

    # 1. candidate_mqa_logits multi-request row_req_ids
    req_lens = [1500, 2048, 600, 900, 1300]
    rows_per_req = [2, 1, 2, 3, 2]
    req_id_list = [r for r, n in enumerate(rows_per_req) for _ in range(n)]
    rows = len(req_id_list)
    lens_list_c = []
    for rq, cnt in enumerate(rows_per_req):
        for i in range(cnt):
            lens_list_c.append(max(64, req_lens[rq] - 17 * i))
    assert len(lens_list_c) == rows
    lens_c = torch.tensor(lens_list_c, dtype=torch.int32, device=device)
    k_cache_c, tables_c = _gpu_kcache(torch, device, len(req_lens), max(req_lens), block_size, 7)
    qv_c, qs_c, w_c = _gpu_q(torch, device, rows, heads, 8)
    req_ids_c = torch.tensor(req_id_list, dtype=torch.int32, device=device)
    candidate_block_size = 64
    candidate_count = 8
    cands = torch.arange(candidate_count, dtype=torch.int32, device=device)
    cands = cands.unsqueeze(0).expand(rows, candidate_count).contiguous()
    block_table_req = torch.stack(tables_c, dim=0).contiguous()
    out_c, cl_c = mod.candidate_mqa_logits(
        qv_c, qs_c, k_cache_c, w_c, lens_c, block_table_req, 1, cands,
        candidate_block_size, row_req_ids=req_ids_c)
    out_ref_c, cl_ref_c = mod.candidate_mqa_logits(
        qv_c, qs_c, k_cache_c, w_c, lens_c,
        torch.stack([tables_c[r] for r in req_id_list], dim=0).contiguous(), 1,
        cands, candidate_block_size)
    assert torch.equal(cl_c, cl_ref_c), "candidate compact_lens differ"
    compare(out_c, out_ref_c,
            torch.full_like(lens_c, out_c.shape[1]),
            "candidate_mqa_logits row_req_ids vs per-row baseline")
    print(f"   candidate records: {rows} rows, {len(req_lens)} requests")

    # 2. paged_mqa_logits grouped varlen
    lens_max = max_len
    k_cache, tables = _gpu_kcache(torch, device, 16, lens_max, block_size, 11)
    padded_width = (lens_max + 3) // 4 * 4

    def run_paged_case(name, req_rows, lens_list, group):
        rows_n = len(req_rows)
        qv, qs, w = _gpu_q(torch, device, rows_n, heads, 12)
        req_ids = torch.tensor(req_rows, dtype=torch.int32, device=device)
        lens = torch.tensor(lens_list, dtype=torch.int32, device=device)
        bt = torch.stack([tables[r] for r in req_rows], dim=0).contiguous()
        ws_g = torch.zeros(rows_n * padded_width, dtype=torch.float32, device=device)
        ws_b = torch.zeros(rows_n * padded_width, dtype=torch.float32, device=device)
        out_g = mod.paged_mqa_logits(
            qv, qs, k_cache, w, lens, bt, 1, lens_max,
            group=group, out_workspace=ws_g, row_req_ids=req_ids)
        out_b = mod.paged_mqa_logits(
            qv, qs, k_cache, w, lens, bt, 1, lens_max,
            group=1, out_workspace=ws_b)
        torch.cuda.synchronize()
        compare(out_g, out_b, lens, name)
        return qv, qs, w, lens, bt, req_ids, ws_g, out_b

    uniform_req_rows = [r for r in range(8) for _ in range(6)]
    uniform_lens = [max_len - 1 - (i * 37) % 400 for i in range(48)]
    run_paged_case("paged group=6 uniform 8req rows=48", uniform_req_rows,
                   uniform_lens, 6)
    varlen_counts = [5, 3, 4, 2, 6, 1, 7, 4, 3, 2, 5, 6]
    varlen_req_rows = [r for r, n in enumerate(varlen_counts) for _ in range(n)]
    assert len(varlen_req_rows) == 48
    varlen_lens = [max_len - 3 - (i * 91) % 1500 for i in range(48)]
    run_paged_case("paged group=6 varlen straddle rows=48", varlen_req_rows,
                   varlen_lens, 6)
    zero_lens = [max_len - 50 - (i * 53) % 500 if i < 30 else 0 for i in range(48)]
    run_paged_case("paged group=6 zero-length padded rows=48", varlen_req_rows,
                   zero_lens, 6)
    c1_qv, c1_qs, c1_w = _gpu_q(torch, device, 2, heads, 13)
    c1_req_ids = torch.tensor([0, 0], dtype=torch.int32, device=device)
    c1_lens = torch.tensor([max_len - 5, max_len - 77], dtype=torch.int32, device=device)
    c1_bt = torch.stack([tables[0], tables[0]], dim=0).contiguous()
    c1_ws_g = torch.zeros(2 * padded_width, dtype=torch.float32, device=device)
    c1_ws_b = torch.zeros(2 * padded_width, dtype=torch.float32, device=device)
    c1_out_g = mod.paged_mqa_logits(
        c1_qv, c1_qs, k_cache, c1_w, c1_lens, c1_bt, 1, lens_max,
        group=2, out_workspace=c1_ws_g, row_req_ids=c1_req_ids)
    c1_out_b = mod.paged_mqa_logits(
        c1_qv, c1_qs, k_cache, c1_w, c1_lens, c1_bt, 1, lens_max,
        group=1, out_workspace=c1_ws_b)
    torch.cuda.synchronize()
    compare(c1_out_g, c1_out_b, c1_lens, "paged C=1 group=2 rows=2")

    # 3. CUDA graph capture/replay
    print("\n== CUDA graph capture/replay")
    gv_qv, gv_qs, gv_w = _gpu_q(torch, device, 48, heads, 14)
    gv_req_ids = torch.tensor(varlen_req_rows, dtype=torch.int32, device=device)
    gv_lens = torch.tensor(varlen_lens, dtype=torch.int32, device=device)
    gv_bt = torch.stack([tables[r] for r in varlen_req_rows], dim=0).contiguous()
    gv_ws = torch.zeros(48 * padded_width, dtype=torch.float32, device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            mod.paged_mqa_logits(gv_qv, gv_qs, k_cache, gv_w, gv_lens, gv_bt, 1,
                                 lens_max, group=6, out_workspace=gv_ws,
                                 row_req_ids=gv_req_ids)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gv_out = mod.paged_mqa_logits(gv_qv, gv_qs, k_cache, gv_w, gv_lens,
                                      gv_bt, 1, lens_max, group=6,
                                      out_workspace=gv_ws,
                                      row_req_ids=gv_req_ids)
    graph.replay()
    torch.cuda.synchronize()
    ref_ws = torch.zeros(48 * padded_width, dtype=torch.float32, device=device)
    ref_out = mod.paged_mqa_logits(gv_qv, gv_qs, k_cache, gv_w, gv_lens,
                                   gv_bt, 1, lens_max, group=1,
                                   out_workspace=ref_ws)
    torch.cuda.synchronize()
    compare(gv_out, ref_out, gv_lens, "CUDA graph replay grouped varlen bit-exact")

    # 4. Latency comparison at max_len on uniform 8x6 rows (fast path)
    print(f"\n== Latency @ max_len={lens_max} rows=48 uniform 8x6")
    b_qv, b_qs, b_w = _gpu_q(torch, device, 48, heads, 15)
    b_req_ids = torch.tensor(uniform_req_rows, dtype=torch.int32, device=device)
    b_lens = torch.tensor(uniform_lens, dtype=torch.int32, device=device)
    b_bt = torch.stack([tables[r] for r in uniform_req_rows], dim=0).contiguous()

    def timed(group, req_ids_arg, iters=10):
        ws = torch.zeros(48 * padded_width, dtype=torch.float32, device=device)
        kw = {"row_req_ids": req_ids_arg} if req_ids_arg is not None else {}
        for _ in range(3):
            mod.paged_mqa_logits(b_qv, b_qs, k_cache, b_w, b_lens, b_bt, 1,
                                 lens_max, group=group, out_workspace=ws, **kw)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            mod.paged_mqa_logits(b_qv, b_qs, k_cache, b_w, b_lens, b_bt, 1,
                                 lens_max, group=group, out_workspace=ws, **kw)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters

    t_base = timed(1, None)
    t_group = timed(6, b_req_ids)
    print(f"   group=1: {t_base:.3f} ms, group=6: {t_group:.3f} ms, "
          f"speedup={t_base / t_group:.2f}x")
    print("\nGPU test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify v060 TTFT/indexer patches")
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--gpu-test", action="store_true")
    ap.add_argument("--refs-dir", default=None)
    ap.add_argument("--overlays-dir", default=str(DEFAULT_OVERLAYS))
    ap.add_argument("--mqa-src", default=None)
    ap.add_argument("--gpu-max-len", dest="gpu_max_len", type=int, default=120000)
    args = ap.parse_args(argv)

    if not args.cpu_selftest and not args.gpu_test:
        args.cpu_selftest = True

    if args.cpu_selftest:
        c = Checks()
        refs_path = resolve_refs(args.refs_dir, args.overlays_dir)
        print(f"refs={refs_path} overlays={args.overlays_dir}")
        patched_lmc, patched_mqa, patched_amp = test_patchers(
            c, refs_path, Path(args.overlays_dir))
        test_lmcache(c, patched_lmc)
        test_ampere(c, patched_amp, patched_mqa)
        test_mqa_launchers(c, patched_mqa)
        print(f"\nCPU selftest passed: {c.passed} checks")
    if args.gpu_test:
        if not args.mqa_src:
            cand_mqa = Path(args.overlays_dir) / "mqa_logits.py"
            if cand_mqa.is_file():
                args.mqa_src = str(cand_mqa)
        rc = run_gpu_test(args)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

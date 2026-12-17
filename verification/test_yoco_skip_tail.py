#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for dynamic YOCO skip-tail `_skipped_swa_end_np` tracking in model_state.py.

Exercises the real `DeepseekV4ModelState.prepare_attn` and `_prepare_replay_batch`
methods on CPU mocks (zero GPU usage) across all critical transitions:
  1. Whole-chunk skip (`all_skip=True`) -> subsequent small PIECEWISE chunk clamps
     decoder SWA `kv_start` and clears only once `seq_len >= skip_end + window`.
  2. Partial tail-trim (`kept_lens < query_lens` AND `kept_lens < window`) ->
     records `seq_len - kept_lens` (NOT cleared prematurely!) so a subsequent small
     PIECEWISE chunk clamps decoder SWA `kv_start` to `seq_len - kept_lens`.
  3. Partial trim with `kept_lens >= window` -> clears `_skipped_swa_end_np` to 0.
  4. `CUDAGraphMode.PIECEWISE` with `graph_uses_replay_batch == True`
     (`force_replay_batch == True`) -> `prepare_attn()` does NOT clear
     `_skipped_swa_end_np` before `_prepare_replay_batch()` reads `prev_skip`.
  5. Mixed prefill+decode batch (`all_skip=False`) -> prefilling req records exact
     `seq_len - kept_lens` (`seq_len - 1`), decoding req stays 0.
  6. Preemption / prefix rollback (`computed < prev_skip`) -> clears stale skip end.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def _load_model_state_module(path: Path):
    spec = importlib.util.spec_from_file_location("_test_model_state", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_model_state"] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeStaging:
    def copy_to_gpu(self, values: np.ndarray, out: torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(values, dtype=out.dtype)
        out.copy_(t)
        return out


class _FakeSwaBuilder:
    pass


def _make_harness(mod, *, window: int = 128, min_remaining: int = 640):
    cls = getattr(mod, "DeepseekV41ModelState", None) or mod.DeepseekV4ModelState
    CUDAGraphMode = mod.CUDAGraphMode

    # Patch DeepseekSparseSWAMetadataBuilder in module so isinstance() matches
    orig_swa_cls = mod.DeepseekSparseSWAMetadataBuilder

    class _MockState(cls):
        def __init__(self):
            self.vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=4,
                    data_parallel_size=1,
                    enable_expert_parallel=False,
                )
            )
            self.pcp_size = 1
            self.encoder_cache = None
            self._replay = (window, torch.tensor([0], dtype=torch.int32))
            self._replay_start_np = np.zeros(16, dtype=np.int32)
            self._skip_tail_min_remaining = None
            self._dynamic_skip_tail_min_remaining = min_remaining
            self._skipped_swa_end_np = np.zeros(16, dtype=np.int32)
            self._keeps_rows_np = np.zeros(16, dtype=np.bool_)
            self._replay_start_staging = _FakeStaging()
            self._replay_start = torch.zeros(16, dtype=torch.int32)
            self._decoder_kv_start_staging = _FakeStaging()
            self._decoder_kv_start = torch.zeros(16, dtype=torch.int32)
            self._kept_kv_start = torch.zeros(16, dtype=torch.int32)
            self._kept_is_padding = torch.zeros(8192, dtype=torch.bool)
            self._kept_rows = torch.arange(8192, dtype=torch.int32)
            self.replay_cudagraphs = None
            self._piecewise_uses_replay = False
            self.decoder_replay_layers = SimpleNamespace(
                window=window,
                first_swa_prefix="layer_0_swa",
                replay_batch=None,
                graph_uses_replay_batch=lambda n: self._piecewise_uses_replay,
            )
            fake_grp = SimpleNamespace(metadata_builders=[_FakeSwaBuilder()])
            self._replay_attn_groups = ([[fake_grp]], [[fake_grp]])
            self.recorded_prepare_attn_dec_starts: list[np.ndarray] = []
            self.recorded_kept_kv_floors: list[tuple[np.ndarray, np.ndarray]] = []
            self.recorded_replay_batches: list[object] = []

        def _build_attn_metadata(self, *args, **kwargs):
            return {"layer_0_swa": "base_0", "layer_21_swa": "base_21"}

        def _kept_input_batch(
            self,
            input_batch,
            slot_mappings,
            replay_start,
            kept_lens,
            kv_floor,
            num_padded,
        ):
            self._kept_kv_start[: len(kv_floor)].copy_(
                torch.as_tensor(kv_floor, dtype=torch.int32)
            )
            self.recorded_kept_kv_floors.append((kept_lens.copy(), kv_floor.copy()))
            return input_batch, slot_mappings

    # Monkeypatch base prepare_attn cleanly via a subclass wrapper
    base_cls = cls.__mro__[1]
    orig_super_prepare_attn = base_cls.prepare_attn

    def _fake_super_prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        if model_specific_attn_metadata is not None:
            self.recorded_prepare_attn_dec_starts.append(
                model_specific_attn_metadata.replay_start.clone().cpu().numpy()
            )
        return {"layer_0_swa": "override_0", "layer_21_swa": "override_21"}

    return _MockState, base_cls, orig_super_prepare_attn, _fake_super_prepare_attn, orig_swa_cls, CUDAGraphMode


def _make_batch(
    *,
    idx: list[int],
    prefilling: list[bool],
    computed: list[int],
    query_lens: list[int],
    prefill_lens: list[int],
    num_tokens_after_padding: int | None = None,
):
    n = len(idx)
    q = np.array(query_lens, dtype=np.int32)
    qsl = np.zeros(n + 1, dtype=np.int32)
    qsl[1:] = np.cumsum(q)
    comp = np.array(computed, dtype=np.int32)
    seq = comp + q
    return SimpleNamespace(
        num_reqs=n,
        num_tokens=int(q.sum()),
        num_tokens_after_padding=(
            int(q.sum()) if num_tokens_after_padding is None else num_tokens_after_padding
        ),
        idx_mapping_np=np.array(idx, dtype=np.int32),
        is_prefilling_np=np.array(prefilling, dtype=np.bool_),
        num_computed_prefill_tokens_np=comp,
        query_start_loc_np=qsl,
        seq_lens_cpu_upper_bound=torch.tensor(seq, dtype=torch.int32),
        prefill_len_np=np.array(prefill_lens, dtype=np.int32),
        req_ids=[f"req-{i}" for i in idx],
        pcp=None,
    )


def run_all(model_state_path: Path) -> None:
    mod = _load_model_state_module(model_state_path)
    (
        MockState,
        base_cls,
        orig_super,
        fake_super,
        orig_swa_cls,
        CUDAGraphMode,
    ) = _make_harness(mod, window=128, min_remaining=640)

    base_cls.prepare_attn = fake_super
    mod.DeepseekSparseSWAMetadataBuilder = _FakeSwaBuilder
    orig_create_fc = mod.create_forward_context
    mod.create_forward_context = lambda *a, **kw: SimpleNamespace(args=a, kwargs=kw)
    orig_build_sm = mod.build_slot_mappings_by_layer
    mod.build_slot_mappings_by_layer = lambda sm, cfg: {}
    try:
        # ---- Case 1: Whole-chunk skip -> small PIECEWISE clamps -> clears once >= skip+window
        st = MockState()
        st._piecewise_uses_replay = False
        b1 = _make_batch(
            idx=[2], prefilling=[True], computed=[0], query_lens=[2048], prefill_lens=[4096]
        )
        st.prepare_attn(b1, CUDAGraphMode.NONE, (), torch.zeros((1, 2048), dtype=torch.int64), [], None)
        assert st.decoder_replay_layers.replay_batch is not None
        assert st.decoder_replay_layers.replay_batch.skip_layers is True
        assert int(st._skipped_swa_end_np[2]) == 2048, f"got {st._skipped_swa_end_np[2]}"

        # Small PIECEWISE chunk [2048..2100): < 2048 + 128, must clamp to 2048 and KEEP 2048
        b2 = _make_batch(
            idx=[2], prefilling=[True], computed=[2048], query_lens=[52], prefill_lens=[4096]
        )
        meta2 = st.prepare_attn(b2, CUDAGraphMode.PIECEWISE, (), torch.zeros((1, 52), dtype=torch.int64), [], None)
        assert meta2["layer_21_swa"] == "override_21"
        assert meta2["layer_0_swa"] == "base_0"
        assert int(st.recorded_prepare_attn_dec_starts[-1][0]) == 2048
        assert int(st._skipped_swa_end_np[2]) == 2048

        # Next small PIECEWISE chunk [2100..2200): 2200 >= 2048 + 128 -> clamps THIS chunk to 2048, then clears to 0
        b3 = _make_batch(
            idx=[2], prefilling=[True], computed=[2100], query_lens=[100], prefill_lens=[4096]
        )
        st.prepare_attn(b3, CUDAGraphMode.PIECEWISE, (), torch.zeros((1, 100), dtype=torch.int64), [], None)
        assert int(st.recorded_prepare_attn_dec_starts[-1][0]) == 2048
        assert int(st._skipped_swa_end_np[2]) == 0
        print("[PASS] case1: whole_skip -> piecewise clamp -> clear after window")

        # ---- Case 2: Partial tail-trim (< window kept) -> MUST record seq_len - kept_lens
        st = MockState()
        st._piecewise_uses_replay = False
        # prompt=4096, min_rem=640 => tail_start=3456. Chunk [0..3500) keeps 44 (< 128) rows.
        b1 = _make_batch(
            idx=[3], prefilling=[True], computed=[0], query_lens=[3500], prefill_lens=[4096]
        )
        st.prepare_attn(b1, CUDAGraphMode.NONE, (), torch.zeros((1, 3500), dtype=torch.int64), [], None)
        assert st.decoder_replay_layers.replay_batch is not None
        assert st.decoder_replay_layers.replay_batch.skip_layers is False
        kept1, floor1 = st.recorded_kept_kv_floors[-1]
        assert int(kept1[0]) == 44 and int(floor1[0]) == 3456
        assert int(st._skipped_swa_end_np[3]) == 3456, (
            f"BUG: partial trim cleared _skipped_swa_end_np to {st._skipped_swa_end_np[3]} instead of 3456"
        )

        # Follow-up small PIECEWISE chunk [3500..3540) (<= 192 tokens): MUST clamp decoder SWA to 3456!
        b2 = _make_batch(
            idx=[3], prefilling=[True], computed=[3500], query_lens=[40], prefill_lens=[4096]
        )
        st.prepare_attn(b2, CUDAGraphMode.PIECEWISE, (), torch.zeros((1, 40), dtype=torch.int64), [], None)
        assert int(st.recorded_prepare_attn_dec_starts[-1][0]) == 3456
        assert int(st._skipped_swa_end_np[3]) == 3456

        # Follow-up small PIECEWISE chunk [3540..3600): seq=3600 >= 3456+128 -> clamps to 3456, then clears!
        b3 = _make_batch(
            idx=[3], prefilling=[True], computed=[3540], query_lens=[60], prefill_lens=[4096]
        )
        st.prepare_attn(b3, CUDAGraphMode.PIECEWISE, (), torch.zeros((1, 60), dtype=torch.int64), [], None)
        assert int(st.recorded_prepare_attn_dec_starts[-1][0]) == 3456
        assert int(st._skipped_swa_end_np[3]) == 0
        print("[PASS] case2: partial_trim (< window) -> records 3456 -> piecewise clamp -> clears")

        # ---- Case 3: Partial trim with kept_lens >= window -> immediately clears to 0
        st = MockState()
        # prompt=4096, tail_start=3456. Chunk [0..3600) has query_len > window (128),
        # so stock SWA trim sets kv_floor = 3600 - 128 = 3472 (> tail_start), keeping
        # 128 == window rows -> entire final window is populated -> clears immediately.
        b1 = _make_batch(
            idx=[4], prefilling=[True], computed=[0], query_lens=[3600], prefill_lens=[4096]
        )
        st.prepare_attn(b1, CUDAGraphMode.NONE, (), torch.zeros((1, 3600), dtype=torch.int64), [], None)
        kept1, floor1 = st.recorded_kept_kv_floors[-1]
        assert int(kept1[0]) == 128 and int(floor1[0]) == 3472, f"got kept={kept1} floor={floor1}"
        assert int(st._skipped_swa_end_np[4]) == 0
        print("[PASS] case3: partial_trim (>= window) clears immediately")

        # ---- Case 4: PIECEWISE with force_replay_batch=True does NOT clear before _prepare_replay_batch
        st = MockState()
        st._skipped_swa_end_np[5] = 3456
        st._piecewise_uses_replay = True
        # Chunk [3500..3600): query_len=100 <= 128, seq=3600 >= 3456+128.
        # Old bug: prepare_attn() cleared _skipped_swa_end_np[5] to 0 BEFORE _prepare_replay_batch(),
        # leaving kept_batch kv_floor == 0!
        b_pw = _make_batch(
            idx=[5], prefilling=[True], computed=[3500], query_lens=[100], prefill_lens=[4096]
        )
        st.prepare_attn(b_pw, CUDAGraphMode.PIECEWISE, (), torch.zeros((1, 100), dtype=torch.int64), [], None)
        assert len(st.recorded_kept_kv_floors) == 1
        kept_pw, floor_pw = st.recorded_kept_kv_floors[-1]
        assert int(kept_pw[0]) == 100
        assert int(floor_pw[0]) == 3456, (
            f"BUG: prepare_attn cleared prev_skip prematurely; kv_floor={floor_pw[0]} instead of 3456"
        )
        assert int(st._skipped_swa_end_np[5]) == 0
        print("[PASS] case4: PIECEWISE + force_replay_batch preserves prev_skip into _prepare_replay_batch")

        # ---- Case 5: Mixed prefill + decode batch (all_skip=False) -> exact seq_len - 1
        st = MockState()
        st._piecewise_uses_replay = False
        b_mix = _make_batch(
            idx=[6, 7],
            prefilling=[True, False],
            computed=[0, 500],
            query_lens=[2048, 1],
            prefill_lens=[4096, 500],
        )
        st.prepare_attn(b_mix, CUDAGraphMode.NONE, (), torch.zeros((1, 2049), dtype=torch.int64), [], None)
        assert st.decoder_replay_layers.replay_batch is not None
        assert st.decoder_replay_layers.replay_batch.skip_layers is False
        kept_m, floor_m = st.recorded_kept_kv_floors[-1]
        assert int(kept_m[0]) == 1 and int(floor_m[0]) == 2047
        assert int(st._skipped_swa_end_np[6]) == 2047
        assert int(st._skipped_swa_end_np[7]) == 0
        print("[PASS] case5: mixed prefill+decode (all_skip=False) records exact seq_len - 1")

        # ---- Case 6: Preemption / prefix rollback clears stale skip end
        st = MockState()
        st._skipped_swa_end_np[8] = 3456
        b_rb = _make_batch(
            idx=[8], prefilling=[True], computed=[1024], query_lens=[64], prefill_lens=[4096]
        )
        st.prepare_attn(b_rb, CUDAGraphMode.PIECEWISE, (), torch.zeros((1, 64), dtype=torch.int64), [], None)
        assert len(st.recorded_prepare_attn_dec_starts) == 0
        assert int(st._skipped_swa_end_np[8]) == 0
        print("[PASS] case6: preemption/rollback clears stale skip end")

        print("\n6/6 PASS")
    finally:
        base_cls.prepare_attn = orig_super
        mod.DeepseekSparseSWAMetadataBuilder = orig_swa_cls
        mod.create_forward_context = orig_create_fc
        mod.build_slot_mappings_by_layer = orig_build_sm


if __name__ == "__main__":
    target = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent.parent / "overlays" / "model_state.py"
    )
    run_all(target)

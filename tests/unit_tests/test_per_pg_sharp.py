# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for per-process-group IB SHARP (CollNet) scoping on HSDP outer DP groups."""

import logging
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from megatron.core import parallel_state as ps
from megatron.core.process_groups_config import ProcessGroupCollection


class _StubGroup:
    """Lightweight CPU process-group stub recording rank membership and creation metadata."""

    def __init__(self, ranks, rank, pg_options=None, backend=None, group_desc=None):
        self.ranks = list(ranks)
        self.local_rank = self.ranks.index(rank) if rank in self.ranks else -1
        self.pg_options = pg_options
        self.backend = backend
        self.group_desc = group_desc

    def size(self):
        return len(self.ranks)

    def rank(self):
        return self.local_rank


def _collnet_enable_value(pg_options):
    """Return pg_options.config.collnet_enable if explicitly set to 0 or 1, else None."""
    if pg_options is None:
        return None
    config = getattr(pg_options, "config", None)
    if config is None or not hasattr(config, "collnet_enable"):
        return None
    val = config.collnet_enable
    return val if val in (0, 1) else None


@pytest.fixture
def isolated_parallel_state(monkeypatch):
    """Isolate parallel_state globals and distributed hooks for pure-CPU topology tests."""
    for name in vars(ps):
        if name.startswith("_") and (name.isupper() or name == "_global_process_group_list"):
            current = getattr(ps, name)
            monkeypatch.setattr(ps, name, {} if isinstance(current, dict) else None)

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "barrier", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(ps, "_set_global_memory_buffer", lambda: None)

    created_records = []

    def fake_new_group(
        ranks=None,
        timeout=None,
        backend=None,
        pg_options=None,
        use_local_synchronization=False,
        group_desc=None,
        **kwargs,
    ):
        current_rank = dist.get_rank()
        group = _StubGroup(
            ranks=ranks or list(range(dist.get_world_size())),
            rank=current_rank,
            pg_options=pg_options,
            backend=backend,
            group_desc=group_desc,
        )
        created_records.append(group)
        return group

    monkeypatch.setattr(dist, "new_group", fake_new_group)
    return created_records


@pytest.mark.parametrize("sharp_group_arg", [None, "dp_replica"])
@pytest.mark.parametrize(
    "world_size,tp,ep,num_opt_instances,expert_num_opt_instances,rank",
    [
        # Dense HSDP: 2 outer instances x 8 inner shards
        (16, 1, 1, 2, None, 0),
        (16, 2, 1, 2, None, 5),
        # MoE HSDP: shared dense/expert outer instances
        (16, 1, 2, 2, 2, 3),
        # MFSDP v2 hybrid: dense HSDP (2 outer instances) + inner-only expert FSDP (1 instance)
        (16, 1, 2, 2, 1, 2),
    ],
)
def test_hsdp_outer_pg_enables_collnet_strictly_on_outer_group(
    isolated_parallel_state,
    monkeypatch,
    sharp_group_arg,
    world_size,
    tp,
    ep,
    num_opt_instances,
    expert_num_opt_instances,
    rank,
):
    """Verify collnet_enable=1 is set strictly on HSDP outer_pg and never on inner/other groups."""
    monkeypatch.setattr(dist, "get_world_size", lambda: world_size)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)

    pg_collection = ps.initialize_model_parallel(
        tensor_model_parallel_size=tp,
        expert_model_parallel_size=ep,
        num_distributed_optimizer_instances=num_opt_instances,
        expert_num_distributed_optimizer_instances=expert_num_opt_instances,
        use_sharp=True,
        sharp_enabled_group=sharp_group_arg,
        create_gloo_process_groups=True,
        create_separate_param_all_gather_groups=True,
    )
    assert isinstance(pg_collection, ProcessGroupCollection)

    outer_pg = pg_collection.inter_dist_opt
    assert outer_pg is not None
    assert outer_pg.size() == num_opt_instances
    assert _collnet_enable_value(outer_pg.pg_options) == 1

    effective_expert_instances = (
        num_opt_instances if expert_num_opt_instances is None else expert_num_opt_instances
    )
    if effective_expert_instances == num_opt_instances:
        assert pg_collection.inter_expt_dist_opt is outer_pg
        expected_sharp_desc = "INTER_PARTIAL_EXPERT_DATA_PARALLEL_GROUP"
    else:
        assert pg_collection.inter_expt_dist_opt is None
        expected_sharp_desc = "INTER_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP"

    # Every created group outside the single HSDP outer_pg family must be free of CollNet.
    sharp_groups = [g for g in isolated_parallel_state if _collnet_enable_value(g.pg_options) == 1]
    non_sharp_groups = [
        g for g in isolated_parallel_state if _collnet_enable_value(g.pg_options) != 1
    ]
    assert sharp_groups, "Expected HSDP outer_pg subgroups to have collnet_enable=1"
    assert all(g.group_desc == expected_sharp_desc for g in sharp_groups)
    assert all(g.backend != "gloo" for g in sharp_groups)
    assert non_sharp_groups

    # Explicitly check inner HSDP and other core groups on this rank.
    for non_outer_pg in (
        pg_collection.intra_dp_cp,
        pg_collection.intra_expt_dp,
        pg_collection.dp_cp,
        pg_collection.dp,
        pg_collection.tp,
        pg_collection.pp,
        pg_collection.mp,
        pg_collection.cp,
        pg_collection.ep,
        pg_collection.expt_dp,
        pg_collection.intra_dist_opt,
        pg_collection.dp_cp_ag,
        pg_collection.expt_dp_ag,
    ):
        if non_outer_pg is not None:
            assert _collnet_enable_value(non_outer_pg.pg_options) is None


def test_hsdp_sharp_preserves_communicator_config_on_outer_pg(
    isolated_parallel_state, monkeypatch, tmp_path
):
    """Verify per-PG SHARP preserves YAML communicator settings and high-priority stream flags."""
    yaml = pytest.importorskip("yaml")
    cfg_file = tmp_path / "nccl_cfg.yaml"
    cfg_file.write_text(
        yaml.safe_dump(
            {
                "inter_ep_dp": {"max_ctas": 4, "min_ctas": 1, "net_name": "IB"},
                "intra_dp_cp": {"max_ctas": 16},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    pg_collection = ps.initialize_model_parallel(
        num_distributed_optimizer_instances=2,
        use_sharp=True,
        nccl_communicator_config_path=str(cfg_file),
        high_priority_stream_groups=["inter_ep_dp", "intra_dp_cp"],
        create_gloo_process_groups=False,
    )

    outer_opts = pg_collection.inter_dist_opt.pg_options
    assert outer_opts.is_high_priority_stream is True
    assert outer_opts.config.max_ctas == 4
    assert outer_opts.config.min_ctas == 1
    assert outer_opts.config.net_name == "IB"
    assert outer_opts.config.collnet_enable == 1

    inner_opts = pg_collection.intra_dp_cp.pg_options
    assert inner_opts.is_high_priority_stream is True
    assert inner_opts.config.max_ctas == 16
    assert _collnet_enable_value(inner_opts) is None


@pytest.mark.parametrize("initial_env", [None, "0", "1", "sentinel_untouched"])
@pytest.mark.parametrize(
    "use_sharp,sharp_group,num_opt_instances",
    [
        (False, None, 1),
        (False, None, 2),
        (True, None, 1),
        (True, None, 2),
        (True, "dp", 2),
        (True, "dp_replica", 2),
    ],
)
def test_nccl_collnet_enable_env_never_mutated(
    isolated_parallel_state, monkeypatch, initial_env, use_sharp, sharp_group, num_opt_instances
):
    """Verify os.environ['NCCL_COLLNET_ENABLE'] is never mutated before, during, or after init."""
    if initial_env is None:
        monkeypatch.delenv("NCCL_COLLNET_ENABLE", raising=False)
    else:
        monkeypatch.setenv("NCCL_COLLNET_ENABLE", initial_env)

    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    observed_env_snapshots = []
    orig_new_group = dist.new_group

    def spy_new_group(*args, **kwargs):
        observed_env_snapshots.append(os.environ.get("NCCL_COLLNET_ENABLE"))
        return orig_new_group(*args, **kwargs)

    def spy_barrier(*args, **kwargs):
        observed_env_snapshots.append(os.environ.get("NCCL_COLLNET_ENABLE"))

    monkeypatch.setattr(dist, "new_group", spy_new_group)
    monkeypatch.setattr(dist, "barrier", spy_barrier)

    assert os.environ.get("NCCL_COLLNET_ENABLE") == initial_env
    ps.initialize_model_parallel(
        num_distributed_optimizer_instances=num_opt_instances,
        use_sharp=use_sharp,
        sharp_enabled_group=sharp_group,
        create_gloo_process_groups=False,
    )
    assert os.environ.get("NCCL_COLLNET_ENABLE") == initial_env
    assert observed_env_snapshots
    assert all(val == initial_env for val in observed_env_snapshots)


@pytest.mark.parametrize("missing_mode", ["no_collnet_attr", "no_options_cls", "readonly_attr"])
def test_fallback_when_collnet_enable_unavailable(
    isolated_parallel_state, monkeypatch, caplog, missing_mode
):
    """Verify clean P2P/standard-NCCL fallback when config.collnet_enable is unavailable."""
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    if missing_mode == "no_collnet_attr":
        fake_nccl = SimpleNamespace(
            Options=lambda is_high_priority_stream=False: SimpleNamespace(
                is_high_priority_stream=is_high_priority_stream, config=SimpleNamespace(max_ctas=32)
            )
        )
        monkeypatch.setattr(dist, "ProcessGroupNCCL", fake_nccl)
    elif missing_mode == "no_options_cls":
        monkeypatch.setattr(dist, "ProcessGroupNCCL", SimpleNamespace())
    else:

        class _ReadOnlyConfig:
            @property
            def collnet_enable(self):
                return 0

            @collnet_enable.setter
            def collnet_enable(self, _value):
                raise AttributeError("collnet_enable is read-only")

        fake_nccl = SimpleNamespace(
            Options=lambda is_high_priority_stream=False: SimpleNamespace(
                is_high_priority_stream=is_high_priority_stream, config=_ReadOnlyConfig()
            )
        )
        monkeypatch.setattr(dist, "ProcessGroupNCCL", fake_nccl)

    with caplog.at_level(logging.WARNING, logger=ps.logger.name):
        pg_collection = ps.initialize_model_parallel(
            num_distributed_optimizer_instances=2,
            use_sharp=True,
            sharp_enabled_group="dp_replica",
            create_gloo_process_groups=False,
        )

    assert pg_collection.inter_dist_opt is not None
    assert pg_collection.inter_dist_opt.size() == 2
    assert pg_collection.inter_dist_opt.pg_options is None
    assert any("falling back to standard P2P/NCCL" in rec.message for rec in caplog.records)


@pytest.mark.parametrize("failure_stage", ["create_group", "barrier"])
def test_fallback_when_sharp_pg_creation_or_init_fails(
    isolated_parallel_state, monkeypatch, caplog, failure_stage
):
    """Verify clean P2P fallback and candidate PG cleanup when SHARP creation or barrier fails."""
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    pg_map = {}
    destroyed_groups = []
    monkeypatch.setattr(dist.distributed_c10d, "_world", SimpleNamespace(pg_map=pg_map))

    def fake_destroy(group):
        destroyed_groups.append(group)
        pg_map.pop(group, None)

    monkeypatch.setattr(dist, "destroy_process_group", fake_destroy)

    orig_new_group = dist.new_group
    sharp_attempts = []

    def flaky_new_group(*args, **kwargs):
        pg_options = kwargs.get("pg_options")
        if _collnet_enable_value(pg_options) == 1:
            sharp_attempts.append(kwargs.get("ranks"))
            if failure_stage == "create_group":
                raise RuntimeError("CollNet SHARP communicator creation failed")
        group = orig_new_group(*args, **kwargs)
        pg_map[group] = None
        return group

    def flaky_barrier(*args, **kwargs):
        group = kwargs.get("group")
        if group is not None and _collnet_enable_value(getattr(group, "pg_options", None)) == 1:
            raise RuntimeError("ncclSystemError: SHARP tree allocation failed")

    monkeypatch.setattr(dist, "new_group", flaky_new_group)
    if failure_stage == "barrier":
        monkeypatch.setattr(dist, "barrier", flaky_barrier)

    with caplog.at_level(logging.WARNING, logger=ps.logger.name):
        pg_collection = ps.initialize_model_parallel(
            num_distributed_optimizer_instances=2,
            use_sharp=True,
            sharp_enabled_group="dp_replica",
            create_gloo_process_groups=False,
        )

    assert sharp_attempts, "Expected SHARP PG creation attempt before fallback"
    assert pg_collection.inter_dist_opt is not None
    assert pg_collection.inter_dist_opt.size() == 2
    assert _collnet_enable_value(pg_collection.inter_dist_opt.pg_options) is None
    assert _collnet_enable_value(pg_collection.intra_dp_cp.pg_options) is None
    assert any(
        "Per-process-group SHARP/CollNet initialization failed" in rec.message
        for rec in caplog.records
    )

    if failure_stage == "barrier":
        # All 4 failed SHARP outer subgroups must have been destroyed and removed from tracking.
        assert len(destroyed_groups) == 4
        assert all(g not in ps._global_process_group_list for g in destroyed_groups)
        assert all(g not in pg_map for g in destroyed_groups)


def test_get_nccl_options_collnet_enable_entry(monkeypatch, caplog):
    """Verify get_nccl_options supports collnet_enable in nccl_comm_cfgs with safe fallback."""
    opts = ps.get_nccl_options("inter_ep_dp", {"inter_ep_dp": {"collnet_enable": 1}})
    assert opts is not None
    assert opts.config.collnet_enable == 1

    fake_nccl = SimpleNamespace(
        Options=lambda is_high_priority_stream=False: SimpleNamespace(
            is_high_priority_stream=is_high_priority_stream, config=SimpleNamespace()
        )
    )
    monkeypatch.setattr(dist, "ProcessGroupNCCL", fake_nccl)
    with caplog.at_level(logging.WARNING, logger=ps.logger.name):
        opts_no_collnet = ps.get_nccl_options("inter_ep_dp", {"inter_ep_dp": {"collnet_enable": 1}})
    assert opts_no_collnet is not None
    assert any("ignoring collnet_enable" in rec.message for rec in caplog.records)


@pytest.mark.skipif(
    not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", "1")) < 2,
    reason="Requires torchrun with >= 2 CUDA GPUs",
)
def test_real_nccl_multi_gpu_hsdp_outer_pg_sharp_and_fallback(monkeypatch, caplog):
    """End-to-end multi-GPU NCCL verification of per-PG collnet_enable=1 and P2P fallback."""
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_distributed()
    ps.destroy_model_parallel()
    baseline_pgs = set(dist.distributed_c10d._world.pg_map)
    initial_env = os.environ.get("NCCL_COLLNET_ENABLE")

    try:
        with caplog.at_level(logging.WARNING, logger=ps.logger.name):
            pg_collection = ps.initialize_model_parallel(
                num_distributed_optimizer_instances=2,
                use_sharp=True,
                create_gloo_process_groups=False,
            )
        assert os.environ.get("NCCL_COLLNET_ENABLE") == initial_env

        outer_pg = pg_collection.inter_dist_opt
        inner_pg = pg_collection.intra_dp_cp
        assert outer_pg is not None and outer_pg.size() == 2

        outer_backend = outer_pg._get_backend(torch.device("cuda"))
        outer_collnet = _collnet_enable_value(outer_backend.options)
        fell_back = any(
            "Per-process-group SHARP/CollNet initialization failed" in rec.message
            for rec in caplog.records
        )
        assert outer_collnet == (None if fell_back else 1)

        for other_pg in (inner_pg, pg_collection.dp_cp, pg_collection.tp, pg_collection.pp):
            if other_pg is not None and other_pg.size() > 0:
                other_backend = other_pg._get_backend(torch.device("cuda"))
                assert _collnet_enable_value(other_backend.options) is None

        tensor = torch.ones(4, device="cuda")
        dist.all_reduce(tensor, group=outer_pg)
        torch.cuda.synchronize()
        assert torch.equal(tensor, torch.full((4,), float(outer_pg.size()), device="cuda"))

        ps.destroy_model_parallel()
        assert set(dist.distributed_c10d._world.pg_map) == baseline_pgs

        # Verify live multi-GPU fallback when SHARP barrier initialization raises.
        orig_barrier = dist.barrier
        failed_once = {"done": False}

        def fail_group_sharp_barrier(*args, **kwargs):
            group = kwargs.get("group")
            if group is not None and not failed_once["done"]:
                failed_once["done"] = True
                raise RuntimeError("Injected SHARP CollNet init failure")
            return orig_barrier(*args, **kwargs)

        monkeypatch.setattr(dist, "barrier", fail_group_sharp_barrier)
        with caplog.at_level(logging.WARNING, logger=ps.logger.name):
            pg_fallback = ps.initialize_model_parallel(
                num_distributed_optimizer_instances=2,
                use_sharp=True,
                create_gloo_process_groups=False,
            )
        fallback_outer = pg_fallback.inter_dist_opt
        assert (
            _collnet_enable_value(fallback_outer._get_backend(torch.device("cuda")).options) is None
        )
        tensor2 = torch.full((4,), 2.0, device="cuda")
        dist.all_reduce(tensor2, group=fallback_outer)
        torch.cuda.synchronize()
        assert torch.equal(tensor2, torch.full((4,), 2.0 * fallback_outer.size(), device="cuda"))
    finally:
        ps.destroy_model_parallel()
        assert set(dist.distributed_c10d._world.pg_map) == baseline_pgs

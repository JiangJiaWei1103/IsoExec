"""Real PP2/DP2 Gloo validation with native optimizer queries, no CUDA step."""

from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch import nn
from torch.multiprocessing.spawn import spawn

from isoexec.model.v2.ownership import CanonicalTensorOwnership, PlacementEmissionPlan
from isoexec.runtimes.megatron.native_optimizer import MegatronOptimizerBinding
from isoexec.runtimes.parallel import PlanFacts, trivial_placement
from isoexec.schema import Axis, LogicalTensor, ShardError, replicated
from isoexec.sync.parameter_sync import ParameterOwners, ParameterSync


class _BrokenBuckets(dict):
    def values(self):
        raise RuntimeError("controlled native bucket discovery failure")


def _worker(rank: int, directory: str, fault: str) -> None:
    root = Path(directory)
    timeout = timedelta(seconds=8)
    torch.distributed.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(),
                                         rank=rank, world_size=4, timeout=timeout)
    try:
        pp_groups = [torch.distributed.new_group(peers, backend="gloo", timeout=timeout)
                     for peers in ((0, 1), (2, 3))]
        dp_groups = [torch.distributed.new_group(peers, backend="gloo", timeout=timeout)
                     for peers in ((0, 2), (1, 3))]
        new_dp_groups = [torch.distributed.new_group(peers, backend="gloo", timeout=timeout)
                        for peers in ((0, 2), (1, 3))] if fault in ("attach", "attach_success", "master_equal_group",
                                                                  "master_wrong_group") else []
        singleton = [torch.distributed.new_group([peer], backend="gloo", timeout=timeout) for peer in range(4)]
        stage, replica = rank % 2, rank // 2
        pp, dp = pp_groups[replica], dp_groups[stage]
        model = nn.Module()
        parameter = nn.Parameter(torch.tensor([1., 2.], dtype=torch.bfloat16))
        model.register_parameter("shared", parameter)
        placement = replace(trivial_placement(), pp=Axis(2, stage, pp), dp=Axis(2, replica, dp))
        record = PlacementEmissionPlan(CanonicalTensorOwnership("shared", "parameter", "shared"),
            (0, 1), 0, "shared", "declared_tie", ((0, ("shared",)), (1, ("shared",))))
        facts = PlanFacts({"shared": LogicalTensor("shared", (2,), "bf16", replicated())}, {}, {})
        authority = object()

        def validate(value: Any) -> None:
            if value is not authority:
                raise ShardError("controlled storage authority mismatch")

        owners = ParameterOwners(model, placement, stage, (record,), facts.plan(placement), validate)
        native = MegatronOptimizerBinding(pp, validation_groups=(pp, dp), query_groups=(dp,))
        binding, entered, error, queries = None, False, None, []
        original_options, original_image = native.optimizer_options, native.master_image

        def options(parameter: nn.Parameter):
            queries.append("optimizer_options")
            return original_options(parameter)

        def image(parameter: nn.Parameter, *, initial: bool):
            queries.append("master_image")
            return original_image(parameter, initial=initial)

        try:
            if rank == 0 and fault == "constructor":
                with torch.no_grad():
                    parameter.add_(0.5)
            binding = ParameterSync.from_owners(owners, native)
            binding.mark_optimizer_replicas()
            distributed = fault in ("options_metadata", "master_prequery", "master_payload", "master_strided",
                                    "copyback_payload", "copyback_none")
            distributed = distributed or fault in ("master_equal_group", "master_wrong_group")
            master = nn.Parameter(parameter.detach().float()[replica:replica + 1] if distributed
                                  else parameter.detach().float())
            if fault == "master_strided":
                # Singleton views can be logically contiguous with stride 2.
                master = nn.Parameter(torch.stack((master.detach(), torch.zeros_like(master)), dim=-1)[..., 0])
            setattr(master, "shared", getattr(parameter, "shared", False))
            setattr(parameter, "main_param", master)
            setattr(parameter, "main_grad", torch.ones(2))
            inner = torch.optim.SGD([master], lr=0.1)
            optimizer = SimpleNamespace(optimizer=inner, config=SimpleNamespace(optimizer="sgd", clip_grad=0.0))
            if distributed:
                optimizer.opt_group_ranges = [{"params": [parameter]}]
                optimizer.model_param_group_index_map = {parameter: (0, 0)}
                optimizer.per_model_buffers = {0: [SimpleNamespace(param_index_map={parameter: (0, 2, 0)})]}
                optimizer.data_parallel_group = dp
                optimizer._get_model_param_range_map = lambda _parameter: {"param": SimpleNamespace(start=replica)}
                if fault == "master_equal_group":
                    optimizer.data_parallel_group = new_dp_groups[stage]
            config = SimpleNamespace(use_distributed_optimizer=distributed, num_distributed_optimizer_instances=1,
                                     use_megatron_fsdp=False)
            bucket = SimpleNamespace(ddp_config=config, data_parallel_group=dp)
            if distributed:
                bucket.intra_distributed_optimizer_instance_group = dp
            ddp = SimpleNamespace(module=model, ddp_config=config, force_all_reduce=False,
                                  param_to_bucket_group={parameter: bucket}, tp_group=singleton[rank],
                                  pp_group=pp, dp_cp_group=dp)
            native.attach(model, ddp, optimizer)
            binding.admit()
            native.optimizer_options, native.master_image = options, image
            if rank == 0:
                if fault == "storage":
                    model.shared = nn.Parameter(parameter.detach().clone())
                elif fault in ("admission", "admit"):
                    inner.param_groups[0]["stochastic_rounding"] = True
                elif fault == "replica":
                    with torch.no_grad():
                        parameter.add_(0.5)
                        master.add_(0.5)
                elif fault == "options_metadata":
                    del optimizer.model_param_group_index_map
                elif fault == "replica_dtype":
                    import isoexec.sync.parameter_sync as sync_module
                    def broken_dtype(_dtype: str):
                        raise ValueError("controlled replica dtype failure")
                    sync_module.torch_dtype = broken_dtype
                elif fault in ("master_runtime", "expected_runtime"):
                    import isoexec.runtimes.megatron.native_optimizer as native_module
                    original_full = native_module.full_master_image
                    def broken_image(*_args: Any, **_kwargs: Any):
                        if fault == "master_runtime":
                            original_full(*_args, **_kwargs)
                        raise RuntimeError("controlled native master image failure")
                    if fault == "master_runtime":
                        native_module.full_master_image = broken_image
                    else:
                        native_module.expected_model_image = broken_image
                elif fault == "master_prequery":
                    # First public ownership check succeeds. The reconstruction
                    # repeats native owner discovery before its own DP query.
                    class BrokenNative(SimpleNamespace):
                        reads = 0

                        def __getattribute__(self, name: str):
                            if name == "per_model_buffers":
                                self.reads += 1
                                if self.reads == 3:
                                    raise RuntimeError("controlled second native owner read failure")
                            return super().__getattribute__(name)

                    optimizer = BrokenNative(**vars(optimizer))
                    native._optimizer = optimizer
                elif fault in ("master_payload", "copyback_payload"):
                    import isoexec.runtimes.megatron.optimizer_copy as copy_module
                    original_empty = copy_module.torch.empty_like
                    def broken_empty(value: torch.Tensor, **kwargs: Any):
                        if value is parameter:
                            raise RuntimeError("controlled native master payload allocation failure")
                        return original_empty(value, **kwargs)
                    copy_module.torch.empty_like = broken_empty
                elif fault == "master_wrong_group":
                    optimizer.data_parallel_group = new_dp_groups[1 - stage]
            if fault in ("attach", "attach_success"):
                old_validation, old_queries = native._validation_groups, native._query_groups
                ddp.dp_cp_group = new_dp_groups[stage]
                if rank == 0 and fault == "attach":
                    ddp.param_to_bucket_group = _BrokenBuckets(ddp.param_to_bucket_group)
                try:
                    native.attach(model, ddp, optimizer)
                except ShardError:
                    assert native._validation_groups == old_validation
                    assert native._query_groups == old_queries
                    raise
                assert new_dp_groups[stage] in native.validation_groups
                assert new_dp_groups[stage] in native._query_groups
            if fault in ("query_coverage", "finalizer") and replica == 0:
                parameter.requires_grad_(False)
            if fault == "finalizer":
                binding.finalizer(lambda *_args, **_kwargs: queries.append("native_finalizer")) (())
            elif fault == "callback":
                def broken_callback(*_args: Any, **_kwargs: Any):
                    queries.append("native_finalizer")
                    raise RuntimeError("controlled native callback failure")
                binding.finalizer(broken_callback)(())
            elif fault in ("replica", "replica_dtype", "master_runtime", "expected_runtime", "master_prequery",
                           "master_payload", "master_strided"):
                binding.after_step()
            elif fault == "master_equal_group":
                binding.after_step()
            elif fault == "master_wrong_group":
                # Exercise the master's own roster predicate after the caller's
                # prior query admission, then propagate through its normal phase.
                binding._require_peer_state(lambda: binding._check_masters(initial=False))
            elif fault in ("copyback_payload", "copyback_none"):
                native.verify_copyback((("shared", parameter),))
            elif fault in ("authority", "refresh_values", "refresh_storage"):
                value = None if rank == 0 else authority
                cast(Any, binding.refresh_storage if fault == "refresh_storage" else binding.refresh_values)(value)
            elif fault == "admit":
                binding.admit()
            else:
                binding.before_step()
            entered = True
            if fault in ("none", "master_strided", "attach_success", "copyback_none", "master_equal_group"):
                binding.finalizer(lambda *_args, **_kwargs: None)(())
                assert torch.equal(getattr(parameter, "main_grad"), torch.full((2,), 2.))
        except Exception as caught:
            error = f"{type(caught).__name__}: {caught}"
        (root / f"rank{rank}.json").write_text(json.dumps({"rank": rank, "fault": fault, "entered": entered,
              "ready": native.ready, "error": error, "queries": queries}, sort_keys=True))
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("fault", ["constructor", "storage", "admission", "admit", "replica", "authority",
                                  "refresh_values", "refresh_storage", "query_coverage", "finalizer", "none",
                                  "options_metadata", "replica_dtype", "master_runtime", "expected_runtime",
                                  "attach", "attach_success", "callback", "master_prequery", "master_payload", "master_strided",
                                  "copyback_payload", "copyback_none", "master_equal_group", "master_wrong_group"])
def test_pp_dp_validation_refuses_before_later_native_collectives(tmp_path: Path, fault: str) -> None:
    spawn(_worker, args=(str(tmp_path), fault), nprocs=4, join=True)
    reports = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(4)]
    if fault in ("none", "master_strided", "attach_success", "copyback_none", "master_equal_group"):
        assert all(row["entered"] and row["error"] is None and row["ready"] for row in reports), reports
    else:
        assert all(not row["entered"] and not row["ready"] and row["error"] for row in reports), reports
        assert len({row["error"] for row in reports}) == 1, reports
        assert all("Timed out" not in row["error"] and "timed out" not in row["error"] for row in reports), reports
        if fault in ("options_metadata", "master_runtime", "expected_runtime", "master_prequery", "master_payload",
                     "master_wrong_group", "callback"):
            assert all(row["queries"] for row in reports), reports
        else:
            assert all(not row["queries"] for row in reports), reports

"""Native distributed model/optimizer state, with a shared completion lifecycle."""
from pathlib import Path
import json
import shutil

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict

from .config import IntegrationError


def _validate(engine, contents, hdfs_path):
    if engine.optimizer is None or engine.lr_scheduler is None:
        raise IntegrationError("checkpoint.optimizer/scheduler: training checkpoint requires a trainable engine")
    if hdfs_path is not None:
        raise IntegrationError("checkpoint.hdfs_path: IsoExec checkpoints currently require shared local storage")
    if set(contents) != {"model", "optimizer", "extra"}:
        raise IntegrationError("checkpoint.save_contents/load_contents: IsoExec requires model, optimizer, extra")
    if engine.checkpoint_config.async_save:
        raise IntegrationError("checkpoint.async_save: IsoExec requires synchronous distributed checkpoint completion")


def _state(engine, *, loading=False):
    if engine.engine_config.strategy == "megatron":
        from verl.utils.megatron_utils import unwrap_model
        model = unwrap_model(engine.module[0]).sharded_state_dict()
        metadata = {"distrib_optim_sharding_type": "fully_reshardable",
                    "singleton_local_shards": False, "chained_optim_avoid_prefix": True}
        optimizer = engine.optimizer.sharded_state_dict(model, is_loading=loading, metadata=metadata)
    else:
        model, optimizer = get_state_dict(engine.module, engine.optimizer,
                                          options=StateDictOptions(cpu_offload=True))
    return {"model": model, "optimizer": optimizer, "scheduler": engine.lr_scheduler.state_dict()}


def _save_state(engine, state, path):
    if engine.engine_config.strategy == "megatron":
        from megatron.core import dist_checkpointing
        path.mkdir(parents=True, exist_ok=True)
        dist_checkpointing.save(state, str(path))
    else:
        dcp.save(state, checkpoint_id=path)


def _load_state(engine, path):
    state = _state(engine, loading=True)
    if engine.engine_config.strategy == "megatron":
        from megatron.core import dist_checkpointing
        from verl.utils.megatron_utils import unwrap_model
        state = dist_checkpointing.load(state, str(path))
        unwrap_model(engine.module[0]).load_state_dict(state["model"])
        engine.optimizer.load_state_dict(state["optimizer"])
    else:
        dcp.load(state, checkpoint_id=path)
        set_state_dict(engine.module, engine.optimizer, model_state_dict=state["model"],
                       optim_state_dict=state["optimizer"], options=StateDictOptions(strict=True))
    engine.lr_scheduler.load_state_dict(state["scheduler"])


def save(engine, local_path, hdfs_path, global_step, max_ckpt_to_keep):
    _validate(engine, engine.checkpoint_config.save_contents, hdfs_path)
    root = Path(local_path)
    if (root / "isoexec_complete").exists():
        raise IntegrationError(f"checkpoint={local_path!r}: refusing to overwrite a completed checkpoint")
    root.mkdir(parents=True, exist_ok=True)
    state = _state(engine)
    _save_state(engine, state, root / "isoexec")
    # RNG is rank-local, unlike model/optimizer shards. Retain the framework's
    # stochastic training state even though model execution itself is contracted.
    import random
    import numpy as np
    rng = {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
           "python": random.getstate(), "numpy": np.random.get_state(), "global_step": global_step}
    error = None
    try:
        torch.save(rng, root / f"isoexec_rng_rank{dist.get_rank()}.pt")
    except (OSError, RuntimeError) as failure:
        error = str(failure)
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(value is not None for value in errors):
        raise IntegrationError(f"checkpoint RNG write failed: {errors}")
    status = [None]
    if dist.get_rank() == 0:
        try:
            metadata = {"step": global_step, "world_size": dist.get_world_size(),
                        "strategy": engine.engine_config.strategy}
            pending = root / "isoexec_complete.tmp"
            pending.write_text(json.dumps(metadata))
            pending.replace(root / "isoexec_complete")
            paths = engine.__dict__.setdefault("_isoexec_checkpoint_paths", [])
            paths.append(str(root.resolve()))
            if isinstance(max_ckpt_to_keep, int) and max_ckpt_to_keep > 0:
                while len(paths) > max_ckpt_to_keep:
                    expired = Path(paths[0])
                    if not (expired / "isoexec_complete").is_file():
                        raise IntegrationError(f"checkpoint retention refuses unmarked directory {expired}")
                    shutil.rmtree(expired)
                    paths.pop(0)
        except (OSError, IntegrationError) as error:
            status[0] = str(error)
    dist.broadcast_object_list(status, src=0)
    if status[0] is not None:
        raise IntegrationError(f"checkpoint completion/retention: {status[0]}")


def load(engine, local_path, hdfs_path, del_local_after_load):
    _validate(engine, engine.checkpoint_config.load_contents, hdfs_path)
    root = Path(local_path)
    if not (root / "isoexec_complete").is_file():
        raise IntegrationError(f"checkpoint={local_path!r}: no completed IsoExec checkpoint marker")
    metadata = json.loads((root / "isoexec_complete").read_text())
    if metadata["world_size"] != dist.get_world_size():
        raise IntegrationError("checkpoint.world_size: RNG restore requires the saved world size")
    if metadata["strategy"] != engine.engine_config.strategy:
        raise IntegrationError("checkpoint.strategy: restore requires the saved trainer backend")
    _load_state(engine, root / "isoexec")
    from isoexec.ops.moe_sm90.param_storage import bump_sync_epoch
    bump_sync_epoch()
    rng = torch.load(root / f"isoexec_rng_rank{dist.get_rank()}.pt", map_location="cpu", weights_only=False)
    import random
    import numpy as np
    torch.set_rng_state(rng["torch"])
    torch.cuda.set_rng_state(rng["cuda"])
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    dist.barrier()

    # Like verl's native manager, del_local_after_load removes only downloaded
    # remote-cache files. This implementation admits shared local storage only.

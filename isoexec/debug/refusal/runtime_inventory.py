"""Small host metadata inventory at generation boundaries; never read CUDA values."""

from __future__ import annotations

import hashlib
import json
import sys
import time


_BUFFERS = (
    "input_ids", "positions", "query_start_loc", "seq_lens", "num_computed_tokens",
    "req_indices", "prev_positions", "num_scheduled_tokens", "inputs_embeds",
)
_BATCH_FIELDS = ("num_tokens", "num_reqs", "uniform", "has_lora", "num_active_loras")


def _tensor(value):
    if value is None:
        return None
    return {
        "object_id": id(value), "data_ptr": value.data_ptr(),
        "shape": list(value.shape), "stride": list(value.stride()),
        "dtype": str(value.dtype), "device": str(value.device),
        "storage_offset": value.storage_offset(),
    }


def _buffer(value):
    if value is None:
        return None
    fields = vars(value)
    if "gpu" in fields:
        return {"object_id": id(value), "gpu": _tensor(fields["gpu"]), "cpu": _tensor(fields.get("cpu"))}
    return _tensor(value)


def _kv_cache_metadata(value):
    if isinstance(value, (list, tuple)):
        return [_kv_cache_metadata(item) for item in value]
    return _tensor(value)


def _graphs(model):
    result, seen = [], set()
    while model is not None:
        if id(model) in seen:
            raise ValueError("cycle in CUDA graph wrapper chain")
        seen.add(id(model))
        fields = vars(model)
        if "concrete_cudagraph_entries" not in fields:
            break
        entries = []
        for descriptor, entry in fields["concrete_cudagraph_entries"].items():
            state = vars(entry)
            entries.append({
                "batch": {name: vars(descriptor)[name] for name in _BATCH_FIELDS},
                "graph_object_id": id(state["cudagraph"]) if state["cudagraph"] is not None else None,
                "output_object_id": id(state["output"]) if state["output"] is not None else None,
                "captured_input_addresses": list(state["input_addresses"]) if state["input_addresses"] is not None else None,
            })
        mode = fields["runtime_mode"]
        result.append({
            "wrapper_object_id": id(model),
            "runtime_mode": mode if isinstance(mode, str) else vars(mode)["_name_"],
            "graph_pool": fields["graph_pool"],
            "first_run_finished": fields["first_run_finished"],
            "entries": sorted(entries, key=lambda row: json.dumps(row["batch"], sort_keys=True)),
        })
        model = fields["runnable"]
    return result


def _provider():
    module = sys.modules.get("isoexec.ops.mm.mm_cublaslt")
    if module is None:
        return {"status": "not-loaded; observer did not import provider"}
    state = vars(module)
    ext = state["_EXT"]
    result = {
        "status": "loaded", "disabled": state["_DISABLED"],
        "wrapper_object_id": id(state["_WRAPPER"]) if state["_WRAPPER"] is not None else None,
        "admitted": sorted(map(list, state["_ADMITTED"])),
        "sites": [[*key, value] for key, value in sorted(state["_CENSUS_SITES"].items())],
        "dropped": list(state["_DROPPED"]), "call_counters": dict(state["_STATS"]),
        "counter_scope": "Python wrapper calls; captured graph replays do not increment these counters",
        "extension_path": vars(ext).get("__file__") if ext is not None else None,
        "pinned_algorithm_count": vars(ext)["pinned_count"]() if ext is not None else None,
        "unavailable": "native algorithm keys, handle/workspace addresses, slot/stream identities have no exported getter",
    }
    return result


def worker_inventory(runner):
    """Read an explicit field list only; missing process-local owners remain explicit gaps."""
    started = time.perf_counter()
    fields = vars(runner)
    batch = fields.get("input_batch")
    batch_fields = vars(batch) if batch is not None else {}
    request_map = dict(batch_fields.get("req_id_to_index", {}))
    multi = batch_fields.get("block_table")
    tables = []
    for table in vars(multi)["block_tables"] if multi is not None else ():
        state = vars(table)
        tables.append({
            "object_id": id(table), "block_size": state["block_size"],
            "blocks_per_kv_block": state["blocks_per_kv_block"],
            "block_table": _buffer(state["block_table"]), "slot_mapping": _buffer(state["slot_mapping"]),
        })
    zeroer = fields.get("_kv_block_zeroer")
    zero = None
    if zeroer is not None:
        state = vars(zeroer)
        meta = state.get("_meta")
        zero = {
            "object_id": id(zeroer), "id_capacity": state.get("_id_cap"),
            "ids_gpu": _tensor(state.get("_ids_gpu")),
            "ids_pinned": _tensor(state.get("_ids_pinned")),
            "segment_address_table": None,
            "page_size_el_block_size_segments": None,
            "segment_block_strides": None,
            "segment_page_sizes": None,
            "max_chunks": None,
            "block_size": None,
            "num_segments": None,
            "metadata_layout": "missing" if meta is None else "unsupported",
            "unavailable": [name for name in ("_id_cap", "_ids_gpu", "_ids_pinned") if name not in state],
            "content_scope": "identities only; no segment addresses or block IDs copied from device",
        }
        if meta is not None and len(meta) == 4:
            zero["metadata_layout"] = "legacy"
            zero["segment_address_table"] = _tensor(meta[0])
            zero["page_size_el_block_size_segments"] = list(meta[1:])
        elif meta is not None and len(meta) == 6:
            zero["metadata_layout"] = "segmented"
            zero["segment_address_table"] = _tensor(meta[0])
            zero["segment_block_strides"] = _tensor(meta[1])
            zero["segment_page_sizes"] = _tensor(meta[2])
            zero["max_chunks"], zero["block_size"], zero["num_segments"] = meta[3:]
        elif meta is not None:
            zero["unavailable"].append("unrecognized _meta layout")
    result = {
        "schema": 1, "runner_object_id": id(runner),
        "static_buffers": {name: _buffer(fields.get(name)) for name in _BUFFERS},
        "kv_buffers": _kv_cache_metadata(fields.get("kv_caches", ())),
        "graphs": _graphs(fields.get("model")), "block_tables": tables, "kv_zeroer": zero,
        "worker_request_count": len(request_map),
        "worker_request_indices": request_map,
        "worker_request_index_sha256": hashlib.sha256(json.dumps(request_map, sort_keys=True).encode()).hexdigest(),
        "provider": _provider(),
        "unavailable": [
            "Scheduler/BlockPool/free-queue ownership is in EngineCore, not this worker or SchedulerOutput; order not captured",
            "CUDA graph node bindings and stream identities are not inspected; captured_input_addresses covers positional tensor inputs only",
            "GPU KV/GDN/conv state bytes, zeroer table contents, and pending asynchronous writes are not read",
            "Private IsoExec GDN/conv arena identities and ownership maps are not included in runner.kv_caches and are not inventoried",
            "Only the outer worker runnable graph-wrapper chain and listed static buffers are inventoried",
        ],
    }
    result["seconds"] = time.perf_counter() - started
    return result

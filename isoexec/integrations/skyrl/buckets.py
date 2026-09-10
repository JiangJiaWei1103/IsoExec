from collections import defaultdict
from typing import Any, Callable, Dict, Iterable, Iterator, List, Tuple
import torch
from skyrl.backends.skyrl_train.weight_sync import WeightChunk


def yield_dtype_bucketed_chunks(
    named_tensors: Iterable[Tuple[str, torch.Tensor]], bucket_bytes: int, *, max_open_buckets: int = 2
) -> Iterator[WeightChunk]:
    if bucket_bytes <= 0:
        raise ValueError(f"bucket_bytes must be positive, got {bucket_bytes}")
    if max_open_buckets < 1:
        raise ValueError(f"max_open_buckets must be at least 1, got {max_open_buckets}")
    open_buckets: Dict[torch.dtype, List[Any]] = {}

    def _chunk(b: List[Any]) -> WeightChunk:
        return WeightChunk(names=b[0], dtypes=b[1], shapes=b[2], tensors=b[3])

    for name, tensor in named_tensors:
        dt = tensor.dtype
        size = tensor.numel() * tensor.element_size()
        bucket = open_buckets.get(dt)
        if bucket is None:
            if len(open_buckets) >= max_open_buckets:
                fullest = max(open_buckets, key=lambda k: open_buckets[k][4])
                yield _chunk(open_buckets.pop(fullest))
            bucket = open_buckets[dt] = [[], [], [], [], 0]
        elif bucket[0] and bucket[4] + size > bucket_bytes:
            yield _chunk(bucket)
            bucket = open_buckets[dt] = [[], [], [], [], 0]
        bucket[0].append(name)
        bucket[1].append(str(dt))
        bucket[2].append(list(tensor.shape))
        bucket[3].append(tensor)
        bucket[4] += size
    for dt in list(open_buckets):
        bucket = open_buckets.pop(dt)
        if bucket[0]:
            yield _chunk(bucket)


def yield_module_grouped_chunks(
    params: Dict[str, Any],
    dtype: torch.dtype,
    gather_tensor_fn: Callable[[Any], torch.Tensor],
    get_shape_fn: Callable[[str, Any, torch.Tensor], List[int]],
    batch_size_threshold_gb: float = 0.0,
) -> Iterator[WeightChunk]:
    module_to_params: Dict[str, List[str]] = defaultdict(list)
    for param_name in params.keys():
        module_name = ".".join(param_name.split(".")[:-2])
        module_to_params[module_name].append(param_name)
    batch_tensors = []
    batch_names = []
    batch_shapes = []
    batch_dtypes = []
    current_size = 0
    threshold_bytes = batch_size_threshold_gb * 1024**3
    for module_name, param_names in module_to_params.items():
        module_tensors = []
        module_names = []
        module_shapes = []
        module_dtypes = []
        module_size = 0
        for param_name in param_names:
            param = params[param_name]
            tensor = gather_tensor_fn(param)
            tensor = tensor.to(dtype).detach().contiguous()
            shape = get_shape_fn(param_name, param, tensor)
            module_tensors.append(tensor)
            module_names.append(param_name)
            module_shapes.append(shape)
            module_dtypes.append(str(dtype))
            module_size += tensor.nbytes
        if current_size > 0 and current_size + module_size > threshold_bytes:
            yield WeightChunk(names=batch_names, dtypes=batch_dtypes, shapes=batch_shapes, tensors=batch_tensors)
            batch_tensors = []
            batch_names = []
            batch_shapes = []
            batch_dtypes = []
            current_size = 0
        batch_tensors.extend(module_tensors)
        batch_names.extend(module_names)
        batch_shapes.extend(module_shapes)
        batch_dtypes.extend(module_dtypes)
        current_size += module_size
    if batch_tensors:
        yield WeightChunk(names=batch_names, dtypes=batch_dtypes, shapes=batch_shapes, tensors=batch_tensors)

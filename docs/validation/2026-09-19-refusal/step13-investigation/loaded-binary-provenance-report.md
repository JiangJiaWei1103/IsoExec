# Deleted or replaced loaded-binary provenance

Production run `sckdzlus` exited during the first generation's end-step diagnostic, before completing its first training update. The traceback enters `process_receipt` → `loaded_extensions` → `Path.stat()` and raises `FileNotFoundError` for `cuda_utils.cpython-312-x86_64-linux-gnu.so (deleted)`. This failure concerns diagnostic metadata collection; it does not establish a numerical cause for the earlier router replica divergence.

Evidence: `/mnt/local_store/isoexec-sm90-prod/isoexec-router-audit-dapo35-20260919T1834Z/logs/infra-260919_183411.log` (the run's `infra*.log` traceback contains the failing mapping). The mapped object lives under the run's shared `build/triton/KUUFFY2WZQZWRIRN2CVNQIB5FHIFONI4UCQIU2SIASOWQRIQL4EA/` cache key.

## Why a same-run cache build can do this

Installed Triton `runtime/build.py:74–98` performs a cache lookup, compiles on a miss, writes the result, and loads it. The lookup/build/write sequence has no interprocess lock. `runtime/cache.py:102–125` writes a PID/UUID temporary file and then atomically replaces the shared final pathname with `os.replace`. Thus concurrent initial cache misses can produce this legal ordering:

1. Process A and process B both miss the same helper cache entry.
2. A publishes and loads inode A.
3. B publishes inode B at the same pathname.
4. A still maps inode A; Linux marks that mapping's pathname with ` (deleted)`.

This mechanism explains the observed mapping without requiring anyone to remove the production cache. The available traceback does not independently identify which process performed the replacement. `run-production.sh` supplies one shared per-run `TRITON_CACHE_DIR`, so this path is applicable to the launcher.

The old receipt code treated the kernel's literal ` (deleted)` suffix as part of a pathname. Simply removing that suffix and hashing the replacement would be incorrect: those bytes need not be the bytes belonging to the mapped inode.

## Receipt and replay changes

[Bundle provenance](../../../../isoexec/debug/refusal/bundle.py:57) now groups `/proc/self/maps` segments by **pathname, device and inode**. It keeps each mapping identity, including simultaneous old/new versions at one pathname. For each identity it:

- Opens the pathname and verifies the opened device/inode against the mapping.
- If necessary, tries `/proc/self/map_files/<range>` and existing open descriptors for the original inode.
- Pins the successfully opened file through `/proc/self/fd` while hashing. Device, inode, size, modification time and change time delimit the digest cache and are checked before/after hashing.
- Records `status=unavailable`, the mapping identity and the reason if the original bytes cannot be read. It never substitutes a replacement's digest or treats a historical cached hash as a current verified read.

The existing `extensions` path/digest dictionary remains for unambiguous verified entries. The new `extension_provenance.libraries` list is authoritative for individual mappings. `complete` is false for any unavailable original or distinct verified versions at one pathname; `conflicting_paths` identifies the latter. The bundle's aggregate `extension_provenance_complete` also accounts for saved engine receipts, not just the driver's current libraries.

An incomplete receipt is persisted without turning a clean generation into a diagnostic exception. [Replay](../../../../isoexec/debug/refusal/replay.py:20) refuses incomplete or conflicting recorded/current provenance unless `--force` is explicitly supplied. Override results retain the errors. Existing manifests containing only the legacy extension digest dictionary remain supported. Two different inodes with identical binary bytes are retained separately and do not create a false version conflict.

This is provenance of the backing ELF file, not a checksum of relocated executable pages or arbitrary live process memory. It does not claim that hashing an ELF proves the runtime's numerical behavior.

## Recovery limitation and prevention

A direct CPU probe on this host confirms that opening an otherwise valid `/proc/self/map_files/<range>` raises `PermissionError: EPERM`. Once a dynamic loader has closed its descriptor and the original inode has been unlinked, the original complete ELF generally cannot be recovered through these interfaces. The fix therefore cannot fabricate complete historical provenance for this failed run.

The narrow prevention for the observed helper is to **serially prewarm Triton's `CudaUtils` in the final per-run cache before parallel workers start**, using the same interpreter, environment and `TRITON_CACHE_DIR`:

```python
from triton.backends.nvidia.driver import CudaUtils
CudaUtils()
```

Installed `backends/nvidia/driver.py:65–72` compiles/loads this helper; its `driver.c:1422` module initializer creates Python types and methods without invoking `cuInit` or a GPU operation. Subsequent worker lookups take the existing-file branch instead of compiling and replacing this helper. The production launcher now performs this CPU-only prewarm before parallel startup, checking that the resolved cache stays inside the private run output. The tiny-test wrapper also performs the equivalent invocation before workers start. This does not launch a production job. The installed `TRITON_CACHE_DIR` knob is a literal directory, with no built-in process-ID placeholder. Splitting the entire kernel cache per process would be broader and duplicate compilation/storage.

A search of the installed Triton package finds no other NVIDIA `compile_module_from_src` caller; the other backend caller builds AMD `hip_utils`. Prewarming prevents the identified ordinary helper race; it is not a guarantee against every future replacement or externally modified binary. The honest incomplete/conflict receipt remains necessary.

## Validation

Focused CPU suite: **32 passed in 9.05 seconds**, covering existing bundle/replay behavior plus nine new cases in [test_extension_provenance.py](../../../../isoexec/debug/refusal/tests/test_extension_provenance.py). The cases use actual Linux `mmap`, `unlink` and atomic `os.replace`, with controlled descriptors and map-file permission denial. They cover:

- Unchanged mapped-file hashing and exact original-byte recovery after replacement through a retained descriptor.
- Unlinked/replaced inaccessible originals, including a previously cached digest, remaining explicitly unavailable.
- Two simultaneously mapped versions retaining both identities and refusing strict replay when their digests differ.
- Identical bytes in two inodes remaining complete and replay-compatible.
- Mutation while hashing being rejected.
- Driver and saved-engine incompleteness propagating into the aggregate manifest and strict replay.

A fresh CPU process also collected **90 mapped libraries, complete=true, zero conflicts, zero unavailable entries** through the real receipt function. The exact production-launcher prewarm heredoc was then executed against a fresh external cache, followed by **eight concurrent fresh CPU processes** constructing `CudaUtils`: all eight mapped the same device/inode/SHA-256, none had a deleted mapping, and the cache inode, size, modification time and change time remained unchanged. This passed in 0.84 seconds with `CUDA_VISIBLE_DEVICES` empty. Reproducer and output: `/mnt/local_store/refusal-work-20260919/extension-cache-prewarm/validate.py` and `receipt.json`. Ruff check and format check passed for all changed Python files. No GPU work was used, and no production cache was changed by this validation.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /mnt/local_store/isoexec-build-clean/envs/core/bin/python -m pytest \
  isoexec/debug/refusal/tests/test_extension_provenance.py \
  isoexec/debug/refusal/tests/test_bundle.py isoexec/debug/refusal/tests/test_replay.py \
  --confcutdir=isoexec/debug/refusal/tests -p no:cacheprovider \
  --basetemp=/mnt/local_store/refusal-work-20260919/extension-provenance-pytest-final -q
```

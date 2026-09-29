# attention/tests

Claim -> test:
- `attention.core.mla` has TWO declared impls that are NOT twins (`fa3_absorbed_ns1`,
  `sm90_absorbed_segtree`), so WHICH one a host runs is a decision about bits -> `mla_segtree_seam_biteq_gpu.py`
  (1 GPU; five claims: the selection is a pure function of `seg_tokens`, the resolved callable is the kernel at
  the span it recorded, and three negative controls -- the two recipes must differ, two spans must differ, and
  the execution digest must rotate on either. The kernel-level trainer-vs-engine seam for the SEG-tree recipe is
  NOT here: it is the `logprob_contract` relation of `../mla_sm90/tests/`)
- `attention.varlen:vllm_flash_ns1` `bitwise_equal_to: varlen_custom` -> `varlen_vllm_flash_ns1_gpu.py` (1 GPU; covers the `non_contiguous` hazard)
- `attention.gate:compiled_sigmoid_gate_fp32` is a VENDORED copy of megatron's `Attention._apply_output_gate` -> `attention_gate_biteq_gpu.py` (1 GPU; bitwise vs upstream on both models' real per-rank widths, covers the `subnormals` hazard) and `test_attention_gate_provenance_cpu.py` (the scheduled re-diff, CPU, pytest)
- `attention.core.gqa` / `attention.core.mla` portable state inference ->
  `test_state_inference_cpu.py` (CPU; K/V and latent-cache geometry, dtype,
  granularity, sharding, and metadata validation). These tests do not execute
  kernels or establish runtime state round-trip equality.

The QKV subgroup all-gather tests are gone with the code they gated: `qkv_subgroup_gather.py` was a
monkeypatch on mcore's `SelfAttention.get_query_key_value_tensors` for the bridge-built model, which
is deleted, and the whole module had zero non-test callers (kernel-ownership.md §2b / §5.2).

`attention.qwen35_context_layout:qwen35_context_layout_sm90a` was deregistered from the public
contract: its module/cubin and GPU gate remain in the private repo, so the public tree hashed an
entry nothing could install or check. `*_gpu.py`/`*_dist.py` are run as files, not collected by pytest.

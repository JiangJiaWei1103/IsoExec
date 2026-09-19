# Controlled-gradient native optimizer probe

`optimizer_pipeline_probe.py` isolates the update pipeline from model backward. It uses actual installed Megatron DDP/distributed optimizer and HybridDeviceOptimizer with production CPU AdamW settings; SkyRL's config/scheduler/offload helpers; and IsoExec's production communicator policy, FP32 leaf-view repair, dtype-grouped clipping, and optimizer completion helper.

The model is an external diagnostic parameter carrier: forty FP32 `[256,2048]` routers plus small BF16 dense/expert parameters. The router buffer must be exactly 83,886,080 bytes, layer-1 offset 19,922,944 floats, with one bucket. Native TP4/DP2/EP8/ETP1 groups determine ownership. The program asserts owners4/5/6/7 hold the entire focal router and records each actual group and layout.

For 128 updates, gradients are deterministically identical within TP but differ across DP. Alternating magnitudes exercise clipped and unclipped updates. Actual production LR warmup and weight decay apply. Every fourth update executes actual SkyRL offload/reload helpers. Hooked CPU Adam and native update boundaries record layer-1 gradients, moments, step count and parameter hashes; all forty routers' final weight hashes are compared across all eight ranks after each update. Intermediate owned-state hashes compare ranks4/5/6/7. A first disagreement saves all focal snapshots plus all final router tensors once per rank and exits.

An optional negative control `--inject-update 2` flips one bit in owner6's pinned CPU gradient after its D2H completion, before Adam. Expected result is `CONTROL_CAUGHT`, with first mismatch `cpu_before.grad`. It does not modify any production artifact or source.

Outputs are JSONL per rank, setup JSON, rank-local failure tensor dumps when needed, and `result.json`. All generated files remain below this directory. No Ray operations occur.

The launcher sources the private production environment; it retains all six private SM90 build paths and supplies task-local temp/bytecode directories. GPU allocation is owned by the parent agent. Example commands require explicit allocation before use:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
OPTIMIZER_PROBE_OUT=/mnt/local_store/refusal-work-20260919/step13-investigation/optimizer-128 \
OPTIMIZER_PROBE_UPDATES=128 \
/mnt/local_store/refusal-work-20260919/step13-investigation/run-optimizer-probe.sh
```

Limitations: this tests controlled gradients, not their model-backward producers, production activation/scratch pressure, or full BF16 parameter geometry. CPU boundary snapshots synchronize the current CUDA stream and may mask timing-sensitive faults. A clean run is an exclusion under these conditions, not a demonstrated fix. It cannot reconstruct historical gradients or Adam state absent from the failed run's receipts.

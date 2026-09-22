# Refusal diagnostics

This package contains engine boundary capture, resident weight fingerprints,
trainer update checks, source provenance, refusal bundles, and replay support.
SkyRL integration calls these modules through `isoexec.debug.refusal`.

The replay CLI is `python -m isoexec.debug.replay_refusal BUNDLE`. Investigation
probes, launchers, and passive observers live in
[`../tools/refusal_investigation`](../tools/refusal_investigation/). The tiny GPU
replay validation executable is
[`../tools/tests/test_refusal_replay_gpu.py`](../tools/tests/test_refusal_replay_gpu.py).
Generic training entrypoints remain in the repository's `tools/validation`.

The package relocation preserves artifact schemas, fingerprint arithmetic,
collective exchange keys, and numerical providers. Recorded paths in historical
receipts remain historical evidence; replay still checks source and extension
provenance. There are no compatibility modules at the former locations.

Run CPU checks with the selected repository on `PYTHONPATH`,
`CUDA_VISIBLE_DEVICES=''`, bytecode disabled, and external temporary/cache paths:

```bash
python -m pytest -q isoexec/debug/refusal/tests \
  --ignore=isoexec/debug/refusal/tests/test_weights_gpu.py \
  --confcutdir=isoexec/debug/refusal/tests -p no:cacheprovider
```

GPU probes and production launchers require separately allocated GPUs. Moving a
launcher or running its CPU checks does not validate a new production run.

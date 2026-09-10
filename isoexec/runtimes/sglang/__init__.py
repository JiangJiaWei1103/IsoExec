"""SGLang host for the unified model (design 04 section 4; rulings A9, A19, A23, A25, A30, A31).

Package layout (every module imports side-effect-free, A20; SGLang itself is imported lazily inside the
functions that run in an SGLang worker, so the translations/refusals are CPU-testable without it):

* ``entry``    -- ``EntryClass`` for ``SGLANG_EXTERNAL_MODEL_PACKAGE`` (the class NAME is the arch string
                 SGLang dispatches on), the ``--json-model-override-args`` payload and the deterministic
                 engine kwargs.
* ``wrapper``  -- ``UnifiedModelSGLangWrapper``: ``forward(input_ids, positions, forward_batch)`` ->
                 ``SequenceContext`` -> our model; ``LogitsProcessorOutput`` from the model's own fp32 head.
* ``bindings`` -- ``ForwardBatch`` -> step facts / ``SequenceContext`` translation, the two attention
                 bindings (pinned torch-FA3 varlen over SGLang's token pool; SGLang's own FA3 as the
                 recorded, evidence-gated alternative), the cpr GDN state layer, page-table math.
* ``install``  -- deterministic-mode mapping (refusals over ``ServerArgs``; SGLang's batch-invariant
                 aten library refused in favour of the pinned trainer kernels; the sampler / input-logprob
                 ``log_softmax`` sites routed through the rowinv leaf-tree chain).
* ``weights``  -- the update protocol ``pause -> update(direct, canonical names, weight_version) -> flush
                 -> resume`` with the engine-side checksum gate (an SGLang ``custom_weight_loader``).

SGLang's registry imports EVERY module of this package looking for ``EntryClass``; nothing here may
run at import.
"""

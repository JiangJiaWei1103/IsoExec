"""The eager host (design 04 section 5, round-4 D5): TP=1, no capture, no state pools.

``api.build(host="eager")`` places the model folder's ``isoexec.nn`` tree at the trivial placement
-- materialize, then load the HF safetensors through the dialect map and the packing recipes --
against the EXACT kernels the production Megatron trainer runs.

Those kernels are installed by ``runtimes/trainer_installs.py`` and not here: they are
process-wide, both engine wrappers install the same ones, and a module named after the smallest
trainer host was the wrong place for every caller but one. Importing this package has no side
effects and re-exports nothing -- ``api.build`` reaches ``host._build_eager_model`` and there is
nothing else in the package to reach.
"""

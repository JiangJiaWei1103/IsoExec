# Shared GDN infrastructure

`gdn_cpr_sm90` is the production arithmetic provider. This package owns the
state and helper objects used by the family facade, CPR engine, convolution
installation, and retained reference execution paths:

- `gdn_recurrent_state`, `gdn_cpr_state`: slot ownership, row bookkeeping,
  reference state pools, layer registry, and optional boundary-store hooks.
- `gdn_cpr_sleep`: the single arena registry and sleep/wake lifecycle owner.
- `gdn_ops`: configuration, convolution adapters, and reference compositions.
- `packed_meta_cache`, `conv_metadata`: packed-sequence metadata and caches.
- `gdn_fla_backward`: the lazy external FLA backward loader used by CPR training.
- `gdn_fused_split`, `gdn_cpr_rows`, `gdn_cpr_scatter`: helpers used by shared
  state methods; `gdn_native_core_bv64` is retained by reference state arithmetic.
- `gdn_cpr`, `gdn_matched_prep_gate`, `vendored_fla`: retained
  reference arithmetic and independent numerical checks. These are not selected
  as a production GDN backend. Independent mathematical oracles remain in
  `../reference.py` and `../gdn_cpr_sm90/reference.py`.

Import these canonical modules directly within GDN. External callers use the
architecture-neutral `isoexec.ops.gdn` facade. Its attributes are resolved live,
so convolution installation changes the same module objects seen by all callers.
Vendored FLA provenance is recorded in `vendored_fla/PROVENANCE.json`.

Production arithmetic tests live in `../gdn_cpr_sm90/tests/`.

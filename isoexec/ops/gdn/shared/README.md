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
The vendored FLA source and provenance hashes are unchanged by this relocation.

The superseded token-recurrence CUDA backend (`gdn_sm90`) and its exclusive
extension, state implementation, and tests have been removed. CPR kernel
qualification remains in `../gdn_cpr_sm90/tests/`.

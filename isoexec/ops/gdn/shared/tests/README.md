# Shared GDN tests

CPU tests cover shared state ownership, slot maps, sleep-buffer snapshots,
packed metadata, FLA loading, convolution VJP reference behavior, and helper
admission. `test_shared_ownership_cpu.py` checks the canonical module identities
and the live convolution installation bridge used by the CPR provider.

Retained GPU scripts check reference arithmetic and vendored kernel provenance:

- `gdn_native_kernel_parity_test_gpu.py`: native/reference compositions.
- `gdn_vendor_biteq_gpu.py`: vendored FLA kernels against the independent vendor.
- `gdn_conv_vjp_biteq_gpu.py`: convolution VJP against its eager reference.
- `gdn_vendor_throughput_gpu.py`: vendor/reference performance comparison.

These scripts remain reference evidence. Production CPR arithmetic qualification
is owned by `../../gdn_cpr_sm90/tests/`; the retired token-recurrence backend's
exclusive kernel and state tests have been removed.

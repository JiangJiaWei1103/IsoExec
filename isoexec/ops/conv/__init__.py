"""`conv.short` -- the width-4 causal depthwise convolution in front of the GDN core.

Split out of `ops/gdn/` per kernel-ownership.md 5.4: the kernel is shared by the chunked, the
recurrent and the CPR compositions, and by the engine's decode-side window slide, so it is its own
op rather than a detail of any one of them. The op id and its registrations stay in
`ops/gdn/_register.py`, which is where the sites that use it are declared.
"""

"""Default-off source lowering retains b47ebd12's kernel, launch and dispatch statements.

This checks source identity after choosing the false constexpr branches. It is
not a claim about compiler output or GPU parity; the existing GPU battery is
still required for the newly compiled extension.
"""

import hashlib
import re
from pathlib import Path

SOURCE=Path(__file__).resolve().parents[1]/"csrc/decode.cu"
BASELINE_DIGESTS={
    "kernel":"07469862fa7ba829d034761e08616c2cb2030aa4ffc3633388966036d45435af",
    "launch":"8395b90d8605283b41b74a0441d203f46acb825bcf2f04f07eeedc1babef894b",
    "dispatch":"d13f3369f892da42575c01b7381758b86a1bcdf9a2f43dceaac48e47be623799",
}


def _without_comments(text):
    return re.sub(r"//[^\n]*|/\*.*?\*/","",text,flags=re.DOTALL)


def _block(text,start):
    opening=text.index("{",start)
    depth,end=1,opening+1
    while depth:
        depth+=(text[end]=="{")-(text[end]=="}")
        end+=1
    return opening,end


def _body(source,marker):
    text=_without_comments(source)
    start,end=_block(text,text.index(marker))
    return text[start+1:end-1]


def _digest(text):
    # Keep string literals intact, including inline PTX, while ignoring indentation.
    text="".join(re.findall(r'"(?:\\.|[^"\\])*"|[^\s]+',text))
    return hashlib.sha256(text.encode()).hexdigest()


def test_disabled_kernel_has_exactly_the_original_statements():
    source=SOURCE.read_text()
    assert "template <int R, bool ByRequest = false, bool LateState = false, bool Ordered = false>" in source
    body=_body(source,"void decode_kernel(")
    body=body.replace('  static_assert(!LateState || ByRequest, "late state loads require request-owned state");','')
    body=body.replace('  static_assert(!Ordered || (ByRequest && R == 1 && !LateState), '
                      '"grid order is built for R1 request-owned state");','')
    body=body.replace("lane_seq<Ordered>(p, head / p.hv)","head / p.hv")
    assert "Ordered" not in body
    marker="if constexpr (!LateState)"
    start=body.index(marker)
    opening,end=_block(body,start)
    body=body[:start]+body[opening+1:end-1]+body[end:]
    marker="if constexpr (LateState) {"
    start=body.index(marker)
    _,end=_block(body,start)
    body=body[:start]+body[end:]
    body=body.replace("uint32_t late_sa[8][4];","")
    body=body.replace("if constexpr (LateState) mma(acc, late_sa[ks], b);","")
    body=body.replace("else mma(acc, sa[u][ks], b);","mma(acc, sa[u][ks], b);")
    assert "LateState" not in body
    assert _digest(body)==BASELINE_DIGESTS["kernel"]


def test_disabled_launch_and_host_dispatch_match_the_original_statements():
    source=SOURCE.read_text()
    launch=_body(source,"void launch(").replace("decode_kernel<R, ByRequest, LateState, Ordered>",
                                                "decode_kernel<R, ByRequest>")
    assert _digest(launch)==BASELINE_DIGESTS["launch"]
    wrapper=_body(source,"void gdn_cpr_decode(")
    assert _digest(wrapper)==_digest("""
        gdn_cpr_decode_impl(q,k,v,a,b,A_log,dt_bias,state,slot_in,slot_out,out,scale,split,
                            work,work_indices,false);
    """)
    body=_body(source,"void gdn_cpr_decode_impl(")
    start=body.index("if (order) {")
    _,end=_block(body,start)
    body=body[:start]+body[end:]
    body=body.replace("auto dispatch = [&](auto format, auto scheduling)","auto dispatch = [&](auto format)")
    body=body.replace("constexpr bool LateState = decltype(scheduling)::value;","")
    for split in (1,2,4,8):
        body=body.replace(f"launch<{split}, ByRequest, LateState>",f"launch<{split}, ByRequest>")
    start=body.index("if (work) {")
    _,end=_block(body,start)
    final="else dispatch(std::false_type{}, std::false_type{});"
    end=body.index(final,end)+len(final)
    body=body[:start]+"if (work) dispatch(std::true_type{}); else dispatch(std::false_type{});"+body[end:]
    assert "late_state" not in body and "LateState" not in body and "order" not in body
    assert _digest(body)==BASELINE_DIGESTS["dispatch"]

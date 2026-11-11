# FP32 leaf inverse fix (development record)

## Scope and design

- Base: main `238a8ec002c45fe65ef956b17ed7c014153c1f42`; Arch22 Prepare only. Public API, tiling, workspace layout, Arch35 and test tolerances stay unchanged.
- Reuse the existing FP32 Lower and LeafInverse32/64 path for both norm modes. Fused L2 normalization does not bound cancellation error in the BF16 inverse power products.
- Preserve the retired `g_` buffer, initialize leaf gather indices, publish BF16 leaves through Payload, then consume them in Cube with the existing lower-ready/work-free protocol. Keep unrelated helpers to minimize this temporary fix.
- Reference: CHUNK_INDEPENDENT V1 (`a78efa9512dfa64c20b2a58a75e84e88a054d694`); this existing operator retains its value-head-pair mapping. See `design_a2.md` for the affected Lower, leaf inverse and merge stages.

## Evidence and remaining validation

- The operator and its ATK cases are unchanged between `9f3bcfcfbdde17e6fc06d79febc3a8d42f3318fd` and this main baseline. The previous candidate used the same FP32 leaf operations and additionally removed unused Cube helpers.
- Previous A3/CANN9.2.1 candidate: frozen AISBench failure replay finite 3/3, output/state bitwise equal to the explicit V2 FP32 control. Original AISBench24 model A/B: all16 workers finite; output tokens match15/24, so model equivalence is not established.
- Previous candidate and baseline ATK:198/200 precision passes,0 execution failures. Cases123/195 fail in both; their captured inputs and NPU/CPU outputs are bitwise unchanged. This is not full precision acceptance.
- Current minimal branch: A3/CANN9.2.1 native Prepare build and packaging passed. Issue coverage passed; scoped static review adds no findings against main after excluding the checkout-parent path false positives. Existing DFX findings remain. Previous device results are supporting evidence, not a new device run of this commit. No new performance or sanitizer claim.

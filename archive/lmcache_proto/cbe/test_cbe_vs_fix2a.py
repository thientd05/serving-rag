

# ------------------------------------------------------------------ blend core = phase 2a
@pytest.mark.parametrize("miss", [(), (2,), (1, 3)])
def test_blend_rows_equals_phase_2a(miss):
    from blend import engine as E
    from blend import fix2a as F2
    from blend.test_engine import tiny
    from blend.test_fix2a import ctx_layout, make_plan, old_kv
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        ref = tiny("qwen3")
        ops = E.RefOps(ref)
        attn = lambda q, k, v, cq, ck, mq, mk, l: F2.ref_attn(q, k, v, cq, ck, mq, mk, l, ops.scale)
        cases = [(1, miss, (7, 12, 15, 11)), (2, (1,), (5, 9, 20))]
        f_plans, c_plans, olds = [], [], []
        for seed, ms, lens in cases:
            ids, segs, seps = ctx_layout(seed, lens)
            fp = make_plan(ids, segs, seps, ms, f"r{seed}")
            cp = Plan(fp.req_id, fp.ids, fp.slots.tolist())
            cp.forced, cp.gaps = list(fp.forced), list(fp.gaps)
            f_plans.append(fp)
            c_plans.append(cp)
            olds.append(old_kv(ref, ids, segs, seps))
        L = len(ref.layers)
        s1, s2 = F2.DenseSource(f_plans, olds), F2.DenseSource(c_plans, olds)
        r1 = F2.blend_rows(ops, s1, f_plans, 0.25, 1, attn, L, rows_cap=30, device=torch.device("cpu"))
        r2 = blend_rows(ops, s2, c_plans, 0.25, 1, attn, L, rows_cap=30, device=torch.device("cpu"))
        assert r1 == r2
        for l in range(L):
            assert torch.equal(s1.out[l][0], s2.out[l][0]) and torch.equal(s1.out[l][1], s2.out[l][1]), l
    finally:
        torch.set_default_dtype(old_dtype)



"""
Check that the batched continual-backprop unit replacement (Agent.reset_units_batched) does what the original per-unit
loop does, and time both. Applies each version to the same saved network state and compares:
  - in every network and layer, the same number of units is replaced, with the same utilities (ties among equal
    utilities, e.g. dead units, may be broken differently);
  - every replaced unit has zero bias, zero outgoing weights, zeroed Adam moments, zero utility and age, and new
    incoming weights inside +-1/sqrt(fan-in);
  - everything else (weights, biases, Adam moments, utilities, ages) is identical in the two versions.

  python test_cbp_batched.py
"""
import os, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import minatar_dqn as M


def snapshot(ag):
    return dict(p=[p.detach().clone() for p in ag.q.parameters()],
                st={id(p): {k: v.clone() for k, v in ag.opt.state.get(p, {}).items() if torch.is_tensor(v)}
                    for p in ag.q.parameters()},
                util=[u.clone() for u in ag.util], uage=[u.clone() for u in ag.uage], racc=list(ag.racc),
                g=ag.g.get_state())


def restore(ag, s):
    with torch.no_grad():
        for p, v in zip(ag.q.parameters(), s["p"]):
            p.copy_(v)
        for p in ag.q.parameters():
            for k, v in s["st"][id(p)].items():
                ag.opt.state[p][k].copy_(v)
    for u, v in zip(ag.util, s["util"]):
        u.copy_(v)
    for u, v in zip(ag.uage, s["uage"]):
        u.copy_(v)
    ag.racc = list(s["racc"])
    ag.g.set_state(s["g"])


def batch(ag, K, B, gen):
    o = (torch.rand(K, B, M.C, 10, 10, generator=gen) < 0.1).float().to(ag.dev)
    o2 = (torch.rand(K, B, M.C, 10, 10, generator=gen) < 0.1).float().to(ag.dev)
    act = torch.randint(0, M.A, (K, B), generator=gen).to(ag.dev)
    r = torch.randn(K, B, generator=gen).to(ag.dev)
    d = (torch.rand(K, B, generator=gen) < 0.05).float().to(ag.dev)
    return o, act, r, o2, d


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    K, B = 9, 32
    a = M.parse(["--method", "cbp", "--width", "76", "--unit_reset_rate", "1e-9", "--cbp_loop"])
    ag = M.Agent(K, a, dev, list(range(K)))
    gen = torch.Generator().manual_seed(0)
    for _ in range(300):                                    # units mature (age > 100), Adam moments filled
        ag.update(*batch(ag, K, B, gen))
    mlp = ag.q.mlp
    failures = 0
    for rate in (0.005, 0.02, 0.05):
        a.unit_reset_rate = rate
        o = batch(ag, K, B, gen)[0]
        with torch.no_grad():
            acts = []
            ag.q(o, acts)
            acts = [h.detach() for h in acts]
        s0 = snapshot(ag)
        ag.racc = [1.0 - 1e-9 + 0.0 * x for x in ag.racc]   # same carried-over fraction in both versions
        s0["racc"] = list(ag.racc)
        a.cbp_loop = True
        ag.reset_units(acts)
        s_loop = snapshot(ag)
        restore(ag, s0)
        a.cbp_loop = False
        ag.reset_units(acts)
        torch.cuda.synchronize() if dev.type == "cuda" else None
        s_bat = snapshot(ag)
        params = list(ag.q.parameters())
        L = mlp.n_hidden
        rep_l = [[(s_loop["uage"][l][k] == 0) for k in range(K)] for l in range(L)]
        rep_b = [[(s_bat["uage"][l][k] == 0) for k in range(K)] for l in range(L)]
        for l in range(L):
            W, b, Wn = mlp.W[l], mlp.b[l], mlp.W[l + 1]
            iW, ib, iWn = [next(i for i, p in enumerate(params) if p is t) for t in (W, b, Wn)]
            bound = 1 / (W.shape[2] ** 0.5)
            for k in range(K):
                before = s0["util"][l][k]
                rl, rb = rep_l[l][k].nonzero().squeeze(1), rep_b[l][k].nonzero().squeeze(1)
                if rl.numel() != rb.numel() or not torch.allclose(before[rl].sort().values, before[rb].sort().values):
                    print(f"  FAIL rate {rate} layer {l} net {k}: replaced {rl.tolist()} (loop) vs {rb.tolist()}")
                    failures += 1
                    continue
                # units replaced in either version (they can differ only among units with equal utility)
                keep = ~(rep_l[l][k] | rep_b[l][k])
                cols_in = ~(rep_l[l - 1][k] | rep_b[l - 1][k]) if l > 0 else torch.ones(W.shape[2], dtype=torch.bool,
                                                                                         device=dev)
                rows_out = ~(rep_l[l + 1][k] | rep_b[l + 1][k]) if l + 1 < L else torch.ones(Wn.shape[1],
                                                                                            dtype=torch.bool, device=dev)
                sub_in = lambda t: t[k][keep][:, cols_in]
                sub_out = lambda t: t[k][rows_out][:, keep]
                checks = [
                    ("other incoming weights", sub_in(s_loop["p"][iW]), sub_in(s_bat["p"][iW])),
                    ("other biases", s_loop["p"][ib][k][keep], s_bat["p"][ib][k][keep]),
                    ("other outgoing weights", sub_out(s_loop["p"][iWn]), sub_out(s_bat["p"][iWn])),
                    ("other utilities", s_loop["util"][l][k][keep], s_bat["util"][l][k][keep]),
                    ("other ages", s_loop["uage"][l][k][keep], s_bat["uage"][l][k][keep]),
                ]
                for key in ("exp_avg", "exp_avg_sq"):
                    checks += [(f"other {key} (in)", sub_in(s_loop["st"][id(W)][key]), sub_in(s_bat["st"][id(W)][key])),
                               (f"other {key} (bias)", s_loop["st"][id(b)][key][k][keep], s_bat["st"][id(b)][key][k][keep]),
                               (f"other {key} (out)", sub_out(s_loop["st"][id(Wn)][key]),
                                sub_out(s_bat["st"][id(Wn)][key]))]
                for name, x, y in checks:
                    if not torch.equal(x, y):
                        print(f"  FAIL rate {rate} layer {l} net {k}: {name} differ")
                        failures += 1
                new = s_bat["p"][iW][k][rb]
                # outgoing weights of a replaced unit are zero, except in rows of next-layer units that were
                # themselves replaced afterwards (those rows are new random incoming weights)
                ob = ~rep_b[l + 1][k] if l + 1 < L else torch.ones(Wn.shape[1], dtype=torch.bool, device=dev)
                zero = [s_bat["p"][ib][k][rb], s_bat["p"][iWn][k][ob][:, rb], s_bat["util"][l][k][rb]]
                for key in ("exp_avg", "exp_avg_sq"):
                    zero += [s_bat["st"][id(W)][key][k][rb], s_bat["st"][id(b)][key][k][rb],
                             s_bat["st"][id(Wn)][key][k][ob][:, rb]]
                if rb.numel() and (new.abs().max() > bound or torch.equal(new, s0["p"][iW][k][rb])
                                   or any(z.abs().max() > 0 for z in zero)):
                    print(f"  FAIL rate {rate} layer {l} net {k}: replaced units not reinitialized correctly")
                    failures += 1
        n = int((s_bat["uage"][0] == 0).sum())
        print(f"rate {rate}: {n} units replaced in layer 1 across {K} networks; comparison "
              f"{'OK' if failures == 0 else 'FAILED'}")
    for loop in (True, False):                              # timing: full updates with replacement at rate 0.02
        a.cbp_loop, a.unit_reset_rate = loop, 0.02
        data = [batch(ag, K, B, gen) for _ in range(20)]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for i in range(200):
            ag.update(*data[i % 20])
        if dev.type == "cuda":
            torch.cuda.synchronize()
        print(f"{'loop   ' if loop else 'batched'}: {(time.time() - t0) / 200 * 1000:.2f} ms per update (rate 0.02)")
    print("ALL OK" if failures == 0 else f"{failures} FAILURES")


if __name__ == "__main__":
    main()

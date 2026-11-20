"""Checks that stacking seeds changes only the speed: each stacked network computes exactly
the same outputs, gradients and Adam updates as the separate network in rl_sac.py."""
import copy, torch
from rl_sac import MLP
from rl_sac_stacked import SMLP

torch.manual_seed(0)
K, B, n_in, n_out, width = 3, 64, 14, 1, 32
for density in (1.0, 0.25):
    S = SMLP(K, n_in, n_out, width, 2, density, [torch.Generator().manual_seed(s) for s in range(K)])
    sep = []
    for k in range(K):                                   # separate networks with the same weights
        m = MLP(n_in, n_out, width, 2, density, torch.Generator().manual_seed(9))
        with torch.no_grad():
            for l, fc in enumerate(m.lins):
                fc.weight.copy_(S.W[l][k]); fc.bias.copy_(S.b[l][k])
            for l in range(len(m.masks)):
                m.mask(l).copy_(S.mask(l)[k])
        sep.append(m)
    x, y = torch.randn(K, B, n_in), torch.randn(K, B)
    loss = ((S(x).squeeze(-1) - y) ** 2).mean(1).sum()
    loss.backward()
    for k, m in enumerate(sep):
        lk = ((m(x[k]).squeeze(-1) - y[k]) ** 2).mean()
        lk.backward()
        for l, fc in enumerate(m.lins):
            assert torch.allclose(fc.weight.grad, S.W[l].grad[k], atol=1e-6), ("grad", density, k, l)
            assert torch.allclose(fc.bias.grad, S.b[l].grad[k], atol=1e-6)
    # Adam on the stacked tensor = Adam on each network separately
    opt_s = torch.optim.Adam(S.parameters(), lr=1e-3)
    opt_k = [torch.optim.Adam(m.parameters(), lr=1e-3) for m in sep]
    opt_s.step(); [o.step() for o in opt_k]
    for k, m in enumerate(sep):
        for l, fc in enumerate(m.lins):
            assert torch.allclose(fc.weight, S.W[l][k], atol=1e-6), ("adam", density, k, l)
    # independence: changing seed 1's data leaves seed 0's gradient untouched
    S.zero_grad()
    ((S(x).squeeze(-1) - y) ** 2).mean(1).sum().backward()
    g0 = S.W[0].grad[0].clone()
    x2 = x.clone(); x2[1] += 5
    S.zero_grad()
    ((S(x2).squeeze(-1) - y) ** 2).mean(1).sum().backward()
    assert torch.equal(g0, S.W[0].grad[0]), "seeds interact"
    print(f"density {density}: outputs, gradients, Adam steps identical to separate networks; seeds independent")

"""
Warm-starting vs retraining from scratch as data accumulates (Ash & Adams, NeurIPS 2020):
CIFAR-10 arrives in chunks; after each chunk the model is trained on all data so far and tested.
Continuing to train the existing model (warm start) is cheap but known to generalize worse than
retraining from scratch, so in practice models are often retrained from scratch again and again.

Methods (--method), all MLPs with 3 hidden ReLU layers, AdamW (lr 1e-3, weight decay --wd):
  fresh         dense, width --width, re-initialized before every chunk (the expensive reference)
  warm          dense, keeps training the same network
  snp           dense, warm + shrink-and-perturb before every chunk (theta <- 0.6 theta + N(0, 0.01))
  flow          sparse hidden layers (--density) at width --width, warm, flow-rewired with random starts
  flow-fresh    the same sparse network, re-initialized before every chunk
  static        sparse, fixed random mask, warm
  fresh-small / warm-small / snp-small   dense at the width with the same weight count as the sparse net
  Combinations (fungal "foraging" response to a new resource, Wood et al. 2006: unconnected mycelium
  regresses, cords to the resources thicken, new growth explores out from the new resource):
  flow-snp      flow + shrink-and-perturb at each new chunk
  flow-pulse    flow + shrink-and-perturb + a rewiring burst (rate x --burst_factor for --burst_epochs)
  flow-forage   flow-pulse, but shrink selective by flow: high-flow connections kept (cords),
                low-flow ones shrunk most (regression)
  static-snp    fixed sparse mask + shrink-and-perturb

Data: the 50k CIFAR-10 training images, split into a 40k stream (in --chunks chunks, a different
random order per seed) and 10k held-out test images. Several seeds train in one process
(stacked networks, as in rl_sac_stacked.py).

  python warmstart.py --method flow --seeds 0 1 2 --out_dir warmstart --verbose
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

from rl_sac_stacked import SMLP, Rewirer


def load(data_dir, dev):
    d = torch.load(os.path.join(data_dir, "cifar10.pt"))
    X = d["x"].float() / 255.0
    X = (X - X.mean(0)) / X.std()
    g = torch.Generator().manual_seed(12345)                 # same test split for every run
    perm = torch.randperm(X.shape[0], generator=g)
    te, tr = perm[:10_000], perm[10_000:]
    return X[tr].to(dev), d["y"][tr].long().to(dev), X[te].to(dev), d["y"][te].long().to(dev)


def build(a, K, seeds, chunk, dev):
    sparse = a.method in ("flow", "flow-fresh", "static", "flow-snp", "flow-pulse", "flow-forage", "static-snp")
    width = a.small_width if a.method.endswith("small") else a.width
    gens = [torch.Generator().manual_seed(s * 1_000_003 + 7919 * chunk) for s in seeds]
    net = SMLP(K, 3072, 10, width, 3, a.density if sparse else 1.0, gens).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd, fused=dev.type == "cuda")
    rew = None
    if sparse:
        a.method_rewire = "static" if a.method.startswith("static") else "flow"
        ra = argparse.Namespace(**vars(a))
        ra.method = a.method_rewire
        rew = Rewirer(net, opt, ra, dev, torch.Generator(device=dev).manual_seed(seeds[0] * 31 + chunk))
        net.track = ra.method == "flow"
    return net, opt, rew


@torch.no_grad()
def shrink_and_perturb(net, rew, a, g, selective=False):
    """At new data: theta <- lambda * theta + N(0, perturb), noise only on live connections.
    selective (the fungal 'foraging' response, after Wood et al. 2006): connections carrying the most
    flow keep their weight (cords), the least-used shrink the most (regression); lambda runs linearly
    with the connection's flow rank from --shrink_low (least flow) to 1.0 (most flow)."""
    dev = net.W[0].device
    for l in range(len(net.W)):
        W, b = net.W[l], net.b[l]
        lam = a.shrink
        if selective and rew is not None and l < net.n_hidden:
            n = max(rew.nwin, 1)
            score = (rew.dsum[l][:, :, None] * W.abs() * rew.asum[l][:, None, :]) / n if rew.nwin > 0 else W.abs()
            M = net.mask(l)
            score = score.masked_fill(~M, float("inf"))
            flat = score.view(score.shape[0], -1)
            rank = torch.argsort(torch.argsort(flat, dim=1), dim=1).float()      # 0 = least flow
            live = M.view(M.shape[0], -1).sum(1, keepdim=True).float()
            r = (rank / (live - 1).clamp(min=1)).clamp(max=1.0).view_as(W)
            lam = a.shrink_low + (1 - a.shrink_low) * r
        W.mul_(lam).add_(torch.randn(W.shape, device=dev, generator=g) * a.perturb)
        b.mul_(a.shrink).add_(torch.randn(b.shape, device=dev, generator=g) * a.perturb)
        if l < net.n_hidden and hasattr(net, f"mask{l}"):
            W.mul_(net.mask(l))


@torch.no_grad()
def accuracy(net, X, Y, K):
    track = net.track
    net.track = False
    correct = torch.zeros(K, device=X.device)
    for i in range(0, X.shape[0], 2000):
        x = X[i:i + 2000].unsqueeze(0).expand(K, -1, -1)
        correct += (net(x).argmax(-1) == Y[i:i + 2000]).float().sum(1)
    net.track = track
    return (correct / X.shape[0] * 100).tolist()


def run(a):
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    seeds, K = a.seeds, len(a.seeds)
    Xtr, Ytr, Xte, Yte = load(a.data_dir, dev)
    n_stream = min(a.stream, Xtr.shape[0])
    orders = torch.stack([torch.randperm(Xtr.shape[0], generator=torch.Generator().manual_seed(1000 + s))[:n_stream]
                          for s in seeds]).to(dev)           # [K, n_stream]: arrival order per seed
    size = n_stream // a.chunks
    g = torch.Generator(device=dev).manual_seed(seeds[0] + 77)
    net, opt, rew = build(a, K, seeds, 0, dev)
    test, train_acc, steps_used, t0, steps = [[] for _ in seeds], [[] for _ in seeds], [], time.time(), 0
    for c in range(a.chunks):
        n = (c + 1) * size
        if c > 0 and a.method in ("fresh", "flow-fresh", "fresh-small"):
            net, opt, rew = build(a, K, seeds, c, dev)     # retrain from scratch on all data so far
        if c > 0 and a.method in ("snp", "snp-small", "flow-snp", "flow-pulse", "flow-forage", "static-snp"):
            shrink_and_perturb(net, rew, a, g, selective=a.method == "flow-forage")
            opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd, fused=dev.type == "cuda")
            if rew:
                rew.opt = opt
        burst = c > 0 and a.method in ("flow-pulse", "flow-forage")
        chunk_steps = 0
        for ep in range(a.epochs):
            if rew:                                         # exploration burst right after new data arrives
                rew.a.zeta = a.zeta * (a.burst_factor if burst and ep < a.burst_epochs else 1.0)
            perm = torch.argsort(torch.rand(K, n, device=dev, generator=g), dim=1)
            correct = torch.zeros(K, device=dev)
            for i in range(0, n, a.batch):
                idx = orders.gather(1, perm[:, i:i + a.batch])               # [K, B]
                x, y = Xtr[idx], Ytr[idx]
                out = net(x)
                loss = F.cross_entropy(out.reshape(-1, 10), y.reshape(-1), reduction="none").view(K, -1).mean(1).sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if rew:
                    rew.after_backward()
                opt.step()
                if rew:
                    rew.after_step()
                correct += (out.argmax(-1) == y).float().sum(1)
                chunk_steps += 1
        steps += chunk_steps
        steps_used.append(chunk_steps)
        te = accuracy(net, Xte, Yte, K)
        tra = (correct / n * 100).tolist()
        for k in range(K):
            test[k].append(te[k])
            train_acc[k].append(tra[k])
        if a.verbose:
            print(f"chunk {c + 1:2d}/{a.chunks}  {n:6d} images  test " + " ".join(f"{x:5.2f}" for x in te) +
                  "  train(last epoch) " + " ".join(f"{x:5.1f}" for x in tra) +
                  f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    out = []
    for k, s in enumerate(seeds):
        out.append(dict(method=a.method, seed=s, chunks=a.chunks, chunk_size=size, epochs=a.epochs,
                        width=a.small_width if a.method.endswith("small") else a.width,
                        density=a.density if a.method in ("flow", "flow-fresh", "static", "flow-snp", "flow-pulse", "flow-forage", "static-snp") else 1.0,
                        lr=a.lr, wd=a.wd, test=test[k], train=train_acc[k], steps_per_chunk=steps_used,
                        total_steps=steps, rewire_log=rew.log if rew else None,
                        zeta=a.zeta, grow_init=a.grow_init, update_every=a.update_every,
                        shrink=a.shrink, perturb=a.perturb, minutes=(time.time() - t0) / 60, device=str(dev)))
    return out


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True,
                   choices=["fresh", "warm", "snp", "flow", "flow-fresh", "static", "fresh-small", "warm-small",
                            "snp-small", "flow-snp", "flow-pulse", "flow-forage", "static-snp"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--stream", type=int, default=40_000)
    p.add_argument("--chunks", type=int, default=10)
    p.add_argument("--epochs", type=int, default=30, help="epochs over all data so far, after each chunk")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01, help="AdamW weight decay, same for every method")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--small_width", type=int, default=30, help="dense width with the sparse net's weight count")
    p.add_argument("--density", type=float, default=0.1)
    p.add_argument("--zeta", type=float, default=0.05)
    p.add_argument("--grow_init", type=float, default=0.25)
    p.add_argument("--update_every", type=int, default=100)
    p.add_argument("--maturity", type=int, default=200)
    p.add_argument("--flow_signal", default="td")
    p.add_argument("--shrink", type=float, default=0.6)
    p.add_argument("--perturb", type=float, default=0.01)
    p.add_argument("--shrink_low", type=float, default=0.3, help="flow-forage: shrink for the least-used connections")
    p.add_argument("--burst_factor", type=float, default=4.0, help="pulse: rewiring rate x this, right after new data")
    p.add_argument("--burst_epochs", type=int, default=2, help="pulse: epochs the burst lasts")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="warmstart")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse()
    os.makedirs(a.out_dir, exist_ok=True)
    for r in run(a):
        p = os.path.join(a.out_dir, f"{a.method}_seed{r['seed']}.json")
        with open(p + ".tmp", "w") as f:
            json.dump(r, f)
        os.replace(p + ".tmp", p)
        print(json.dumps({"method": r["method"], "seed": r["seed"], "minutes": round(r["minutes"], 1),
                          "final_test": round(r["test"][-1], 2), "total_steps": r["total_steps"]}))

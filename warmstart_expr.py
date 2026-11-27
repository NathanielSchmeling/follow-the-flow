"""
Warm-starting vs retraining from scratch as data accumulates (Ash & Adams, NeurIPS 2020), with the paper's own learners.

CIFAR-10: 40,000 training images arrive in --chunks equal chunks (a different order per seed); after each chunk the model
trains for --epochs passes over ALL data so far, then is tested on 10,000 held-out images (the same split for every run).
  --mode fresh   the network (and learner) is re-initialized before every chunk: retraining from scratch
  --mode warm    the same network keeps training
  --mode snp     warm, plus shrink-and-perturb before every new chunk (Ash & Adams): theta <- shrink*theta + N(0, noise^2)
                 for every weight and bias; in sparse layers only existing connections get noise (the mask is kept)

The learner is built exactly as in plasticity_expr.py from the same flags (method, width, lr, L2, flow rewiring, unit
resets, Smooth-Leaky, effective-rank step, ...), so the settings selected in the paper's studies can be passed unchanged.
Task-stream flags of plasticity_expr.py (--tasks, --images_per_task, --epochs_per_task, --benchmark) are accepted and
ignored. Online training is SGD with the method's own batch size.

  python warmstart_expr.py --mode warm --method flow-dst ... --out run.json
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plasticity_expr as PE
import newbase as NB


def load(data_dir, dev):
    d = torch.load(os.path.join(data_dir, "cifar10.pt"))
    X = d["x"].float() / 255.0
    X = (X - X.mean(0)) / X.std()
    g = torch.Generator().manual_seed(12345)                 # same held-out split for every run
    perm = torch.randperm(X.shape[0], generator=g)
    te, tr = perm[:10_000], perm[10_000:]
    return X[tr].to(dev), d["y"][tr].long().to(dev), X[te].to(dev), d["y"][te].long().to(dev)


def build(a, dev, init_seed):
    """network + learner as in plasticity_expr.run (the same branches); init_seed fixes the initial weights"""
    torch.manual_seed(init_seed)
    gen = torch.Generator(device=dev).manual_seed(init_seed)
    net = PE.DeepFFNN(input_size=3072, num_features=a.width, num_outputs=10, num_hidden_layers=a.hidden_layers).to(dev)
    if a.method in ("bp", "l2"):
        learner = PE.Backprop(net=net, step_size=a.lr, opt="sgd", loss="nll",
                              weight_decay=a.l2 if a.method == "l2" else 0.0, to_perturb=False,
                              perturb_scale=0.0, device=dev)
    elif a.method in PE.SPARSE:
        learner = PE.SparseLearner(net, a, dev, gen)
    else:
        sys.exit(f"warmstart_expr.py supports bp, l2 and the sparse methods, not {a.method}")
    return net, learner, gen


@torch.no_grad()
def shrink_perturb(net, learner, shrink, noise, gen, dev):
    for p in net.parameters():
        p.mul_(shrink).add_(torch.randn(p.shape, generator=gen, device=dev) * noise)
    if isinstance(learner, PE.SparseLearner):                  # keep the sparse structure: no new connections
        for l in learner.sparse_idx:
            learner.lin[l].weight.mul_(learner.mask[l])


@torch.no_grad()
def predict(net, learner, X):
    outs = []
    for s in range(0, X.shape[0], 1000):
        x = X[s:s + 1000]
        if isinstance(learner, PE.SparseLearner):
            outs.append(learner.hidden(x, False)[0])          # mean slope for Smooth-Leaky, as in the paper
        else:
            outs.append(net.predict(x)[0])
    return torch.cat(outs)


def run(a, w):
    dev = PE.get_device(a.cpu)
    Xtr, Ytr, Xte, Yte = load(a.data_dir, dev)
    rng = np.random.default_rng(a.seed)
    order = torch.from_numpy(rng.permutation(Xtr.shape[0])[: w.stream]).to(dev)
    per = w.stream // w.chunks
    net, learner, gen = build(a, dev, a.seed * 1000)
    test_acc, train_acc, t0 = [], [], time.time()
    for c in range(w.chunks):
        if c > 0 and w.mode == "fresh":
            net, learner, gen = build(a, dev, a.seed * 1000 + c)
        if c > 0 and w.mode == "snp":
            shrink_perturb(net, learner, w.shrink, w.noise, gen, dev)
        seen = order[: (c + 1) * per]
        for ep in range(w.epochs):
            idx = seen[torch.from_numpy(rng.permutation(seen.numel())).to(dev)]
            correct = total = 0
            for s in range(0, idx.numel(), a.batch):
                b = idx[s:s + a.batch]
                loss, out = learner.learn(Xtr[b], Ytr[b])
                if not torch.isfinite(loss):
                    sys.exit(f"diverged in chunk {c}, epoch {ep}")
                correct += int((out.argmax(1) == Ytr[b]).sum())
                total += b.numel()
        train_acc.append(correct / total)
        test_acc.append(float((predict(net, learner, Xte).argmax(1) == Yte).float().mean()))
        if a.verbose:
            print(f"chunk {c + 1:2d}/{w.chunks}  {seen.numel():6d} images  train {train_acc[-1] * 100:5.1f}%  "
                  f"test {test_acc[-1] * 100:5.1f}%  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    res = dict(method=a.method, mode=w.mode, seed=a.seed, chunks=w.chunks, epochs=w.epochs, stream=w.stream,
               shrink=w.shrink, noise=w.noise, width=a.width, lr=a.lr, batch=a.batch, l2=a.l2,
               test_acc=test_acc, train_acc=train_acc, final_test=test_acc[-1],
               minutes=(time.time() - t0) / 60, device=str(dev))
    if a.method in PE.SPARSE:
        res.update(zeta=a.zeta, grow_init=a.grow_init, sparse_l2=a.sparse_l2, unit_reset_rate=a.unit_reset_rate,
                   density=a.density, update_every=a.update_every, maturity=a.maturity, rewire_log=learner.log)
        res.update(NB.settings(a))
        res.update(first_density=a.first_density, exact_budget=a.exact_budget, trim_every_step=a.trim_every_step,
                   live={str(l): int(learner.mask[l].sum()) for l in learner.sparse_idx},
                   budget={str(l): learner.budget[l] for l in learner.sparse_idx})
    return res


def main(argv=None):
    wp = argparse.ArgumentParser(add_help=False)
    wp.add_argument("--mode", choices=["fresh", "warm", "snp"], required=True)
    wp.add_argument("--chunks", type=int, default=10)
    wp.add_argument("--epochs", type=int, default=10, help="passes over all data so far, after each new chunk")
    wp.add_argument("--stream", type=int, default=40_000)
    wp.add_argument("--shrink", type=float, default=0.6)
    wp.add_argument("--noise", type=float, default=0.01)
    w, rest = wp.parse_known_args(argv)
    a = PE.parse(rest)
    r = run(a, w)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(r, f)
    os.replace(tmp, a.out)
    print(json.dumps({"method": r["method"], "mode": r["mode"], "seed": r["seed"], "minutes": round(r["minutes"], 1),
                      "final_test": round(r["final_test"] * 100, 2)}))


if __name__ == "__main__":
    main()

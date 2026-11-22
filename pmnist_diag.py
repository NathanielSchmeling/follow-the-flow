"""
Diagnostic (no change to any method): does the final method's sparse first layer lose track of the informative pixels
each time permuted MNIST scrambles them?

Hypothesis (from newbase_study.py / er_followup_study.py): on permuted MNIST, where every task permutes the input
pixels, flow rewiring concentrates the first layer's connections on the pixels that carry the digit (about 80% of
MNIST pixels are almost always black, and the flow score includes input activity). After a permutation those positions
are mostly background, so the wiring has to be rebuilt in every task -- a handicap dense networks do not have.

It trains the final method (its confirmed settings, from confirm/mlp_pmnist/final_seed5.json) on permuted MNIST exactly
as plasticity_expr.py does, and at fixed points within each task measures, for the first layer:
  on_now    fraction of connections on pixels that are informative in the current task (nonzero in >= 10% of images)
  on_prev   the same for the previous task's informative pixels
  chance    fraction of all pixels that are informative (what random wiring would give)
  capture   activity the connections see, relative to random wiring (mean over connections of the pixel's mean
            intensity / mean over all pixels; 1 = no better than random)
If the hypothesis holds: at the start of each task on_now falls to about chance (and capture to about 1) while on_prev
is high, and both recover only gradually within the task. If on_now stays high throughout, the hypothesis is wrong.

  python pmnist_diag.py --tasks 50            (about 10-15 minutes on a GPU)
  python pmnist_diag.py --tasks 50 --cpu      (slower)
"""
import argparse, json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plasticity_expr as P
from lop.nets.deep_ffnn import DeepFFNN

POINTS = [0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]      # fractions of a task at which the wiring is measured


def informative(Xt, thr=0.1):
    return (Xt > 0).float().mean(0) >= thr             # [784] bool


def wiring(mask, info_now, info_prev, act):
    """mask [width, 784] of the first layer"""
    m = mask.float()
    n = m.sum()
    on_now = float((m * info_now.float()).sum() / n)
    on_prev = float((m * info_prev.float()).sum() / n) if info_prev is not None else float("nan")
    capture = float((m * act).sum() / n / act.mean())
    return on_now, on_prev, capture


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=50)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out", default="pmnist_diag.json")
    ap.add_argument("--config", default=os.path.join("confirm", "mlp_pmnist", "final_seed5.json"))
    ap.add_argument("--images_per_task", type=int, default=10000)
    ap.add_argument("--data_dir", default="data")
    d = ap.parse_args()

    cfg = json.load(open(d.config))["sweep_config"]
    argv = ["--method", "flow-dst", "--benchmark", "pmnist", "--tasks", str(d.tasks), "--images_per_task",
            str(d.images_per_task), "--lr", "0.1", "--seed", str(d.seed)] \
        + [x for k, v in cfg.items() for x in (f"--{k}", f"{v:g}")] + (["--cpu"] if d.cpu else []) + ["--data_dir", d.data_dir]
    a = P.parse(argv)
    print("final method:", " ".join(argv), flush=True)

    dev = P.get_device(a.cpu)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    X, Y = P.load_data(a, dev, rng)
    net = DeepFFNN(input_size=X.shape[1], num_features=a.width, num_outputs=10,
                   num_hidden_layers=a.hidden_layers).to(dev)
    learner = P.SparseLearner(net, a, dev, gen)
    if 0 not in learner.sparse_idx:
        sys.exit("the first layer is not sparse in this configuration")

    n = X.shape[0]
    steps = (n + a.batch - 1) // a.batch
    marks = {min(steps - 1, int(round(p * steps))): p for p in POINTS}
    rows, info_prev = [], None
    t0 = time.time()
    print(f"{'task':>4} {'chance':>7} | on_now at " + " ".join(f"{p:>5.0%}" for p in POINTS)
          + f" | on_prev at 0% | capture at 0% / 100% | acc", flush=True)
    for task in range(a.tasks):
        Xt, Yt = P.make_task(a, X, Y, rng, dev)
        info = informative(Xt)
        act = Xt.mean(0)
        chance = float(info.float().mean())
        rec = {"task": task, "chance": chance, "points": {}}
        order = torch.from_numpy(rng.permutation(n)).to(dev)
        correct = total = 0
        for i, s in enumerate(range(0, n, a.batch)):
            if i in marks:
                rec["points"][marks[i]] = wiring(learner.mask[0], info, info_prev, act)
            b = order[s:s + a.batch]
            loss, out = learner.learn(Xt[b], Yt[b])
            correct += int((out.argmax(1) == Yt[b]).sum())
            total += b.numel()
        rec["points"][1.0] = wiring(learner.mask[0], info, info_prev, act)
        rec["acc"] = correct / total
        rows.append(rec)
        P_ = rec["points"]
        print(f"{task:4d} {chance:7.3f} | " +
              " ".join(f"{P_[p][0]:5.3f}" for p in POINTS)
              + f" | {P_[0.0][1]:13.3f} | {P_[0.0][2]:6.2f} / {P_[1.0][2]:5.2f} | {rec['acc'] * 100:5.1f}%", flush=True)
        info_prev = info
    json.dump({"config": argv, "rows": [dict(r, points={str(k): v for k, v in r["points"].items()}) for r in rows],
               "minutes": (time.time() - t0) / 60}, open(d.out, "w"))

    # summary over tasks 1.. (task 0 has no previous task)
    later = rows[1:]
    if later:
        mean = lambda f: float(np.mean([f(r) for r in later]))
        print("\nSUMMARY (tasks 1 onward, means)")
        print(f"  chance (random wiring):                 {mean(lambda r: r['chance']):.3f}")
        for p in POINTS:
            print(f"  on_now at {p:>4.0%} of the task:            {mean(lambda r: r['points'][p][0]):.3f}"
                  f"   capture {mean(lambda r: r['points'][p][2]):.2f}")
        print(f"  on_prev at the start of each task:      {mean(lambda r: r['points'][0.0][1]):.3f}")
        start, end = mean(lambda r: r['points'][0.0][0]), mean(lambda r: r['points'][1.0][0])
        ch = mean(lambda r: r['chance'])
        print("\nREADING: " + (
            "SUPPORTS the hypothesis: the wiring starts each task near chance and is rebuilt within the task"
            if start < ch + 0.25 * (end - ch) and end > ch + 0.1 else
            "does NOT support the hypothesis: the wiring is not much better than chance even at the end of a task"
            if end <= ch + 0.1 else
            "does NOT support the hypothesis: the wiring stays on informative pixels across task boundaries"))
    print(f"\nsaved {d.out} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()

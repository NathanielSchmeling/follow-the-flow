"""
Trainability probe (probe_study.py): how well can a network still learn something new, at a given point of training?

At a checkpoint the whole learner (network, optimizer, masks, utilities, everything the method keeps) is copied, and the
COPY is trained on a probe task: random labels for a fixed set of images of the benchmark (for permuted MNIST, under a
fresh pixel permutation), for a few passes, with the method's own learning step (its rewiring, resets and regularizers
keep running). The probe score is the mean online accuracy over all passes (the area under the probe's learning
curve: it rewards learning fast and is at a ceiling only if a network is perfect from the first pass); the curve itself
(accuracy per pass) is kept too, and so is the probe's training loss per pass. The loss over the last pass is the metric
of Lyle et al. (2023), who measure plasticity as how well a copy of the network fits random targets after a fixed number
of steps; it is reported alongside ours. The copy is then discarded, and every random
number generator the main run uses (torch, CUDA, numpy and the learner's own) is restored, so the main run is unchanged.

Random labels cannot be helped by features learned for real classes, so the probe measures the ability to learn
itself, not transfer; and it is short enough that a fresh network stays well below 100%.
"""
import copy
import numpy as np
import torch

POINTS = [0.0, 0.1, 0.5, 1.0]        # fractions of training at which the probe runs (0 = before the first task)
IMAGES, PASSES = 500, 10


def _special(obj, seen=None, out=None):
    """objects deepcopy cannot copy, reachable from obj's attributes: torch.Generators, and tensors that still carry
    a computation graph (e.g. continual backprop keeps the last batch's features)"""
    seen = set() if seen is None else seen
    out = [] if out is None else out
    if id(obj) in seen:
        return out
    seen.add(id(obj))
    if isinstance(obj, torch.Generator):
        out.append(obj)
    elif isinstance(obj, torch.Tensor):
        if obj.grad_fn is not None:
            out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _special(v, seen, out)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            _special(v, seen, out)
    elif hasattr(obj, "__dict__"):
        for v in vars(obj).values():
            _special(v, seen, out)
    return out


def clone(learner):
    """an independent copy of the learner: generators get copies of their state, graph-carrying tensors are copied
    detached (they hold values of the previous step; the copy's own backward passes never reach them)"""
    memo = {}
    for o in _special(learner):
        if isinstance(o, torch.Generator):
            g2 = torch.Generator(device=o.device)
            g2.set_state(o.get_state())
            memo[id(o)] = g2
        else:
            memo[id(o)] = o.detach().clone()
    return copy.deepcopy(learner, memo)


def probe_task(X, seed, benchmark, dev):
    """the probe's images and random labels; independent of the main run's random streams"""
    r = np.random.default_rng(10_000 + seed)
    idx = torch.from_numpy(r.permutation(X.shape[0])[:min(IMAGES, X.shape[0])]).to(dev)
    Xp = X[idx]
    if benchmark == "pmnist":
        Xp = Xp[:, torch.from_numpy(r.permutation(X.shape[1])).to(dev)]
    Yp = torch.from_numpy(r.integers(0, 10, Xp.shape[0])).long().to(dev)
    order = [torch.from_numpy(r.permutation(Xp.shape[0])).to(dev) for _ in range(PASSES)]
    return Xp, Yp, order


def run_probe(learner, task, batch):
    Xp, Yp, order = task
    state = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             np.random.get_state())
    c = clone(learner)
    curve, losses = [], []
    for p in range(PASSES):
        correct = torch.zeros((), device=Xp.device)
        lsum, nb = 0.0, 0
        for s in range(0, Xp.shape[0], batch):
            b = order[p][s:s + batch]
            loss, out = c.learn(Xp[b], Yp[b])
            correct += (out.argmax(1) == Yp[b]).sum()
            lsum, nb = lsum + float(loss), nb + 1
        curve.append(float(correct) / Xp.shape[0])
        losses.append(lsum / nb)
    del c
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state_all(state[1])
    np.random.set_state(state[2])
    return float(np.mean(curve)), curve, losses


def checkpoints(tasks):
    """{task index after which to probe: fraction}; -1 = before the first task"""
    out = {}
    for p in POINTS:
        t = -1 if p == 0 else max(0, int(round(p * tasks)) - 1)
        out[t] = p
    return out

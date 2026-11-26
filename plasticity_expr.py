"""
Continual learning on Permuted MNIST: does a mycorrhizal sparse network stay able to learn?

Every task applies a new random pixel permutation to the same images. The network keeps
training from task to task; "loss of plasticity" means accuracy on each NEW task falls
over time. Metric: online accuracy (prediction on each batch before learning from it),
as in Dohare et al., Nature 2024.

Dense baselines use the original authors' code (lop/ package, unmodified):
  bp       plain backprop (SGD)
  l2       backprop + L2 weight decay
  snp      shrink-and-perturb (L2 + Gaussian noise)
  cbp      continual backprop (resets low-utility units)
  wreinit  REIMPLEMENTATION of selective weight reinitialization with gradient utility
           (resets weights with lowest running |w * grad|)

Sparse methods (same width, a fraction `density` of connections in the hidden layers):
  static       fixed random sparse mask
  set          dynamic sparse training: prune lowest |w|, regrow at random (fixed budget)
  grad-dst     same, prune lowest |w * grad|           (gradient / SNIP-style utility)
  flow-dst     same, prune lowest flow = mean|input| * |w| * mean|output grad|

Mycorrhizal learner (all switches on = full system):
  myco             flow score + fusion + self-regulated density
  myco-mag         ... magnitude score instead of flow           (leave out flow)
  myco-grad        ... gradient utility instead of flow          (leave out flow, SNIP-style)
  myco-nobranch    flow + fusion, but a fixed connection budget   (leave out self-regulation)
  flow-dst         flow, fixed budget, no fusion                  (= the full system minus fusion,
                                                                    because without fusion nothing
                                                                    limits growth below the cap)

Mycorrhizal growth, after the 2025 Nature study of fungal networks (Oyarte Galvez et al.):
  withering  every update the zeta fraction of mature connections with the lowest score die
             (idle hyphae are not maintained)
  branching  every update, alpha * (active connections) new random connections are proposed
             (alpha = 2 * zeta: the network explores more than it loses)
  fusion     a proposed connection i->j is annihilated if neuron j already receives input from
             a neuron k whose activity is strongly correlated with i's: it would duplicate an
             existing pathway. "Strongly" (theta) is set per layer at the first update so that
             half of the proposals fuse at the starting density. More inputs per neuron means
             more chances to fuse, so fusion rises with density, as in the fungus
             (annihilation rate proportional to tip density x hyphal density).
  self-regulated density: proposals that survive fusion are added; density is never allowed
             above the starting `density` (so it never uses more parameters than the
             fixed-budget methods), but it can settle lower if fusion rejects more.
  With a fixed budget (myco-nobranch), exactly as many connections are grown as died, chosen
  from non-redundant proposals first.

Benchmarks (--benchmark):
  pmnist   Permuted MNIST: new pixel permutation per task, one pass (input changes)
  rlmnist  Random-label MNIST: the same images get new random labels every task, several
           passes per task; measures whether the network can still memorize (trainability)
  rlcifar  Random-label CIFAR-10: as rlmnist, on CIFAR-10 images
  lpcifar  Label-permuted CIFAR-10: the 10 class labels are reshuffled every task, one pass
           (target changes on harder inputs). Needs data/cifar10.pt (prepare_cifar.py)
For several passes per task, the recorded accuracy is the online accuracy in the last pass.

Extra methods for the full study (study.py):
  l2init   dense, L2 toward the initial weights (Kumar et al. 2023, "regenerative regularization")
  sparse learners also take --sparse_perturb (Gaussian noise on active weights after each step,
  as in shrink-and-perturb) and --unit_reset_rate (continual-backprop-style resets of whole
  units with the lowest utility: new random incoming connections, zero outgoing weights)

Usage: python plasticity_expr.py --method myco --seed 0 [--tasks 400 ...]
Each run writes one JSON file (--out).
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lop.nets.deep_ffnn import DeepFFNN
from lop.algos.bp import Backprop
from lop.algos.cbp import ContinualBackprop
import newbase as NB
import probe as PR

DENSE = ["bp", "l2", "snp", "cbp", "wreinit", "l2init"] + NB.NEW     # NB.NEW: newbase.py (2026 remedies)
SPARSE = ["static", "set", "grad-dst", "flow-dst",
          "myco", "myco-mag", "myco-grad", "myco-nobranch",
          "myco-nb-mag", "myco-nb-grad"]
ABLATE = ["myco-nb-mag", "myco-nb-grad"]   # leave-one-out of the final design (followup_l2.py)

# method -> (score, growth mode, fusion)
SPARSE_CFG = {
    "static":        (None,   None,     False),
    "set":           ("mag",  "swap",   False),
    "grad-dst":      ("grad", "swap",   False),
    "flow-dst":      ("flow", "swap",   False),
    "myco":          ("flow", "branch", True),
    "myco-mag":      ("mag",  "branch", True),
    "myco-grad":     ("grad", "branch", True),
    "myco-nobranch": ("flow", "swap",   True),
    "myco-nb-mag":   ("mag",  "swap",   True),    # final design minus flow
    "myco-nb-grad":  ("grad", "swap",   True),
}


def get_device(cpu=False):
    if not cpu and torch.cuda.is_available():
        return torch.device("cuda")
    if not cpu and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ======================================================================================
# layer-wise density
# ======================================================================================
def layer_densities(shapes, density, allocation):
    """Density of each sparse layer. 'uniform': every layer at `density`. 'erk' (Erdos-Renyi-Kernel, Evci et al.
    2020; for fully connected layers the Erdos-Renyi rule of SET, Mocanu et al. 2018): density proportional to
    sum(shape) / prod(shape), scaled so the total number of connections equals the uniform budget; layers that
    would exceed 1 are capped at 1 and the rest rescaled."""
    if allocation == "uniform":
        return [density] * len(shapes)
    n = [math.prod(sh) for sh in shapes]
    score = [sum(sh) / math.prod(sh) for sh in shapes]
    budget, dense = density * sum(n), set()
    while True:
        rest = budget - sum(n[i] for i in dense)
        eps = rest / sum(score[i] * n[i] for i in range(len(n)) if i not in dense)
        d = [1.0 if i in dense else eps * score[i] for i in range(len(n))]
        over = [i for i in range(len(n)) if i not in dense and d[i] > 1.0]
        if not over:
            return d
        dense.update(over)


# ======================================================================================
# sparse learner
# ======================================================================================
class SparseLearner:
    def __init__(self, net, a, dev, gen):
        self.net, self.a, self.dev, self.g = net, a, dev, gen
        self.score_type, self.growth, self.fusion = SPARSE_CFG[a.method]
        self.opt = torch.optim.SGD(net.parameters(), lr=a.lr, weight_decay=a.sparse_l2)
        n_hidden = net.num_hidden_layers
        # weight matrices of the hidden layers are sparse; the 10-unit output layer stays dense
        self.lin = [net.layers[2 * i] for i in range(n_hidden + 1)]
        self.sparse_idx = list(range(n_hidden))
        self.mask, self.age, self.gsum, self.asum, self.dsum, self.buf = {}, {}, {}, {}, {}, {}
        dl = layer_densities([tuple(self.lin[l].weight.shape) for l in self.sparse_idx], a.density, a.allocation)
        if a.first_density > 0:                    # first-layer options (pmnist_screen.py): same total connections
            n = [self.lin[l].weight.numel() for l in self.sparse_idx]
            rest = sum(d * k for d, k in zip(dl, n)) - a.first_density * n[0]
            other = rest / sum(n[1:])
            if not 0 < other <= 1:
                sys.exit(f"--first_density {a.first_density} leaves density {other:.3f} for the other layers")
            dl = [a.first_density] + [other] * (len(n) - 1)
        self.dens = dict(zip(self.sparse_idx, dl))
        for l in self.sparse_idx:
            W = self.lin[l].weight
            m = torch.rand(W.shape, generator=self.g, device=dev) < self.dens[l]
            with torch.no_grad():
                W.mul_(m).div_(math.sqrt(self.dens[l]))   # keep signal variance at init
            self.mask[l] = m
            self.age[l] = torch.full(W.shape, 10 ** 9, device=dev)   # initial connections are mature
            self.reset_window(l)
        self.cap = {l: int(round(self.dens[l] * self.mask[l].numel())) for l in self.sparse_idx}
        # --exact_budget: every layer returns to exactly its initial connection count at each rewiring
        self.budget = {l: int(self.mask[l].sum()) for l in self.sparse_idx}
        # starting-weight range for new connections (--grow_init x the initial weight range)
        self.grow_bound = {l: a.grow_init * math.sqrt(2) * math.sqrt(3 / self.lin[l].in_features)
                           / math.sqrt(self.dens[l]) for l in self.sparse_idx}
        self.steps = 0
        self.log = {"pruned": 0, "grown": 0, "fused": 0, "proposed": 0, "units_reset": 0}
        self.theta = {}
        # continual-backprop-style unit resets (off unless --unit_reset_rate > 0)
        self.util = {l: torch.zeros(self.lin[l].out_features, device=dev) for l in self.sparse_idx}
        self.uage = {l: torch.zeros(self.lin[l].out_features, device=dev) for l in self.sparse_idx}
        self.reset_acc = {l: 0.0 for l in self.sparse_idx}
        self.init_bound = {l: math.sqrt(2) * math.sqrt(3 / self.lin[l].in_features) / math.sqrt(self.dens[l])
                           for l in self.sparse_idx}
        # swaps (swap_study.py): Smooth-Leaky activation and/or an effective-rank step (newbase.py)
        self.sleaky = a.swap_act == "sleaky"
        NB.install_for_diagnostics(net, a)
        self.er = NB.ERStep(a)

    def hidden(self, x, random):
        """post-activation hidden features and output with the current weights"""
        h, feats = x, []
        for l, fc in enumerate(self.lin):
            z = fc(h)
            if l == len(self.lin) - 1:
                return z, feats
            h = NB.act(z, self.a, random)
            feats.append(h)

    def reset_window(self, l):
        W = self.lin[l].weight
        self.gsum[l] = torch.zeros_like(W)
        self.asum[l] = torch.zeros(W.shape[1], device=self.dev)
        self.dsum[l] = torch.zeros(W.shape[0], device=self.dev)
        self.buf[l] = []
        self.nwin = 0

    # ---------------------------------------------------------------- one SGD step
    def learn(self, x, y):
        net = self.net
        if self.sleaky:                            # online prediction with the mean slope (as the sleaky baseline)
            with torch.no_grad():
                pred = self.hidden(x, False)[0]
        inputs, pre = [], []
        h = x
        for l, fc in enumerate(self.lin):
            inputs.append(h)
            z = fc(h)
            if l < len(self.lin) - 1:
                z.retain_grad()
                pre.append(z)
                h = NB.act(z, self.a, True)
            else:
                out = z
        loss = F.cross_entropy(out, y)
        self.opt.zero_grad()
        loss.backward()
        with torch.no_grad():
            for l in self.sparse_idx:
                W = self.lin[l].weight
                W.grad.mul_(self.mask[l])
                if self.score_type == "grad":
                    self.gsum[l] += (W * W.grad).abs()
                if self.score_type == "flow":
                    self.asum[l] += inputs[l].abs().mean(0)
                    self.dsum[l] += pre[l].grad.abs().mean(0)
                if self.fusion and len(self.buf[l]) * x.shape[0] < self.a.corr_samples:
                    self.buf[l].append(inputs[l].detach())
        self.opt.step()
        with torch.no_grad():
            for l in self.sparse_idx:
                W = self.lin[l].weight
                if self.a.sparse_perturb > 0:      # shrink-and-perturb noise, active weights only
                    W.add_(torch.randn(W.shape, generator=self.g, device=self.dev) * self.a.sparse_perturb)
                    self.lin[l].bias.add_(torch.randn(W.shape[0], generator=self.g, device=self.dev)
                                          * self.a.sparse_perturb)
                W.mul_(self.mask[l])
                self.age[l] += 1
            if self.a.sparse_perturb > 0:          # output layer is dense
                out_fc = self.lin[-1]
                out_fc.weight.add_(torch.randn(out_fc.weight.shape, generator=self.g, device=self.dev) * self.a.sparse_perturb)
                out_fc.bias.add_(torch.randn(out_fc.bias.shape, generator=self.g, device=self.dev) * self.a.sparse_perturb)
            if self.a.unit_reset_rate > 0:
                self.reset_units([NB.act(z, self.a, False) for z in pre])
        self.er.maybe_step(x, lambda X: self.hidden(X, False)[1], list(self.net.parameters()),
                           [(self.lin[l].weight, self.mask[l]) for l in self.sparse_idx])
        self.nwin += 1
        self.steps += 1
        if self.growth is not None and self.steps % self.a.update_every == 0:
            self.rewire()
        elif self.growth is None and self.a.exact_budget and self.steps % self.a.update_every == 0:
            self.enforce_budget()                  # fixed mask: undo the drift from unit resets at random
        return loss.detach(), (pred if self.sleaky else out.detach())

    @torch.no_grad()
    def enforce_budget(self):
        """fixed-mask networks with --exact_budget: withdraw an excess at random among mature connections, or regrow a
        deficit at random empty positions, so that each layer holds exactly its initial number of connections"""
        for l in self.sparse_idx:
            W, M, age = self.lin[l].weight, self.mask[l], self.age[l]
            flatM, flatW, flatA = M.view(-1), W.view(-1), age.view(-1)
            excess = int(flatM.sum()) - self.budget[l]
            if excess > 0:
                active = flatM.nonzero().squeeze(1)
                pool = active[flatA[active] >= self.a.maturity]
                if pool.numel() < excess:
                    pool = active
                kill = pool[torch.randperm(pool.numel(), generator=self.g, device=self.dev)[:excess]]
                flatM[kill] = False
                flatW[kill] = 0.0
            elif excess < 0:
                inactive = (~flatM).nonzero().squeeze(1)
                grow = inactive[torch.randperm(inactive.numel(), generator=self.g, device=self.dev)[:-excess]]
                flatM[grow] = True
                flatW[grow] = (torch.rand(grow.numel(), generator=self.g, device=self.dev) * 2 - 1) * self.grow_bound[l]
                flatA[grow] = 0

    # ---------------------------------------------------------------- unit resets
    @torch.no_grad()
    def reset_units(self, acts):
        """Continual backprop's idea on a sparse network: utility of hidden unit j =
        running mean of |activation_j| x sum of |outgoing weights|. Every step, a fraction
        unit_reset_rate of the units in each layer (accumulated) is replaced: the mature unit
        with the lowest utility gets new random incoming connections (same density) and its
        outgoing weights are set to zero, so the reset does not disturb the current output."""
        a = self.a
        for l in self.sparse_idx:
            nxt = self.lin[l + 1].weight
            u = acts[l].abs().mean(0) * nxt.abs().sum(0)
            self.util[l].mul_(a.decay).add_((1 - a.decay) * u)
            self.uage[l] += 1
            self.reset_acc[l] += a.unit_reset_rate * self.util[l].numel()
            n = int(self.reset_acc[l])
            if n == 0:
                continue
            self.reset_acc[l] -= n
            mature = (self.uage[l] >= 100).nonzero().squeeze(1)
            if mature.numel() == 0:
                continue
            js = mature[torch.topk(self.util[l][mature], min(n, mature.numel()), largest=False).indices]
            W, M = self.lin[l].weight, self.mask[l]
            for j in js.tolist():
                M[j] = torch.rand(W.shape[1], generator=self.g, device=self.dev) < self.dens[l]
                W[j] = (torch.rand(W.shape[1], generator=self.g, device=self.dev) * 2 - 1) * self.init_bound[l] * M[j]
                self.age[l][j] = a.maturity - (a.reset_protect if a.reset_protect > 0 else a.maturity)
                self.lin[l].bias[j] = 0.0
                nxt[:, j] = 0.0
                if (l + 1) in self.age:             # outgoing connections in a sparse layer: protect them
                    self.age[l + 1][:, j] = a.maturity - (a.reset_protect if a.reset_protect > 0 else a.maturity)
                self.util[l][j] = 0.0
                self.uage[l][j] = 0
            self.log["units_reset"] += js.numel()
            if a.exact_budget and a.trim_every_step:
                self.trim_to_budget(l)


    @torch.no_grad()
    def trim_to_budget(self, l):
        """--trim_every_step: right after unit resets, put layer l back to exactly its budget. An excess is withdrawn
        among mature connections -- by the method's own score from the steps gathered since the last rewiring (by |w|
        if none yet; at random for the fixed mask or --prune_random) -- and a deficit is regrown at random positions.
        A reset unit's new connections are immature, so they are never withdrawn here."""
        W, M, age = self.lin[l].weight, self.mask[l], self.age[l]
        fM, fW, fA = M.view(-1), W.view(-1), age.view(-1)
        excess = int(fM.sum()) - self.budget[l]
        if excess > 0:
            active = fM.nonzero().squeeze(1)
            pool = active[fA[active] >= self.a.maturity]
            if pool.numel() < excess:
                pool = active
            if self.growth is None or self.a.prune_random:
                kill = pool[torch.randperm(pool.numel(), generator=self.g, device=self.dev)[:excess]]
            else:
                s = (self.score(l) if self.nwin > 0 else W.abs()).reshape(-1)
                kill = pool[torch.topk(s[pool], excess, largest=False).indices]
            fM[kill] = False
            fW[kill] = 0.0
        elif excess < 0:
            inactive = (~fM).nonzero().squeeze(1)
            grow = inactive[torch.randperm(inactive.numel(), generator=self.g, device=self.dev)[:-excess]]
            fM[grow] = True
            fW[grow] = (torch.rand(grow.numel(), generator=self.g, device=self.dev) * 2 - 1) * self.grow_bound[l]
            fA[grow] = 0

    # ---------------------------------------------------------------- scores
    def score(self, l):
        W = self.lin[l].weight.abs()
        if self.a.prune_random:                             # control: withdraw mature connections at random
            return torch.rand(W.shape, generator=self.g, device=self.dev)
        if self.score_type == "mag":
            return W
        if self.score_type == "grad":
            return self.gsum[l] / max(self.nwin, 1)
        a = self.asum[l] / max(self.nwin, 1)
        d = self.dsum[l] / max(self.nwin, 1)
        if l == 0 and self.a.first_score == "noinput":      # first-layer option: flow without input activity
            return d[:, None] * W
        return d[:, None] * W * a[None, :]

    def correlation(self, l):
        X = torch.cat(self.buf[l], 0) if self.buf[l] else None
        if X is None or X.shape[0] < 8:
            return None
        X = X - X.mean(0, keepdim=True)
        sd = X.pow(2).mean(0).sqrt()
        X = X / (sd + 1e-8)
        C = (X.T @ X) / X.shape[0]
        C[sd < 1e-6, :] = 0
        C[:, sd < 1e-6] = 0
        C.fill_diagonal_(0)
        return C.abs()

    # ---------------------------------------------------------------- rewiring
    @torch.no_grad()
    def rewire(self):
        a = self.a
        for l in self.sparse_idx:
            W, M, age = self.lin[l].weight, self.mask[l], self.age[l]
            flatM, flatW, flatA = M.view(-1), W.view(-1), age.view(-1)
            s = self.score(l).view(-1)
            active = flatM.nonzero().squeeze(1)
            mature = active[flatA[active] >= a.maturity]
            n_active = active.numel()

            # ---- remove (wither): the zeta fraction of mature connections with the lowest score
            zeta = a.zeta_first if (l == 0 and a.zeta_first >= 0) else a.zeta    # first-layer option
            k = int(zeta * n_active)
            if a.exact_budget:                  # also withdraw what unit resets added since the last rewiring
                k += max(0, n_active - self.budget[l])
            k = min(k, mature.numel())
            kill = mature[torch.topk(s[mature], k, largest=False).indices] if k > 0 else mature[:0]
            flatM[kill] = False
            flatW[kill] = 0.0
            self.log["pruned"] += kill.numel()

            # ---- grow
            n_now = int(flatM.sum())
            if self.growth == "swap" and a.exact_budget:    # back to exactly the initial connection count
                n_want = self.budget[l] - n_now
                n_prop = n_want * (3 if self.fusion else 1)
            elif self.growth == "swap":         # fixed budget: replace exactly what died
                n_want = kill.numel()
                n_prop = n_want * (3 if self.fusion else 1)
            else:                               # branching: explore alpha * active, capped
                n_want = self.cap[l] - n_now
                n_prop = int(round(a.alpha * n_active))
            if n_want > 0 and n_prop > 0:
                inactive = (~flatM).nonzero().squeeze(1)
                n_prop = min(n_prop, inactive.numel())
                prop = inactive[torch.randperm(inactive.numel(), generator=self.g, device=self.dev)[:n_prop]]
                self.log["proposed"] += prop.numel()
                C = self.correlation(l) if self.fusion else None
                if C is not None and prop.numel() > 0:
                    j = prop // W.shape[1]
                    i = prop % W.shape[1]
                    mc = torch.empty(prop.numel(), device=self.dev)
                    for c in range(0, prop.numel(), 2048):      # chunk to bound memory
                        sl = slice(c, c + 2048)
                        mc[sl] = (M[j[sl]].float() * C[i[sl]]).amax(1)
                    if l not in self.theta:                     # calibrate once per layer
                        self.theta[l] = float(torch.quantile(mc, a.fuse_quantile))
                    red = mc > self.theta[l]
                    self.log["fused"] += int(red.sum())
                    if self.growth == "swap":                   # non-redundant first, budget stays fixed
                        prop = torch.cat([prop[~red], prop[red]])
                    else:
                        prop = prop[~red]
                grow = prop[:n_want]
                flatM[grow] = True
                if a.grow_init > 0:     # random start, same distribution as the initial weights
                    b = self.grow_bound[l]
                    flatW[grow] = (torch.rand(grow.numel(), generator=self.g, device=self.dev) * 2 - 1) * b
                else:                   # standard convention (SET/RigL): new connections start at zero
                    flatW[grow] = 0.0
                flatA[grow] = 0
                self.log["grown"] += grow.numel()
            self.reset_window(l)

    def density(self):
        return {l: float(self.mask[l].float().mean()) for l in self.sparse_idx}


# ======================================================================================
# dense reimplementation: selective weight reinitialization with gradient utility
# ======================================================================================
class WeightReinit:
    def __init__(self, net, a, dev, gen):
        self.net, self.a, self.dev, self.g = net, a, dev, gen
        self.opt = torch.optim.SGD(net.parameters(), lr=a.lr)
        self.lin = [net.layers[2 * i] for i in range(net.num_hidden_layers + 1)]
        self.util = [torch.zeros_like(fc.weight) for fc in self.lin]
        self.age = [torch.full(fc.weight.shape, 10 ** 9, device=dev) for fc in self.lin]
        self.bound = [math.sqrt(2) * math.sqrt(3 / fc.in_features) for fc in self.lin]
        self.steps = 0

    def learn(self, x, y):
        out, _ = self.net.predict(x)
        loss = F.cross_entropy(out, y)
        self.opt.zero_grad()
        loss.backward()
        with torch.no_grad():
            for u, fc in zip(self.util, self.lin):
                u.mul_(self.a.decay).add_((1 - self.a.decay) * (fc.weight * fc.weight.grad).abs())
        self.opt.step()
        self.steps += 1
        with torch.no_grad():
            for ag in self.age:
                ag += 1
            if self.steps % self.a.update_every == 0:
                for l in range(len(self.lin) - 1):      # hidden layers, as with the sparse methods
                    W, u, ag = self.lin[l].weight.view(-1), self.util[l].view(-1), self.age[l].view(-1)
                    mature = (ag >= self.a.maturity).nonzero().squeeze(1)
                    k = int(self.a.reinit_frac * W.numel())
                    if k == 0 or mature.numel() == 0:
                        continue
                    idx = mature[torch.topk(u[mature], min(k, mature.numel()), largest=False).indices]
                    W[idx] = (torch.rand(idx.numel(), generator=self.g, device=self.dev) * 2 - 1) * self.bound[l]
                    u[idx] = 0
                    ag[idx] = 0
        return loss.detach(), out.detach()


# ======================================================================================
# dense: L2 toward the initial weights (regenerative regularization, Kumar et al. 2023)
# ======================================================================================
class L2Init:
    def __init__(self, net, a, dev, gen):
        self.net, self.a = net, a
        self.opt = torch.optim.SGD(net.parameters(), lr=a.lr)
        self.init = [p.detach().clone() for p in net.parameters()]

    def learn(self, x, y):
        out, _ = self.net.predict(x)
        loss = F.cross_entropy(out, y)
        self.opt.zero_grad()
        loss.backward()
        with torch.no_grad():
            for p, p0 in zip(self.net.parameters(), self.init):
                p.grad.add_(p - p0, alpha=self.a.l2init)
        self.opt.step()
        return loss.detach(), out.detach()


# ======================================================================================
# benchmarks
# ======================================================================================
def load_data(a, dev, rng):
    if a.benchmark in ("pmnist", "rlmnist"):
        d = torch.load(os.path.join(a.data_dir, "mnist.pt"))
        idx = rng.permutation(d["x"].shape[0])[: a.images_per_task]
        X = (d["x"][idx].float() / 255.0).to(dev)
    else:
        p = os.path.join(a.data_dir, "cifar10.pt")
        if not os.path.exists(p):
            sys.exit(f"{p} not found: run python prepare_cifar.py first")
        d = torch.load(p)
        idx = rng.permutation(d["x"].shape[0])[: a.images_per_task]
        X = d["x"][idx].float() / 255.0
        X = ((X - X.mean(0)) / X.std()).to(dev)
    return X, d["y"][idx].long().to(dev)


def make_task(a, X, Y, rng, dev):
    """Inputs and targets for the next task."""
    if a.benchmark == "pmnist":
        perm = torch.from_numpy(rng.permutation(X.shape[1])).to(dev)
        return X[:, perm], Y
    if a.benchmark in ("rlmnist", "rlcifar"):
        return X, torch.from_numpy(rng.integers(0, 10, X.shape[0])).long().to(dev)
    lp = torch.from_numpy(rng.permutation(10)).long().to(dev)      # lpcifar
    return X, lp[Y]


# ======================================================================================
# experiment
# ======================================================================================
def run(a):
    dev = get_device(a.cpu)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    X, Y = load_data(a, dev, rng)

    net = DeepFFNN(input_size=X.shape[1], num_features=a.width, num_outputs=10,
                   num_hidden_layers=a.hidden_layers).to(dev)
    if a.method in ("bp", "l2", "snp"):
        learner = Backprop(net=net, step_size=a.lr, opt="sgd", loss="nll",
                           weight_decay=a.l2 if a.method in ("l2", "snp") else 0.0,
                           to_perturb=a.method == "snp", perturb_scale=a.perturb, device=dev)
    elif a.method == "cbp":
        learner = ContinualBackprop(net=net, step_size=a.lr, opt="sgd", loss="nll",
                                    replacement_rate=a.replacement_rate, maturity_threshold=100,
                                    decay_rate=0.99, util_type="adaptable_contribution",
                                    accumulate=True, device=dev)
    elif a.method == "wreinit":
        learner = WeightReinit(net, a, dev, gen)
    elif a.method == "l2init":
        learner = L2Init(net, a, dev, gen)
    elif a.method in NB.NEW:
        learner = NB.make(a.method, net, a, dev, gen)
    else:
        learner = SparseLearner(net, a, dev, gen)

    acc_per_task, dens_per_task, dead_per_task = [], [], []
    t0 = time.time()
    n = X.shape[0]
    probes = {}
    if a.probe:                                    # trainability probe on copies (probe.py); main run unchanged
        cps, ptask = PR.checkpoints(a.tasks), PR.probe_task(X, a.seed, a.benchmark, dev)
        if -1 in cps:
            probes[cps[-1]] = PR.run_probe(learner, ptask, a.batch)
    for task in range(a.tasks):
        Xt, Yt = make_task(a, X, Y, rng, dev)
        for ep in range(a.epochs_per_task):
            order = torch.from_numpy(rng.permutation(n)).to(dev)
            correct = total = 0           # online accuracy; only the last pass is kept
            for s in range(0, n, a.batch):
                b = order[s:s + a.batch]
                loss, out = learner.learn(Xt[b], Yt[b])
                correct += int((out.argmax(1) == Yt[b]).sum())
                total += b.numel()
        acc_per_task.append(correct / total)
        if a.probe and task in cps:
            probes[cps[task]] = PR.run_probe(learner, ptask, a.batch)
        # dead units: hidden units that never activate on 1000 images of this task
        with torch.no_grad():
            _, feats = net.predict(Xt[:1000])
            dead_per_task.append([float((f.sum(0) == 0).float().mean()) for f in feats])
        if isinstance(learner, SparseLearner):
            dens_per_task.append(list(learner.density().values()))
        if a.verbose and (task % max(1, a.tasks // 20) == 0 or task == a.tasks - 1):
            msg = f"task {task:4d}  acc {acc_per_task[-1]*100:5.1f}%  dead {np.mean(dead_per_task[-1])*100:4.1f}%"
            if dens_per_task:
                msg += f"  density {np.mean(dens_per_task[-1]):.4f}"
            print(msg + f"  ({(time.time()-t0)/60:.1f} min)", flush=True)

    res = dict(method=a.method, seed=a.seed, tasks=a.tasks, width=a.width,
               benchmark=a.benchmark, epochs_per_task=a.epochs_per_task, l2init=a.l2init,
               hidden_layers=a.hidden_layers, density=a.density if a.method in SPARSE else 1.0, allocation=a.allocation,
               lr=a.lr, batch=a.batch, images_per_task=a.images_per_task,
               acc=acc_per_task, dead=dead_per_task, dens=dens_per_task,
               minutes=(time.time() - t0) / 60, device=str(dev))
    if a.probe:
        res["probe"] = {f"{k:g}": v[0] for k, v in probes.items()}
        res["probe_curve"] = {f"{k:g}": v[1] for k, v in probes.items()}
        res["probe_loss"] = {f"{k:g}": v[2] for k, v in probes.items()}
    if a.method in NB.NEW:
        res.update(NB.settings(a), l2=a.l2)
        if hasattr(learner, "er_log"):
            res["erank_log"] = learner.er_log
    if isinstance(learner, SparseLearner):
        res["rewire_log"] = learner.log
        if a.swap_act != "relu" or a.swap_er > 0:
            res.update(NB.settings(a))
    if a.method in SPARSE:
        res.update(zeta_first=a.zeta_first, first_score=a.first_score, first_density=a.first_density,
                   prune_random=a.prune_random, exact_budget=a.exact_budget, trim_every_step=a.trim_every_step,
                   live={str(l): int(learner.mask[l].sum()) for l in learner.sparse_idx},
                   budget={str(l): learner.budget[l] for l in learner.sparse_idx})
        res.update(update_every=a.update_every, zeta=a.zeta, alpha=a.alpha, grow_init=a.grow_init,
                   sparse_l2=a.sparse_l2, sparse_perturb=a.sparse_perturb, unit_reset_rate=a.unit_reset_rate,
                   reset_protect=a.reset_protect,
                   fuse_quantile=a.fuse_quantile, maturity=a.maturity)
        if isinstance(learner, SparseLearner):
            res["theta"] = {str(k): v for k, v in learner.theta.items()}
    return res


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=DENSE + SPARSE)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--benchmark", choices=["pmnist", "rlmnist", "rlcifar", "lpcifar"], default="pmnist")
    p.add_argument("--epochs_per_task", type=int, default=1)
    p.add_argument("--tasks", type=int, default=400)
    p.add_argument("--images_per_task", type=int, default=10000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--hidden_layers", type=int, default=3)
    p.add_argument("--lr", type=float, default=0.1)
    # dense baselines
    p.add_argument("--l2", type=float, default=1e-4)
    p.add_argument("--perturb", type=float, default=1e-5)
    p.add_argument("--replacement_rate", type=float, default=1e-4 * 16,
                   help="CBP units replaced per step (paper's 1e-4 per example x batch 16)")
    p.add_argument("--reinit_frac", type=float, default=0.001)
    p.add_argument("--decay", type=float, default=0.99)
    p.add_argument("--l2init", type=float, default=1e-3, help="l2init: strength of the pull toward initial weights")
    NB.add_args(p)
    p.add_argument("--probe", action="store_true", help="trainability probe on copies (probe.py)")
    # sparse / mycorrhizal
    p.add_argument("--density", type=float, default=0.1)
    p.add_argument("--allocation", choices=["uniform", "erk"], default="uniform",
                   help="layer-wise density: uniform, or Erdos-Renyi(-Kernel) at the same total budget")
    p.add_argument("--update_every", type=int, default=100)
    p.add_argument("--maturity", type=int, default=200, help="steps before a new connection can be removed")
    p.add_argument("--grow_init", type=float, default=0.0,
                   help="new connections start with random weights at this multiple of the initial weight range "
                        "(0 = start at zero, the standard SET/RigL convention)")
    p.add_argument("--sparse_l2", type=float, default=0.0,
                   help="L2 weight decay for the sparse methods (0 = none, as in all earlier runs)")
    p.add_argument("--sparse_perturb", type=float, default=0.0, help="sparse: noise std added after each step")
    p.add_argument("--unit_reset_rate", type=float, default=0.0, help="sparse: fraction of units reset per step")
    p.add_argument("--trim_every_step", action="store_true",
                   help="with --exact_budget: restore each layer's budget right after every unit reset, not only at the "
                        "next rewiring")
    p.add_argument("--exact_budget", action="store_true",
                   help="sparse: at every rewiring (fixed mask: every --update_every steps) each layer returns to exactly "
                        "its initial connection count; without it, unit resets let the count drift")
    p.add_argument("--prune_random", action="store_true",
                   help="sparse control (review_study.py): withdraw mature connections at random instead of by score")
    p.add_argument("--reset_protect", type=int, default=0,
                   help="unit resets: steps a reset unit's connections are protected from withdrawal (0 = --maturity)")
    p.add_argument("--zeta", type=float, default=0.05, help="fixed-budget: fraction replaced per update")
    p.add_argument("--zeta_first", type=float, default=-1.0, help="turnover of the first layer (-1: same as --zeta)")
    p.add_argument("--first_score", choices=["flow", "noinput"], default="flow",
                   help="first layer's score: flow, or flow without the input-activity term")
    p.add_argument("--first_density", type=float, default=-1.0,
                   help="density of the first layer; the other sparse layers share the rest of the same budget")
    p.add_argument("--alpha", type=float, default=0.1, help="branching: proposals per update / active")
    p.add_argument("--fuse_quantile", type=float, default=0.5,
                   help="fusion threshold per layer = this quantile of proposals' max correlation at the first update")
    p.add_argument("--corr_samples", type=int, default=512)
    # io
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out", default="result.json", help="JSON file for this run")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse()
    r = run(a)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:          # write then rename, so a crash never leaves half a file
        json.dump(r, f)
    os.replace(tmp, a.out)
    last = np.mean(r["acc"][-max(1, a.tasks // 10):]) * 100
    print(json.dumps({k: r[k] for k in ("method", "seed", "minutes")} | {"last10pct_acc": round(last, 2)}))

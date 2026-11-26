"""
Does flow rewiring keep a CONVOLUTIONAL network able to learn? The same continual-learning test as
plasticity_expr.py, with the convolutional network of Dohare et al. (Nature 2024) in place of the MLP.

Network (lop/nets/conv_net.py, the authors' architecture, channel counts scaled by --width_mult):
  conv 5x5 (32) - pool - conv 3x3 (64) - pool - conv 3x3 (128) - pool - fc 128 - fc 128 - fc 10
  He (Kaiming) uniform initialization, biases zero: range sqrt(6/fan_in) for hidden layers, sqrt(3/fan_in)
  for the output layer (the ranges continual backprop uses for its resets of linear units). The authors'
  network uses PyTorch's default range (sqrt(1/fan_in)), under which this small network barely trained in
  our checks; --init default restores it.

Sparse networks (full channel counts, a fraction --density of the connections in conv2, conv3, fc1, fc2):
  conv1 (2.4k weights) and the output layer stay dense, the usual convention for sparse CNNs (RigL).
  Initial weights of sparse layers are scaled by 1/sqrt(density), as in the MLP study.
Size-matched dense networks: all channel counts scaled by --width_mult (cnn_study.py computes the
multiplier that matches the sparse network's weight count).

Flow score for a convolution: the MLP's mean|input| x |w| x mean|output gradient|, with the input and
output averages taken per channel (over the batch and all positions):
  flow[o, i, kh, kw] = mean|d out-channel o| x |w[o, i, kh, kw]| x mean|in-channel i|
(the kernel position is ignored in the activity terms).

Methods (--method):
  dense   bp, l2, snp (shrink & perturb), cbp (continual backprop, the authors' ConvCBP), l2init
  sparse  static (fixed mask), set (magnitude), grad-dst (|w*g|), flow-dst (flow)
          new connections start at --grow_init x the initial weight range (0 = zero, the SET convention)

Benchmarks (--benchmark): lpcifar (label-shuffled CIFAR-10, one pass per task) and rlcifar
(random-label CIFAR-10, memorize 500 images, several passes). Same data handling as plasticity_expr.py.

  python cnn_expr.py --method flow-dst --benchmark lpcifar --seed 0 --grow_init 0.25 --sparse_l2 3e-4 --verbose
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lop.algos.bp import Backprop
from lop.algos.convCBP import ConvCBP
from lop.algos.convGnT import ConvGnT
from torch.nn import Conv2d, Linear
from plasticity_expr import L2Init, get_device, layer_densities
import newbase as NB
import probe as PR

DENSE = ["bp", "l2", "snp", "cbp", "l2init"] + NB.NEW      # NB.NEW: newbase.py (2026 remedies)
SPARSE = {"static": None, "set": "mag", "grad-dst": "grad", "flow-dst": "flow"}


# ======================================================================================
# network: the authors' ConvNet with scalable channel counts
# ======================================================================================
def channels(mult):
    return [max(1, round(c * mult)) for c in (32, 64, 128, 128)]


class ConvNetW(nn.Module):
    """lop.nets.conv_net.ConvNet (same layers, same predict) with channels scaled by mult."""
    def __init__(self, mult=1.0, num_classes=10, init="kaiming", fc_width=None):
        super().__init__()
        c1, c2, c3, f = channels(mult)
        f = fc_width or f
        self.conv1, self.conv2, self.conv3 = nn.Conv2d(3, c1, 5), nn.Conv2d(c1, c2, 3), nn.Conv2d(c2, c3, 3)
        self.last_filter_output = 2 * 2
        self.num_conv_outputs = c3 * self.last_filter_output
        self.fc1, self.fc2, self.fc3 = nn.Linear(self.num_conv_outputs, f), nn.Linear(f, f), nn.Linear(f, num_classes)
        self.pool = nn.MaxPool2d(2, 2)
        self.layers = nn.ModuleList([self.conv1, nn.ReLU(), self.conv2, nn.ReLU(), self.conv3, nn.ReLU(),
                                     self.fc1, nn.ReLU(), self.fc2, nn.ReLU(), self.fc3])
        self.act_type = "relu"
        self.weight_layers = [self.conv1, self.conv2, self.conv3, self.fc1, self.fc2, self.fc3]
        if init == "kaiming":
            for m in self.weight_layers:
                nn.init.uniform_(m.weight, -init_bound(m, init), init_bound(m, init))
                nn.init.zeros_(m.bias)

    def predict(self, x):
        x1 = self.pool(self.layers[1](self.layers[0](x)))
        x2 = self.pool(self.layers[3](self.layers[2](x1)))
        x3 = self.pool(self.layers[5](self.layers[4](x2)))
        x3 = x3.view(-1, self.num_conv_outputs)
        x4 = self.layers[7](self.layers[6](x3))
        x5 = self.layers[9](self.layers[8](x4))
        return self.layers[10](x5), [x1, x2, x3, x4, x5]


def init_bound(m, init):
    fan_in = m.weight[0].numel()
    if init == "default":
        return 1.0 / math.sqrt(fan_in)
    gain = 1.0 if (isinstance(m, nn.Linear) and m.out_features == 10) else math.sqrt(2)
    return gain * math.sqrt(3.0 / fan_in)


SPARSE_LAYERS = [1, 2, 3, 4]          # conv2, conv3, fc1, fc2 (indices into weight_layers)


def n_weights(mult, density):
    """Weights and biases; density applies to conv2, conv3, fc1, fc2 only."""
    net = ConvNetW(mult)
    total = 0
    for i, m in enumerate(net.weight_layers):
        w = m.weight.numel()
        total += (density * w if i in SPARSE_LAYERS else w) + m.bias.numel()
    return total


def count_weights(mult, density, sparse_layers=SPARSE_LAYERS, fc_width=None):
    """Expected weights and biases of a network whose `sparse_layers` keep a fraction `density` (kernel-level
    sparsity has the same expected count: pairs x kernel size x density)."""
    net = ConvNetW(mult, fc_width=fc_width)
    return sum((density * m.weight.numel() if i in sparse_layers else m.weight.numel()) + m.bias.numel()
               for i, m in enumerate(net.weight_layers))


def density_for_budget(budget, mult, sparse_layers=SPARSE_LAYERS, fc_width=None):
    """The density at which a network with channels x mult has `budget` weights (count is linear in density)."""
    c0 = count_weights(mult, 0.0, sparse_layers, fc_width)
    c1 = count_weights(mult, 1.0, sparse_layers, fc_width)
    return (budget - c0) / (c1 - c0)


def matched_mult(density):
    target = n_weights(1.0, density)
    return min((m / 1000 for m in range(50, 1001)), key=lambda m: abs(n_weights(m, 1.0) - target))


# ======================================================================================
# continual backprop: the authors' ConvGnT, with device handling fixed so it runs on a GPU
# (their file creates some tensors on the CPU); the algorithm is unchanged.
# ======================================================================================
class DeviceConvGnT(ConvGnT):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        d = self.device
        for name in ("util", "bias_corrected_util", "ages", "mean_feature_act", "mean_abs_feature_act"):
            setattr(self, name, [t.to(d) for t in getattr(self, name)])

    def test_features(self, features):
        L = self.num_hidden_layers
        ins = [torch.empty(0, dtype=torch.long, device=self.device) for _ in range(L)]
        outs = [torch.empty(0, dtype=torch.long, device=self.device) for _ in range(L)]
        num = [0] * L
        if self.replacement_rate == 0:
            return ins, outs, num
        for i in range(L):
            self.ages[i] += 1
            self.update_utility(layer_idx=i, features=features[i])
            eligible = torch.where(self.ages[i] > self.maturity_threshold)[0]
            if eligible.shape[0] == 0:
                continue
            self.accumulated_num_features_to_replace[i] += self.num_new_features_to_replace[i]
            n = int(self.accumulated_num_features_to_replace[i])
            self.accumulated_num_features_to_replace[i] -= n
            if n == 0:
                continue
            new = eligible[torch.topk(-self.bias_corrected_util[i][eligible], n)[1]]
            self.util[i][new] = 0
            self.mean_feature_act[i][new] = 0.
            self.mean_abs_feature_act[i][new] = 0.
            num[i], ins[i], outs[i] = n, new, new
            if isinstance(self.net[i * 2], Conv2d) and isinstance(self.net[i * 2 + 2], Linear):
                k = self.num_last_filter_outputs
                outs[i] = (new * k).repeat_interleave(k) + torch.arange(k, device=self.device).repeat(new.size(0))
        return ins, outs, num

    def gen_new_features(self, ins, outs, num):
        with torch.no_grad():
            for i in range(self.num_hidden_layers):
                if num[i] == 0:
                    continue
                cur, nxt = self.net[i * 2], self.net[i * 2 + 2]
                shape = [num[i]] + list(cur.weight.shape[1:])
                cur.weight.data[ins[i]] = torch.empty(shape, device=self.device).uniform_(-self.bounds[i], self.bounds[i])
                cur.bias.data[ins[i]] = 0.0
                nxt.weight.data[:, outs[i]] = 0
                self.ages[i][ins[i]] = 0


# ======================================================================================
# sparse learner (conv + fc)
# ======================================================================================
class SparseConvLearner:
    def __init__(self, net, a, dev, gen):
        self.net, self.a, self.dev, self.g = net, a, dev, gen
        self.score_type = SPARSE[a.method]
        self.opt = torch.optim.SGD(net.parameters(), lr=a.lr, weight_decay=a.sparse_l2)
        self.W = net.weight_layers
        self.mask, self.age, self.gsum, self.asum, self.dsum = {}, {}, {}, {}, {}
        self.bound = {}
        # hybrid: dense convolutions (maintained by unit resets), sparse rewired fully connected layers
        self.sl = [3, 4] if a.hybrid else list(SPARSE_LAYERS)
        # kernel granularity: in convolutional layers one connection = one (input channel -> output channel) kernel
        self.kern = {l for l in self.sl if a.granularity == "kernel" and self.W[l].weight.dim() == 4}
        self.pm = {}                                         # pair masks [out, in] of kernel-level layers
        self.dens = dict(zip(self.sl, layer_densities([tuple(self.W[l].weight.shape) for l in self.sl],
                                                      a.density, a.allocation)))
        for l in self.sl:
            W = self.W[l].weight
            if l in self.kern:
                self.pm[l] = self.random_rows(W.shape[0], W.shape[1], self.dens[l])
                self.kcap = getattr(self, "kcap", {})
                self.kcap[l] = int(self.pm[l].sum())         # fixed number of kernels in this layer
                m = self.pm[l][:, :, None, None].expand(W.shape).contiguous()
                self.age[l] = torch.full(W.shape[:2], 10 ** 9, device=dev)
            else:
                m = torch.rand(W.shape, generator=self.g, device=dev) < self.dens[l]
                self.age[l] = torch.full(W.shape, 10 ** 9, device=dev)
            with torch.no_grad():
                W.mul_(m).div_(math.sqrt(self.dens[l]))
            self.mask[l] = m
            self.bound[l] = init_bound(self.W[l], a.init) / math.sqrt(self.dens[l])   # initial weight range
        # --exact_budget: every layer returns to exactly its initial connection count at each rewiring
        self.budget = {l: int(self.mask[l].sum()) for l in self.sl}
        self.reset_window()
        self.steps = 0
        self.log = {"pruned": 0, "grown": 0, "units_reset": 0,
                    # diagnostics for the reset/rewiring interaction (reset_study.py)
                    "withdrawn_from_reset": 0, "orphan_checked": 0, "orphaned": 0}
        self.protect = a.reset_protect if a.reset_protect > 0 else a.maturity
        self.reset_at = {l: torch.full((self.W[l].weight.shape[0],), -1e9, device=dev) for l in range(5)}
        # continual-backprop-style unit resets (off unless --unit_reset_rate > 0), all 5 hidden layers
        self.util = {l: torch.zeros(self.W[l].weight.shape[0], device=dev) for l in range(5)}
        self.uage = {l: torch.zeros(self.W[l].weight.shape[0], device=dev) for l in range(5)}
        self.reset_acc = {l: 0.0 for l in range(5)}
        self.ibound = {l: init_bound(self.W[l], a.init) / (math.sqrt(self.dens[l]) if l in self.sl else 1.0)
                       for l in range(5)}
        # swaps (swap_study.py): Smooth-Leaky activation and/or an effective-rank step (newbase.py)
        self.sleaky, self.rand = a.swap_act == "sleaky", True
        NB.install_for_diagnostics(net, a)
        self.er = NB.ERStep(a)

    def random_rows(self, n_out, n_in, d):
        """Random [n_out, n_in] pair mask at density d, every output unit keeping at least one input."""
        pm = torch.rand(n_out, n_in, generator=self.g, device=self.dev) < d
        empty = (~pm.any(1)).nonzero().squeeze(1)
        if empty.numel():
            pm[empty, torch.randint(0, n_in, (empty.numel(),), generator=self.g, device=self.dev)] = True
        return pm

    def reset_window(self):
        for l in self.sl:
            W = self.W[l].weight
            self.gsum[l] = torch.zeros_like(W)
            self.asum[l] = torch.zeros(W.shape[1], device=self.dev)
            self.dsum[l] = torch.zeros(W.shape[0], device=self.dev)
        self.nwin = 0

    def forward(self, x):
        """ConvNetW.predict, also keeping each layer's input and pre-activation (for the flow score)."""
        net, inputs, pre = self.net, [], []
        h = x
        for l, m in enumerate(self.W):
            inputs.append(h)
            z = m(h)
            if l == 5:
                return z, inputs, pre
            if self.score_type == "flow" and z.requires_grad:
                z.retain_grad()
            pre.append(z)
            h = NB.act(z, self.a, self.rand)
            if l < 3:
                h = net.pool(h)
            if l == 2:
                h = h.view(-1, net.num_conv_outputs)

    def learn(self, x, y):
        if self.sleaky:                            # online prediction with the mean slope (as the sleaky baseline)
            self.rand = False
            with torch.no_grad():
                pred = self.forward(x)[0]
            self.rand = True
        out, inputs, pre = self.forward(x)
        loss = F.cross_entropy(out, y)
        self.opt.zero_grad()
        loss.backward()
        with torch.no_grad():
            for l in self.sl:
                W = self.W[l].weight
                W.grad.mul_(self.mask[l])
                if self.score_type == "grad":
                    self.gsum[l] += (W * W.grad).abs()
                elif self.score_type == "flow":
                    dims = (0, 2, 3) if inputs[l].dim() == 4 else (0,)
                    self.asum[l] += inputs[l].abs().mean(dims)
                    dd = (0, 2, 3) if pre[l].dim() == 4 else (0,)
                    self.dsum[l] += pre[l].grad.abs().mean(dd)
        self.opt.step()
        with torch.no_grad():
            for l in self.sl:
                self.W[l].weight.mul_(self.mask[l])
                self.age[l] += 1
            if self.a.unit_reset_rate > 0:
                self.reset_units(pre)
        if self.a.swap_er > 0:
            def fc_features(X):
                self.rand = False
                _, _, p = self.forward(X)
                self.rand = True
                return [NB.act(p[3], self.a, False), NB.act(p[4], self.a, False)]
            self.er.maybe_step(x, fc_features, list(self.net.parameters()),
                               [(self.W[l].weight, self.mask[l]) for l in self.sl])
        self.nwin += 1
        self.steps += 1
        if self.score_type is not None and self.steps % self.a.update_every == 0:
            self.rewire()
        elif self.score_type is None and self.a.exact_budget and self.steps % self.a.update_every == 0:
            self.enforce_budget()                  # fixed mask: undo the drift from unit resets at random
        return loss.detach(), (pred if self.sleaky else out.detach())

    @torch.no_grad()
    def enforce_budget(self):
        """fixed-mask networks with --exact_budget: withdraw an excess at random among mature connections, or regrow a
        deficit at random empty positions, so that each layer holds exactly its initial number of connections"""
        for l in self.sl:
            if l in self.kern:
                continue
            W, M, age = self.W[l].weight, self.mask[l], self.age[l]
            fM, fW, fA = M.view(-1), W.view(-1), age.view(-1)
            excess = int(fM.sum()) - self.budget[l]
            if excess > 0:
                active = fM.nonzero().squeeze(1)
                pool = active[fA[active] >= self.a.maturity]
                if pool.numel() < excess:
                    pool = active
                kill = pool[torch.randperm(pool.numel(), generator=self.g, device=self.dev)[:excess]]
                fM[kill] = False
                fW[kill] = 0.0
            elif excess < 0:
                inactive = (~fM).nonzero().squeeze(1)
                grow = inactive[torch.randperm(inactive.numel(), generator=self.g, device=self.dev)[:-excess]]
                fM[grow] = True
                fW[grow] = (torch.rand(grow.numel(), generator=self.g, device=self.dev) * 2 - 1) * self.bound[l] * self.a.grow_init
                fA[grow] = 0

    @torch.no_grad()
    def reset_units(self, pre):
        """Continual backprop's unit replacement on the sparse network (as SparseLearner.reset_units in
        plasticity_expr.py). Utility of unit (channel) j = running mean of |activation_j| x sum of |outgoing
        weights|; every step a fraction unit_reset_rate of each layer's units (accumulated) is replaced: the mature
        unit (>= 100 steps) with the lowest utility gets new random incoming connections (same density in sparse
        layers) and zero outgoing weights, so the reset does not disturb the current output. Its new and outgoing
        connections are protected from pruning for --maturity steps."""
        a, k = self.a, self.net.last_filter_output
        for l in range(5):
            act = NB.act(pre[l], a, False).detach()
            am = act.abs().mean((0, 2, 3)) if act.dim() == 4 else act.abs().mean(0)
            nxt = self.W[l + 1].weight
            if nxt.dim() == 4:
                om = nxt.abs().sum((0, 2, 3))
            elif l == 2:                                   # conv3 -> fc1: k inputs per channel
                om = nxt.abs().view(nxt.shape[0], -1, k).sum((0, 2))
            else:
                om = nxt.abs().sum(0)
            self.util[l].mul_(a.decay).add_((1 - a.decay) * am * om)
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
            W = self.W[l].weight
            for j in js.tolist():
                new = (torch.rand(W[j].shape, generator=self.g, device=self.dev) * 2 - 1) * self.ibound[l]
                if l in self.kern:                          # new random incoming kernels (at least one)
                    row = self.random_rows(1, W.shape[1], self.dens[l])[0]
                    self.pm[l][j] = row
                    self.mask[l][j] = row[:, None, None].expand(W[j].shape)
                    self.age[l][j] = a.maturity - self.protect
                    new = new * self.mask[l][j]
                elif l in self.sl:
                    m = torch.rand(W[j].shape, generator=self.g, device=self.dev) < self.dens[l]
                    self.mask[l][j] = m
                    self.age[l][j] = a.maturity - self.protect      # withdrawable after `protect` steps
                    new = new * m
                W[j] = new
                self.W[l].bias[j] = 0.0
                cols = torch.arange(j * k, (j + 1) * k, device=self.dev) if l == 2 else j
                nxt[:, cols] = 0.0
                if (l + 1) in self.sl:
                    self.age[l + 1][:, cols] = a.maturity - self.protect
                self.util[l][j] = 0.0
                self.uage[l][j] = 0
                self.reset_at[l][j] = self.steps
            self.log["units_reset"] += js.numel()
            if a.exact_budget and a.trim_every_step and l in self.sl and l not in self.kern:
                self.trim_to_budget(l)

    @torch.no_grad()
    def trim_to_budget(self, l):
        """--trim_every_step: right after unit resets, put layer l back to exactly its budget. An excess is withdrawn
        among mature connections -- by the method's own score from the steps gathered since the last rewiring (by |w|
        if none yet; at random for the fixed mask or --prune_random) -- and a deficit is regrown at random positions.
        A reset unit's new connections are immature, so they are never withdrawn here."""
        W, M, age = self.W[l].weight, self.mask[l], self.age[l]
        fM, fW, fA = M.view(-1), W.view(-1), age.view(-1)
        excess = int(fM.sum()) - self.budget[l]
        if excess > 0:
            active = fM.nonzero().squeeze(1)
            pool = active[fA[active] >= self.a.maturity]
            if pool.numel() < excess:
                pool = active
            if self.score_type is None or self.a.prune_random:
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
            fW[grow] = (torch.rand(grow.numel(), generator=self.g, device=self.dev) * 2 - 1) * self.bound[l] * self.a.grow_init
            fA[grow] = 0

    def score(self, l):
        W = self.W[l].weight.abs()
        if self.a.prune_random:                             # control: withdraw mature connections at random
            return torch.rand(W.sum((2, 3)).shape if l in self.kern else W.shape, generator=self.g, device=self.dev)
        if l in self.kern:                                  # one score per kernel (input channel -> output channel)
            n = max(self.nwin, 1)
            if self.score_type == "mag":
                return W.sum((2, 3))
            if self.score_type == "grad":
                return self.gsum[l].sum((2, 3)) / n
            return (self.dsum[l] / n)[:, None] * W.sum((2, 3)) * (self.asum[l] / n)[None, :]
        if self.score_type == "mag":
            return W
        n = max(self.nwin, 1)
        if self.score_type == "grad":
            return self.gsum[l] / n
        a, d = self.asum[l] / n, self.dsum[l] / n
        shape = (-1, 1, 1, 1) if W.dim() == 4 else (-1, 1)
        ashape = (1, -1, 1, 1) if W.dim() == 4 else (1, -1)
        return d.view(shape) * W * a.view(ashape)

    @torch.no_grad()
    def rewire_kernels(self, l):
        """Withdraw the zeta fraction of mature kernels with the lowest flow (never a filter's last kernel) and grow
        new kernels at random empty (input, output) channel pairs, with small random weights, back to the layer's
        fixed kernel count (unit resets can add or remove a few kernels between rewirings)."""
        a, W, pm, age = self.a, self.W[l].weight, self.pm[l], self.age[l]
        active = pm.nonzero()                               # [n, 2] (out, in)
        s = self.score(l)
        cand = active[age[active[:, 0], active[:, 1]] >= a.maturity]
        k = min(int(a.zeta * active.shape[0]), cand.shape[0])
        if k == 0:
            return
        order = torch.argsort(s[cand[:, 0], cand[:, 1]])
        left = pm.sum(1).tolist()                           # kernels per filter
        kill = []
        for o, i in cand[order].tolist():
            if left[o] > 1:
                kill.append((o, i))
                left[o] -= 1
                if len(kill) == k:
                    break
        if not kill:
            return
        kill = torch.tensor(kill, device=self.dev)
        if a.unit_reset_rate > 0:
            self.log["withdrawn_from_reset"] += int((self.steps - self.reset_at[l - 1][kill[:, 1]] < a.diag_window).sum())
        pm[kill[:, 0], kill[:, 1]] = False
        W[kill[:, 0], kill[:, 1]] = 0.0
        free = (~pm).nonzero()
        n_grow = max(0, self.kcap[l] - int(pm.sum()))
        grow = free[torch.randperm(free.shape[0], generator=self.g, device=self.dev)[:n_grow]]
        pm[grow[:, 0], grow[:, 1]] = True
        W[grow[:, 0], grow[:, 1]] = (torch.rand((grow.shape[0],) + W.shape[2:], generator=self.g, device=self.dev)
                                     * 2 - 1) * self.bound[l] * a.grow_init
        age[grow[:, 0], grow[:, 1]] = 0
        self.mask[l] = pm[:, :, None, None].expand(W.shape).contiguous()
        self.log["pruned"] += kill.shape[0] * W.shape[2] * W.shape[3]
        self.log["grown"] += grow.shape[0] * W.shape[2] * W.shape[3]

    @torch.no_grad()
    def rewire(self):
        a = self.a
        for l in self.sl:
            if l in self.kern:
                self.rewire_kernels(l)
                continue
            W, M, age = self.W[l].weight, self.mask[l], self.age[l]
            fM, fW, fA = M.view(-1), W.view(-1), age.view(-1)
            s = self.score(l).reshape(-1)
            active = fM.nonzero().squeeze(1)
            mature = active[fA[active] >= a.maturity]
            k = int(a.zeta * active.numel())
            excess = active.numel() - self.budget[l] if a.exact_budget else 0
            k = min(k + max(0, excess), mature.numel())
            if k == 0 and excess >= 0:
                continue
            kill = mature[torch.topk(s[mature], k, largest=False).indices]
            if a.unit_reset_rate > 0:                     # how many withdrawn connections leave a recently reset unit
                if W.dim() == 4:
                    i = (kill // (W.shape[2] * W.shape[3])) % W.shape[1]
                elif l == 3:
                    i = (kill % W.shape[1]) // self.net.last_filter_output
                else:
                    i = kill % W.shape[1]
                self.log["withdrawn_from_reset"] += int((self.steps - self.reset_at[l - 1][i] < a.diag_window).sum())
            fM[kill] = False
            fW[kill] = 0.0
            inactive = (~fM).nonzero().squeeze(1)
            n_grow = (self.budget[l] - int(fM.sum())) if a.exact_budget else k   # exact: back to the initial count
            grow = inactive[torch.randperm(inactive.numel(), generator=self.g, device=self.dev)[:max(0, n_grow)]]
            fM[grow] = True
            fW[grow] = (torch.rand(grow.numel(), generator=self.g, device=self.dev) * 2 - 1) * self.bound[l] * a.grow_init
            fA[grow] = 0
            self.log["pruned"] += k
            self.log["grown"] += grow.numel()
        self.reset_window()

    def density(self):
        return [float(self.mask[l].float().mean()) for l in self.sl]

    @torch.no_grad()
    def orphan_check(self):
        """Units reset between `protect` and `protect + diag_window` steps ago (protection over): a unit counts as
        orphaned if it keeps fewer than half the layer's average number of live outgoing connections."""
        k = self.net.last_filter_output
        for l in range(4):                                  # layers whose outgoing connections are sparse
            if (l + 1) not in self.sl:
                continue
            M = self.mask[l + 1]
            if M.dim() == 4:
                out = M.sum((0, 2, 3)).float()
            elif l == 2:
                out = M.view(M.shape[0], -1, k).sum((0, 2)).float()
            else:
                out = M.sum(0).float()
            age = self.steps - self.reset_at[l]
            recent = (age >= self.protect) & (age < self.protect + self.a.diag_window)
            if recent.any():
                self.log["orphan_checked"] += int(recent.sum())
                self.log["orphaned"] += int((recent & (out < 0.5 * out.mean())).sum())


# ======================================================================================
# data
# ======================================================================================
def load_data(a, dev, rng):
    p = os.path.join(a.data_dir, "cifar10.pt")
    if a.fake_data:                                    # for testing without the dataset
        d = {"x": torch.randint(0, 256, (2000, 3072), dtype=torch.uint8), "y": torch.randint(0, 10, (2000,))}
    elif not os.path.exists(p):
        sys.exit(f"{p} not found: run python prepare_cifar.py first")
    else:
        d = torch.load(p)
    idx = rng.permutation(d["x"].shape[0])[: a.images_per_task]
    X = d["x"][idx].float() / 255.0
    X = ((X - X.mean(0)) / X.std()).view(-1, 3, 32, 32).to(dev)
    return X, d["y"][idx].long().to(dev)


def make_task(a, X, Y, rng, dev):
    if a.benchmark == "rlcifar":
        return X, torch.from_numpy(rng.integers(0, 10, X.shape[0])).long().to(dev)
    lp = torch.from_numpy(rng.permutation(10)).long().to(dev)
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

    sparse = a.method in SPARSE
    if sparse and a.hybrid:
        net = ConvNetW(a.hybrid_conv_mult, init=a.init, fc_width=a.hybrid_fc_width).to(dev)
    else:
        net = ConvNetW(a.sparse_mult if sparse else a.width_mult, init=a.init).to(dev)
    if a.method in ("bp", "l2", "snp"):
        learner = Backprop(net=net, step_size=a.lr, opt="sgd", loss="nll",
                           weight_decay=a.l2 if a.method in ("l2", "snp") else 0.0,
                           to_perturb=a.method == "snp", perturb_scale=a.perturb, device=dev)
    elif a.method == "cbp":
        learner = ConvCBP(net=net, step_size=a.lr, loss="nll", opt="sgd", replacement_rate=a.replacement_rate,
                          decay_rate=0.99, util_type="contribution", maturity_threshold=100, device=dev)
        learner.gnt = DeviceConvGnT(net=net.layers, hidden_activation="relu", opt=learner.opt,
                                    replacement_rate=a.replacement_rate, decay_rate=0.99, init="kaiming",
                                    num_last_filter_outputs=net.last_filter_output, util_type="contribution",
                                    maturity_threshold=100, device=dev)
    elif a.method == "l2init":
        learner = L2Init(net, a, dev, gen)
    elif a.method in NB.NEW:
        learner = NB.make(a.method, net, a, dev, gen)
    else:
        learner = SparseConvLearner(net, a, dev, gen)

    n_params = sum(p.numel() for p in net.parameters())
    if sparse:
        n_params -= sum(int((~learner.mask[l]).sum()) for l in learner.sl)

    acc_per_task, dead_per_task, dens_per_task = [], [], []
    t0, n = time.time(), X.shape[0]
    probes = {}
    if a.probe:                                    # trainability probe on copies (probe.py); main run unchanged
        cps, ptask = PR.checkpoints(a.tasks), PR.probe_task(X, a.seed, a.benchmark, dev)
        if -1 in cps:
            probes[cps[-1]] = PR.run_probe(learner, ptask, a.batch)
    for task in range(a.tasks):
        Xt, Yt = make_task(a, X, Y, rng, dev)
        for ep in range(a.epochs_per_task):
            order = torch.from_numpy(rng.permutation(n)).to(dev)
            correct = torch.zeros((), device=dev)
            for s in range(0, n, a.batch):
                b = order[s:s + a.batch]
                loss, out = learner.learn(Xt[b], Yt[b])
                correct += (out.argmax(1) == Yt[b]).sum()
            if not torch.isfinite(loss):
                break
        acc_per_task.append(float(correct) / n)
        if a.probe and task in cps:
            probes[cps[task]] = PR.run_probe(learner, ptask, a.batch)
        with torch.no_grad():
            _, feats = net.predict(Xt[:1000])
            dead_per_task.append([float(((f.sum((0, 2, 3)) if f.dim() == 4 else f.sum(0)) == 0).float().mean())
                                  for f in feats])
        if sparse:
            dens_per_task.append(learner.density())
            if a.unit_reset_rate > 0:
                learner.orphan_check()
        if a.verbose and (task % max(1, a.tasks // 20) == 0 or task == a.tasks - 1):
            print(f"task {task:4d}  acc {acc_per_task[-1]*100:5.1f}%  dead {np.mean(dead_per_task[-1])*100:4.1f}%"
                  f"  ({(time.time()-t0)/60:.1f} min)", flush=True)
        if not torch.isfinite(loss):                  # diverged: the rest of the run is at chance
            acc_per_task += [0.1] * (a.tasks - task - 1)
            dead_per_task += [dead_per_task[-1]] * (a.tasks - task - 1)
            print(f"diverged at task {task}; remaining tasks recorded at chance", flush=True)
            break

    res = dict(method=a.method, seed=a.seed, tasks=a.tasks, benchmark=a.benchmark, arch="convnet",
               init=a.init, width_mult=(a.sparse_mult if sparse else a.width_mult), granularity=a.granularity,
               hybrid=a.hybrid, sparse_layers=learner.sl if sparse else None, channels=[net.conv1.out_channels, net.conv2.out_channels, net.conv3.out_channels, net.fc1.out_features],
               density=a.density if sparse else 1.0, allocation=a.allocation, n_params=n_params, lr=a.lr, batch=a.batch,
               images_per_task=a.images_per_task, epochs_per_task=a.epochs_per_task,
               acc=acc_per_task, dead=dead_per_task, dens=dens_per_task,
               minutes=(time.time() - t0) / 60, device=str(dev))
    if a.probe:
        res["probe"] = {f"{k:g}": v[0] for k, v in probes.items()}
        res["probe_curve"] = {f"{k:g}": v[1] for k, v in probes.items()}
        res["probe_loss"] = {f"{k:g}": v[2] for k, v in probes.items()}
    if sparse:
        res.update(prune_random=a.prune_random, exact_budget=a.exact_budget, trim_every_step=a.trim_every_step,
                   live={str(l): int(learner.mask[l].sum()) for l in learner.sl},
                   budget={str(l): learner.budget[l] for l in learner.sl}, rewire_log=learner.log, zeta=a.zeta, grow_init=a.grow_init, sparse_l2=a.sparse_l2,
                   unit_reset_rate=a.unit_reset_rate, reset_protect=a.reset_protect,
                   update_every=a.update_every, maturity=a.maturity)
        if a.swap_act != "relu" or a.swap_er > 0:
            res.update(NB.settings(a))
    else:
        res.update(l2=a.l2, perturb=a.perturb, replacement_rate=a.replacement_rate, l2init=a.l2init)
        if a.method in NB.NEW:
            res.update(NB.settings(a))
            if hasattr(learner, "er_log"):
                res["erank_log"] = learner.er_log
    return res


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=DENSE + list(SPARSE))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--benchmark", choices=["lpcifar", "rlcifar"], default="lpcifar")
    p.add_argument("--tasks", type=int, default=200)
    p.add_argument("--images_per_task", type=int, default=10000)
    p.add_argument("--epochs_per_task", type=int, default=1)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--width_mult", type=float, default=1.0, help="dense: channel-count multiplier")
    p.add_argument("--l2", type=float, default=1e-4)
    p.add_argument("--perturb", type=float, default=1e-5)
    p.add_argument("--replacement_rate", type=float, default=1.6e-3)
    p.add_argument("--l2init", type=float, default=1e-3)
    NB.add_args(p)
    p.add_argument("--probe", action="store_true", help="trainability probe on copies (probe.py)")
    p.add_argument("--init", choices=["kaiming", "default"], default="kaiming")
    p.add_argument("--granularity", choices=["weight", "kernel"], default="weight",
                   help="sparse conv layers: one connection = one weight, or one whole kernel (channel pair)")
    p.add_argument("--sparse_mult", type=float, default=1.0, help="sparse: channel-count multiplier")
    p.add_argument("--hybrid", action="store_true",
                   help="sparse methods: dense convolutions (channels x --hybrid_conv_mult), sparse fully connected layers")
    p.add_argument("--hybrid_conv_mult", type=float, default=0.336)
    p.add_argument("--hybrid_fc_width", type=int, default=128)
    p.add_argument("--allocation", choices=["uniform", "erk"], default="uniform",
                   help="layer-wise density: uniform, or Erdos-Renyi-Kernel at the same total budget")
    p.add_argument("--density", type=float, default=0.1)
    p.add_argument("--update_every", type=int, default=100)
    p.add_argument("--maturity", type=int, default=200)
    p.add_argument("--zeta", type=float, default=0.05)
    p.add_argument("--grow_init", type=float, default=0.25)
    p.add_argument("--sparse_l2", type=float, default=3e-4)
    p.add_argument("--unit_reset_rate", type=float, default=0.0, help="sparse: fraction of units reset per step")
    p.add_argument("--trim_every_step", action="store_true",
                   help="with --exact_budget: restore each layer's budget right after every unit reset, not only at the "
                        "next rewiring")
    p.add_argument("--exact_budget", action="store_true",
                   help="sparse: at every rewiring (fixed mask: every --update_every steps) each layer returns to exactly "
                        "its initial connection count; without it, unit resets let the count drift")
    p.add_argument("--prune_random", action="store_true",
                   help="sparse control (review_study.py): withdraw mature connections at random instead of by score")
    p.add_argument("--decay", type=float, default=0.99, help="unit resets: utility running-average decay")
    p.add_argument("--reset_protect", type=int, default=0,
                   help="unit resets: steps a reset unit's new and outgoing connections are protected from withdrawal "
                        "(0 = --maturity, the original behavior)")
    p.add_argument("--diag_window", type=int, default=2000, help="diagnostics: what counts as 'recently reset'")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--fake_data", action="store_true")
    p.add_argument("--out", default="cnn_result.json")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse()
    r = run(a)
    with open(a.out + ".tmp", "w") as f:
        json.dump(r, f)
    os.replace(a.out + ".tmp", a.out)
    last = np.mean(r["acc"][-max(1, a.tasks // 10):]) * 100
    print(json.dumps({"method": r["method"], "seed": r["seed"], "minutes": round(r["minutes"], 1),
                      "n_params": r["n_params"], "last10pct_acc": round(last, 2)}))

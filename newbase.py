"""
Three recent (2026) remedies for loss of plasticity, as dense baselines for the supervised benchmarks
(plasticity_expr.py for the MLPs, cnn_expr.py for the CNN). Each follows its paper; where a paper leaves a choice open,
the choice is stated here.

  sleaky  Randomized Smooth-Leaky activation (Lillo & Cheney, ICLR 2026; their best variant in supervised continual
          learning). Every hidden ReLU becomes
              f(x) = r x + (1 - r) x sigmoid(s x),   r ~ U(l, u) per element in training, r = (l + u)/2 for predictions
          (s = c/p in the paper's notation: f depends on c and p only through their ratio). Plain SGD, no weight decay,
          as with the paper's activation-only comparisons. The online prediction of each batch is made with the mean
          r before the training step, so the reported accuracy is not affected by the activation's noise.
          Settings: s (--sl_s), l (--sl_l), u (--sl_u).

  l2er    L2 plus effective-rank regularization (Prakash et al., ICML 2026, Algorithm 1). SGD on the task loss with
          weight decay (--l2), and every U steps a separate gradient step of size beta (--er) on
              L_er = -(1/L) sum_l erank(H_l),   erank(H) = exp(-sum_i p_i log p_i),  p_i = s_i(H) / sum_j s_j(H)
          where H_l stacks the hidden features of fully connected layer l (post-activation; convolutional layers
          excluded, as in the paper) over the inputs of the last U steps. U = --er_every (default 8 steps = 128
          inputs at batch 16; the paper's default window is 100 inputs). The features are recomputed with the current
          weights at the update (the paper keeps them from the forward passes; the weights differ by U - 1 steps).
          Settings: L2 strength (--l2), beta (--er).

  adamo   AdamO (Rosseau, Mueller & Nowe, ICML 2026, with ReLU, the combination they recommend). Orthogonal
          initialization of every weight matrix (gain 1, biases zero); Adam on the task gradient only, followed by a
          decoupled isometry step  W <- W - lr_iso * lambda * grad R_iso(W),  lr_iso = lr (the paper's default),
              R_iso(W) = ||W^T W - I||_F^2 if out >= in, else ||W W^T - I||_F^2
          applied to every weight matrix including the output layer (convolutions reshaped to out x (in*k*k)).
          Settings: learning rate (--lr), lambda (--iso).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

NEW = ["sleaky", "l2er", "adamo"]


# ------------------------------------------------------------------------------------------------ helpers
def weight_modules(net):
    return [m for m in net.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]


def dense_feature_index(net, feats):
    """indices of the features that are outputs of fully connected hidden layers"""
    if hasattr(net, "fc1"):                        # cnn_expr.ConvNetW: [x1, x2, x3 (conv, flattened), x4, x5]
        return [3, 4]
    return list(range(len(feats)))                 # DeepFFNN: every hidden layer is fully connected


class SmoothLeaky(nn.Module):
    def __init__(self, s, l, u):
        super().__init__()
        self.s, self.l, self.u = s, l, u
        self.random = True

    def forward(self, x):
        if self.random and self.u > self.l:
            r = torch.empty_like(x).uniform_(self.l, self.u)
        else:
            r = 0.5 * (self.l + self.u)
        return r * x + (1 - r) * x * torch.sigmoid(self.s * x)


def install_activation(net, act_fn):
    """replace every hidden ReLU of a DeepFFNN (lop) or ConvNetW (cnn_expr) by act_fn()"""
    acts = []
    if hasattr(net, "in_layer"):                   # DeepFFNN: Layer.forward uses layer.act_layer
        for layer in [net.in_layer] + list(net.hidden_layers):
            layer.act_layer = act_fn()
            acts.append(layer.act_layer)
        k = 0
        for i, m in enumerate(net.layers):
            if isinstance(m, nn.ReLU):
                net.layers[i] = acts[k]
                k += 1
    else:                                          # ConvNetW.predict uses net.layers[1, 3, 5, 7, 9]
        for i, m in enumerate(net.layers):
            if isinstance(m, nn.ReLU):
                net.layers[i] = act_fn()
                acts.append(net.layers[i])
    return acts


def erank(H):
    """effective rank; None if the features are not finite (training has diverged: the effective-rank step is then
    skipped and the run goes on, so the divergence shows in its accuracy). If the GPU's SVD fails to converge, it is
    recomputed on the CPU in double precision (gradients flow through both)."""
    if not torch.isfinite(H).all():
        return None
    try:
        s = torch.linalg.svdvals(H)
    except torch.linalg.LinAlgError:
        s = torch.linalg.svdvals(H.double().cpu()).to(device=H.device, dtype=H.dtype)
    p = s / s.sum().clamp_min(1e-12)
    return torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum())


def iso_grad(W):
    """gradient of R_iso for one weight tensor (any shape with out first)"""
    M = W.reshape(W.shape[0], -1)
    if M.shape[0] >= M.shape[1]:
        G = 4 * M @ (M.T @ M - torch.eye(M.shape[1], device=M.device, dtype=M.dtype))
    else:
        G = 4 * (M @ M.T - torch.eye(M.shape[0], device=M.device, dtype=M.dtype)) @ M
    return G.reshape(W.shape)


# ------------------------------------------------------------------------------------------------ learners
class SmoothLeakyLearner:
    def __init__(self, net, a, dev, gen):
        self.net = net
        self.acts = install_activation(net, lambda: SmoothLeaky(a.sl_s, a.sl_l, a.sl_u))
        self.opt = torch.optim.SGD(net.parameters(), lr=a.lr)
        self._mode(False)                           # outside training steps, the mean slope

    def _mode(self, random):
        for m in self.acts:
            m.random = random

    def learn(self, x, y):
        with torch.no_grad():                       # online prediction with the mean slope
            self._mode(False)
            pred, _ = self.net.predict(x)
        self._mode(True)
        out, _ = self.net.predict(x)
        loss = F.cross_entropy(out, y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self._mode(False)                           # diagnostics between steps use the mean slope
        return loss.detach(), pred


class L2ERLearner:
    def __init__(self, net, a, dev, gen):
        self.net, self.a = net, a
        self.opt = torch.optim.SGD(net.parameters(), lr=a.lr, weight_decay=a.l2)
        self.buf, self.steps, self.er_log = [], 0, []

    def learn(self, x, y):
        out, _ = self.net.predict(x)
        loss = F.cross_entropy(out, y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.buf.append(x.detach())
        self.steps += 1
        if self.steps % self.a.er_every == 0:
            X = torch.cat(self.buf, 0)
            self.buf = []
            _, feats = self.net.predict(X)
            idx = dense_feature_index(self.net, feats)
            ers = [erank(feats[i].reshape(feats[i].shape[0], -1)) for i in idx]
            if any(e is None for e in ers):              # diverged: no effective-rank step
                self.skipped = getattr(self, "skipped", 0) + 1
                return loss.detach(), out.detach()
            l_er = -torch.stack(ers).mean()
            self.opt.zero_grad()
            l_er.backward()
            with torch.no_grad():
                for p in self.net.parameters():
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-self.a.er)
            if self.steps % (100 * self.a.er_every) == 0:
                self.er_log.append(float(-l_er))
        return loss.detach(), out.detach()


class AdamOLearner:
    def __init__(self, net, a, dev, gen):
        self.net, self.a = net, a
        self.W = []
        with torch.no_grad():
            for m in weight_modules(net):
                nn.init.orthogonal_(m.weight)
                if m.bias is not None:
                    m.bias.zero_()
                self.W.append(m.weight)
        self.opt = torch.optim.Adam(net.parameters(), lr=a.lr)

    def learn(self, x, y):
        out, _ = self.net.predict(x)
        loss = F.cross_entropy(out, y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()                             # Adam moments from the task gradient only
        with torch.no_grad():
            step = self.a.lr * self.a.iso
            for W in self.W:
                W.sub_(iso_grad(W), alpha=step)
        return loss.detach(), out.detach()


# ------------------------------------------------------------------------------------------------ swaps into our method
# (swap_study.py) The final sparse method can use Smooth-Leaky in place of ReLU (--swap_act sleaky, same --sl_* settings
# and the same mean-slope online prediction as the sleaky baseline) and/or add the effective-rank step of l2er to its own
# L2 (--swap_er beta > 0, every --er_every steps; gradients are masked so sparse weights stay at zero).
def act(z, a, random):
    if getattr(a, "swap_act", "relu") != "sleaky":
        return F.relu(z)
    if random and a.sl_u > a.sl_l:
        r = torch.empty_like(z).uniform_(a.sl_l, a.sl_u)
    else:
        r = 0.5 * (a.sl_l + a.sl_u)
    return r * z + (1 - r) * z * torch.sigmoid(a.sl_s * z)


def install_for_diagnostics(net, a):
    """the network's own predict (used for the dead-unit diagnostics) uses the swapped activation, mean slope"""
    if getattr(a, "swap_act", "relu") == "sleaky":
        for m in install_activation(net, lambda: SmoothLeaky(a.sl_s, a.sl_l, a.sl_u)):
            m.random = False


class ERStep:
    """the effective-rank step of l2er for a sparse learner: every er_every steps, one step of size beta on
    -mean erank of the fully connected hidden features of the buffered inputs, masked to the sparse connections"""
    def __init__(self, a):
        self.a, self.buf, self.n = a, [], 0

    def maybe_step(self, x, features_fn, params, masks):
        if self.a.swap_er <= 0:
            return
        self.buf.append(x.detach())
        self.n += 1
        if self.n % self.a.er_every:
            return
        X = torch.cat(self.buf, 0)
        self.buf = []
        feats = features_fn(X)
        ers = [erank(f.reshape(f.shape[0], -1)) for f in feats]
        if any(e is None for e in ers):                  # diverged: no effective-rank step
            return
        l_er = -torch.stack(ers).mean()
        for p in params:
            p.grad = None
        l_er.backward()
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-self.a.swap_er)
            for W, m in masks:
                W.mul_(m)


def make(method, net, a, dev, gen):
    return {"sleaky": SmoothLeakyLearner, "l2er": L2ERLearner, "adamo": AdamOLearner}[method](net, a, dev, gen)


def add_args(p):
    p.add_argument("--sl_s", type=float, default=1.0, help="sleaky: sigmoid steepness s = c/p")
    p.add_argument("--sl_l", type=float, default=0.3, help="sleaky: lower bound of the random slope")
    p.add_argument("--sl_u", type=float, default=0.8, help="sleaky: upper bound of the random slope")
    p.add_argument("--er", type=float, default=1e-3, help="l2er: step size of the effective-rank update")
    p.add_argument("--er_every", type=int, default=8, help="l2er: steps between effective-rank updates (window)")
    p.add_argument("--iso", type=float, default=1e-3, help="adamo: strength lambda of the isometry step")
    p.add_argument("--swap_act", choices=["relu", "sleaky"], default="relu",
                   help="sparse methods: hidden activation (sleaky uses --sl_s, --sl_l, --sl_u)")
    p.add_argument("--swap_er", type=float, default=0.0,
                   help="sparse methods: step size of an added effective-rank step (0 = off; window --er_every)")


def settings(a):
    return dict(sl_s=a.sl_s, sl_l=a.sl_l, sl_u=a.sl_u, er=a.er, er_every=a.er_every, iso=a.iso,
                swap_act=a.swap_act, swap_er=a.swap_er)

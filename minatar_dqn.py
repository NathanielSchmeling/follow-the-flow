"""
DQN on "switching MinAtar": the agent plays a repeating cycle of the five MinAtar games
(miniature 10x10 Atari: Breakout, Space Invaders, Asterix, Freeway, Seaquest), a small version
of the Switching-Atari setup where DQN-style agents lose plasticity (Abbas et al. 2023).
All games share one network: 10 input channels (games with fewer are zero-padded), 6 actions.

Several seeds train in one process with stacked networks (as in rl_sac_stacked.py).

Methods (--method):
  dqn      plain DQN (conv layer + two dense hidden layers of --width units)
  redo     DQN + ReDo: every --redo_every updates, hidden units whose normalized mean activation
           is <= --redo_tau are re-initialized (new incoming weights, zero outgoing weights)
  snp      DQN + shrink-and-perturb: AdamW weight decay --snp_wd and Gaussian noise --snp_noise
           on the weights after every update
  static   the two hidden layers sparse (--density), fixed random mask
  flow     the two hidden layers sparse, flow-rewired every --update_every updates with random
           starts (same rule as the supervised study and rl_sac_stacked.py)
  reset    DQN + periodic full reset (Nikishin et al. 2022): every --reset_every updates the whole network
           is re-initialized (optimizer state too); the replay buffer is kept
  cbp      continual backprop (Dohare et al. 2024) on the dense hidden layers: the unit replacement of `full`
           (--unit_reset_rate, same utility), without sparsity, rewiring or weight decay
  l2init   L2 toward the initial weights (Kumar et al. 2023): gradient + --l2init x (theta - theta_0)
  full     the full method of the supervised study: the two hidden layers sparse (--density) and flow-rewired
           with random starts, L2 (AdamW weight decay --full_wd), and continual-backprop-style unit resets
           (--unit_reset_rate per update: the lowest-utility unit older than 100 updates gets new random incoming
           connections at the layer's density and zero outgoing weights; utility = running mean |activation| x
           sum |outgoing weights|, decay 0.99)
  full2    the full method with three RL fixes, each switchable for ablation (rl_fix_study.py):
           --conv_reset 1   unit resets also cover the convolutional layer: the lowest-utility channel gets a new
                            random kernel, zero bias and zero outgoing weights (utility = running mean |activation| x
                            sum |outgoing weights|, as for hidden units; same per-unit rate)
           --anchor 1       L2 toward each weight's own starting value (strength --anchor_l2) instead of toward zero,
                            on every layer; a regrown connection or reset unit is anchored at its new start value
                            (with --anchor 0: AdamW weight decay --full_wd toward zero, as in `full`)
           --full_reset_every N   (default 0 = off) also reset the whole network every N updates, as `reset` does,
                            with fresh masks, anchors and bookkeeping (rl_reset_combo_study.py)
           --layer_reset n  replace the last n layers of the Q-network (1: output; 2: + second hidden layer; 3: + first
                            hidden layer; the convolutional layer is always kept) with a fresh copy that first trains
                            in the background for --probe_steps updates on replay data (all but the newest
                            --probe_holdout transitions), with the earlier layers frozen. When to replace (--trigger):
                              probe     every --probe_every updates; swap if the fresh copy's TD loss on the newest
                                        --probe_holdout transitions is below (1 - --probe_margin) x the current
                                        network's, i.e. if a blank slate learns the present better than what was learned
                              schedule  every --layer_reset_every updates, unconditionally (control: same swap, fixed times)
                              tderr     every --probe_every updates, if the window's TD loss exceeds (1 + --td_margin) x
                                        its running mean (a simpler change detector)
                            Each network decides on its own. Swapped layers get fresh optimizer state, fresh masks (as
                            trained in the background), the target network's copy, and (--anchor_relocate 1) anchors at
                            the fresh copy's start values.
           --adaptive 1     the forgetting budget follows need: every --update_every updates, each network measures
                            the fraction d of dormant units (window-mean |activation| <= --dormant_tau x the layer's
                            mean, the ReDo criterion) over its hidden units (and conv channels with --conv_reset 1);
                            for the next window rewiring turnover and reset rate are multiplied by d / --adaptive_ref,
                            so --zeta and --unit_reset_rate are the rates at 10% dormant units
--replay_ratio N: N gradient updates per environment step (default 1). High replay ratios are where
plasticity loss is best documented in deep RL.

Speed (results unchanged in kind):
  --stack_games   with --cycles 1, every (game, seed) pair is its own network, all trained in one process:
                  one batched update serves len(games) x len(seeds) networks. Results go to
                  --out_dir with "{game}" replaced by each game's name.
  CUDA graphs     on a GPU, for dqn / reset / redo, each update (sample -> target -> loss -> backward -> AdamW)
                  is captured once and replayed with a single launch, removing most per-operation overhead
                  (--no_graph turns it off). Full resets and ReDo modify parameters and optimizer state in place,
                  so the captured graph stays valid.
  --check_graph   self-test: the same updates with and without the graph from identical states; prints the
                  largest parameter difference and the speed of each. Run once before real runs.
The conv layer and output layer stay dense in all methods.

Exploration restarts at each game switch (epsilon 1.0 -> 0.05 over --eps_steps), the same for all
methods. Score = mean return of training episodes finished in the last 25% of each visit.

  python minatar_dqn.py --method flow --seeds 0 1 2 --out_dir minatar --verbose
"""
import argparse, copy, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from minatar import Environment

from rl_sac_stacked import SMLP, Rewirer

GAMES = ["breakout", "space_invaders", "asterix", "freeway", "seaquest"]
C, A = 10, 6                                               # padded channels, full action set


class StackedQ(nn.Module):
    """K independent Q-networks: conv(16, 3x3) -> flatten -> SMLP hidden layers -> 6 actions."""

    def __init__(self, K, width, density, gens):
        super().__init__()
        self.K = K
        bound = 1 / math.sqrt(C * 9)
        self.cw = nn.Parameter(torch.stack([(torch.rand(16, C, 3, 3, generator=g) * 2 - 1) * bound for g in gens]))
        self.cb = nn.Parameter(torch.stack([(torch.rand(16, generator=g) * 2 - 1) * bound for g in gens]))
        self.mlp = SMLP(K, 16 * 8 * 8, A, width, 2, density, gens)
        self.keep_feat, self.feat = False, None

    def features(self, x):                                 # x: [K, B, C, 10, 10]
        K, B = x.shape[:2]
        h = F.conv2d(x.transpose(0, 1).reshape(B, K * C, 10, 10), self.cw.reshape(K * 16, C, 3, 3),
                     self.cb.reshape(-1), groups=K)
        return F.relu(h).reshape(B, K, 16 * 64).transpose(0, 1)

    def forward(self, x, acts=None):
        f = self.features(x)
        if self.keep_feat and acts is not None:
            self.feat = f.detach()
        return self.mlp(f, acts)


def obs(env):
    s = env.state()
    out = np.zeros((C, 10, 10), np.float32)
    out[:s.shape[2]] = s.transpose(2, 0, 1)
    return out


class Agent:
    def __init__(self, K, a, dev, seeds, offset=0):
        self.K, self.a, self.dev = K, a, dev
        self.offset, self.slot_inits = offset, 0               # offset: a second, differently initialized agent (--twin)
        dens = a.density if a.method in ("static", "flow", "full", "full2") else 1.0
        gens = [torch.Generator().manual_seed(s * 1_000_003 + 7 + offset) for s in seeds]
        self.q = StackedQ(K, a.width, dens, gens).to(dev)
        self.qt = copy.deepcopy(self.q).requires_grad_(False)
        fused = dev.type == "cuda"
        wd = a.snp_wd if a.method == "snp" else (a.full_wd if a.method == "full" else 0.0)
        if a.method == "full2":
            wd = 0.0 if a.anchor else a.full_wd
        self.lam = a.anchor_l2 if a.method == "full2" else a.l2init
        self.use_graph = dev.type == "cuda" and not a.no_graph and a.method in ("dqn", "reset", "redo", "snp", "l2init")
        self.opt = torch.optim.AdamW(self.q.parameters(), lr=a.lr, weight_decay=wd, fused=fused,
                                     capturable=self.use_graph)
        self.graph, self.static_idx, self.warm = None, None, 0
        anchored = a.method == "l2init" or (a.method == "full2" and a.anchor)
        self.p0 = [p.detach().clone() for p in self.q.parameters()] if anchored else None
        self.anc = {id(p): p0 for p, p0 in zip(self.q.parameters(), self.p0)} if anchored else {}
        self.ar = torch.arange(K, device=dev)[:, None]
        ra = argparse.Namespace(**vars(a))
        if a.method in ("full", "full2"):
            ra.method = "flow"                              # the Rewirer's flow rule
        self.rew = Rewirer(self.q.mlp, self.opt, ra, dev, torch.Generator(device=dev).manual_seed(seeds[0] + 99 + offset)) \
            if dens < 1.0 else None
        self.q.mlp.track = a.method in ("flow", "full", "full2")
        mlp = self.q.mlp
        if a.method == "full2":
            self.q.keep_feat = True
            if self.rew and self.anc:
                self.rew.anchor = [self.anc[id(mlp.W[l])] for l in range(mlp.n_hidden)]
            L = mlp.n_hidden
            self.f2_util = [torch.zeros(K, mlp.W[l].shape[1], device=dev) for l in range(L)] + [torch.zeros(K, 16, device=dev)]
            self.f2_age = [torch.zeros(K, mlp.W[l].shape[1], device=dev) for l in range(L)] + [torch.zeros(K, 16, device=dev)]
            self.f2_racc = [[0.0] * K for _ in range(L + 1)]
            self.f2_win = [torch.zeros(K, mlp.W[l].shape[1], device=dev) for l in range(L)] + [torch.zeros(K, 16, device=dev)]
            self.f2_scale = [1.0] * K
            self.f2_log = []                                 # (update, mean dormant fraction, mean multiplier)
            self.conv_resets = 0
        self.lr_td = torch.zeros(K, device=dev) if (a.method == "full2" and a.layer_reset > 0
                                                    and a.trigger == "tderr") else None
        self.lr_slow = None                                  # TD-error trigger: running mean of window losses
        self.lr_log = []                                     # (update, swapped networks, current loss, fresh loss)
        self.layer_swaps = 0
        self.util = [torch.zeros(K, mlp.W[l].shape[1], device=dev) for l in range(mlp.n_hidden)]
        self.uage = [torch.zeros(K, mlp.W[l].shape[1], device=dev) for l in range(mlp.n_hidden)]
        self.racc = [0.0] * mlp.n_hidden
        self.unit_resets = 0
        self.ur_t = torch.zeros((), dtype=torch.long, device=dev)   # unit resets counted on the GPU (batched path)
        self.updates = 0
        self.resets = 0
        self.full_resets = 0
        self.seeds, self.dens = seeds, dens
        self.g = torch.Generator(device=dev).manual_seed(seeds[0] + 5 + offset)

    @torch.no_grad()
    def act(self, o, eps):                                 # o: [K, C, 10, 10]
        greedy = self.q(o[:, None]).squeeze(1).argmax(-1)
        rand = torch.randint(0, A, (self.K,), device=self.dev, generator=self.g)
        explore = torch.rand(self.K, device=self.dev, generator=self.g) < eps
        return torch.where(explore, rand, greedy)

    def _loss_step(self, buf, idx):
        """One DQN update from replay indices idx [K, B]; no CPU synchronization (capturable)."""
        a, ar = self.a, self.ar
        o, act, r = buf["o"][ar, idx].float(), buf["a"][ar, idx], buf["r"][ar, idx]
        o2, d = buf["o2"][ar, idx].float(), buf["d"][ar, idx]
        with torch.no_grad():
            y = r + a.gamma * (1 - d) * self.qt(o2).max(-1).values
        qa = self.q(o).gather(-1, act.unsqueeze(-1)).squeeze(-1)
        loss = F.smooth_l1_loss(qa, y, reduction="none").mean(1).sum()
        loss.backward()
        if self.p0 is not None:                             # L2 toward the initial weights
            for p, p0 in zip(self.q.parameters(), self.p0):
                p.grad.add_(p.detach() - p0, alpha=a.l2init)
        self.opt.step()
        if a.method == "snp":                               # perturb (default generator: capturable)
            with torch.no_grad():
                for p in self.q.parameters():
                    p.add_(torch.randn_like(p) * a.snp_noise)

    def update_idx(self, buf, idx):
        """Same algorithm as update(), reading the batch from the buffer; uses a CUDA graph when enabled."""
        a = self.a
        if not self.use_graph:
            o, act, r = buf["o"][self.ar, idx].float(), buf["a"][self.ar, idx], buf["r"][self.ar, idx]
            self.update(o, act, r, buf["o2"][self.ar, idx].float(), buf["d"][self.ar, idx])
            return
        if self.graph is None:
            if self.static_idx is None:
                self.static_idx = idx.clone()
                self.side = torch.cuda.Stream()
            self.static_idx.copy_(idx)
            if self.warm < 3:
                # warm-up: the first 3 updates run normally on a side stream (required before capture)
                self.side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.side):
                    self.opt.zero_grad(set_to_none=True)
                    self._loss_step(buf, self.static_idx)
                torch.cuda.current_stream().wait_stream(self.side)
                self.warm += 1
            else:
                # 4th update: capture (recording does not execute anything), then replay = the update itself
                self.opt.zero_grad(set_to_none=True)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self._loss_step(buf, self.static_idx)
                self.graph.replay()
        else:
            self.static_idx.copy_(idx)
            self.graph.replay()
        self.updates += 1
        if self.updates % a.target_every == 0:
            with torch.no_grad():
                for pt, p in zip(self.qt.parameters(), self.q.parameters()):
                    pt.copy_(p)

    def update(self, o, act, r, o2, d):
        a = self.a
        with torch.no_grad():
            y = r + a.gamma * (1 - d) * self.qt(o2).max(-1).values
        acts = [] if a.method in ("full", "cbp", "full2") else None
        qa = self.q(o, acts).gather(-1, act.unsqueeze(-1)).squeeze(-1)
        per_net = F.smooth_l1_loss(qa, y, reduction="none").mean(1)
        loss = per_net.sum()                                                 # per-seed means, summed
        if self.lr_td is not None:
            self.lr_td += per_net.detach()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        if self.p0 is not None:
            with torch.no_grad():
                for p, p0 in zip(self.q.parameters(), self.p0):
                    p.grad.add_(p - p0, alpha=self.lam)
        if self.rew:
            self.rew.after_backward()
        self.opt.step()
        if self.rew:
            self.rew.after_step()
        if a.method in ("full", "cbp") and a.unit_reset_rate > 0:
            self.reset_units([h.detach() for h in acts])
        if a.method == "full2":
            self.full2_step([h.detach() for h in acts], self.q.feat)
        if a.method == "snp":
            with torch.no_grad():
                for p in self.q.parameters():
                    p.add_(torch.randn(p.shape, device=self.dev, generator=self.g) * a.snp_noise)
        self.updates += 1
        if self.updates % a.target_every == 0:
            with torch.no_grad():
                for pt, p in zip(self.qt.parameters(), self.q.parameters()):
                    pt.copy_(p)

    def total_unit_resets(self):
        return self.unit_resets + int(self.ur_t.item())

    @torch.no_grad()
    def reset_units(self, acts):
        """Continual-backprop-style unit replacement on the (sparse) hidden layers, each network on its own."""
        a, mlp = self.a, self.q.mlp
        if mlp.density >= 1.0 and self.rew is None and not a.cbp_loop:
            return self.reset_units_batched(acts)
        for l in range(mlp.n_hidden):
            u = acts[l].abs().mean(1) * mlp.W[l + 1].abs().sum(1)          # [K, width]
            self.util[l].mul_(a.decay).add_((1 - a.decay) * u)
            self.uage[l] += 1
            self.racc[l] += a.unit_reset_rate * u.shape[1]
            n = int(self.racc[l])
            if n == 0:
                continue
            self.racc[l] -= n
            W, b, Wn = mlp.W[l], mlp.b[l], mlp.W[l + 1]
            sparse = mlp.density < 1.0
            bound = 1 / math.sqrt(W.shape[2]) / (math.sqrt(mlp.density) if sparse else 1.0)
            for k in range(self.K):
                mature = (self.uage[l][k] >= 100).nonzero().squeeze(1)
                if mature.numel() == 0:
                    continue
                js = mature[torch.topk(self.util[l][k][mature], min(n, mature.numel()), largest=False).indices]
                for j in js.tolist():
                    new = (torch.rand(W.shape[2], device=self.dev, generator=self.g) * 2 - 1) * bound
                    if sparse:
                        m = torch.rand(W.shape[2], device=self.dev, generator=self.g) < mlp.density
                        mlp.mask(l)[k, j] = m
                        new = new * m
                        if self.rew:
                            self.rew.age[l][k, j] = 0
                            if l + 1 < mlp.n_hidden:
                                self.rew.age[l + 1][k, :, j] = 0
                    W[k, j] = new
                    b[k, j] = 0.0
                    Wn[k, :, j] = 0.0
                    for p, sl in ((W, (k, j)), (b, (k, j)), (Wn, (k, slice(None), j))):
                        st = self.opt.state.get(p, {})
                        for key in ("exp_avg", "exp_avg_sq"):
                            if key in st:
                                st[key][sl] = 0.0
                    self.util[l][k, j] = 0.0
                    self.uage[l][k, j] = 0
                    self.unit_resets += 1

    @torch.no_grad()
    def reset_units_batched(self, acts):
        """The same replacement as the loop in reset_units for dense networks (continual backprop), done for all
        networks and units of a layer at once without waiting on the GPU: in each network, the n lowest-utility units
        older than 100 updates (fewer if fewer are that old) get new uniform incoming weights in +-1/sqrt(fan-in), zero
        bias, zero outgoing weights, zeroed Adam moments, zero utility and age. Only the random draws differ from the
        loop (one draw per layer instead of one per unit)."""
        a, mlp = self.a, self.q.mlp
        for l in range(mlp.n_hidden):
            u = acts[l].abs().mean(1) * mlp.W[l + 1].abs().sum(1)          # [K, width]
            self.util[l].mul_(a.decay).add_((1 - a.decay) * u)
            self.uage[l] += 1
            self.racc[l] += a.unit_reset_rate * u.shape[1]
            n = min(int(self.racc[l]), u.shape[1])
            if n == 0:
                continue
            self.racc[l] -= int(self.racc[l])
            W, b, Wn = mlp.W[l], mlp.b[l], mlp.W[l + 1]
            fan_in = W.shape[2]
            bound = 1 / math.sqrt(fan_in)
            mature = self.uage[l] >= 100                                     # [K, width]
            vals, js = torch.topk(self.util[l].masked_fill(~mature, float("inf")), n, dim=1, largest=False)
            ok = torch.gather(mature, 1, js)                                 # [K, n]: only mature units are replaced
            okf = ok.to(W.dtype)
            kk = self.ar.expand(-1, n)                                       # [K, n]
            new = (torch.rand(self.K, n, fan_in, device=self.dev, generator=self.g) * 2 - 1) * bound
            W[kk, js] = torch.where(ok[..., None], new, W[kk, js])
            b[kk, js] = b[kk, js] * (1 - okf)
            Wn_cols = Wn.transpose(1, 2)                                     # [K, width, out] view
            Wn_cols[kk, js] = Wn_cols[kk, js] * (1 - okf)[..., None]
            for p, cols in ((W, False), (b, False), (Wn, True)):
                st = self.opt.state.get(p, {})
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in st:
                        t = st[key].transpose(1, 2) if cols else st[key]
                        keep = (1 - okf)[..., None] if t.dim() == 3 else (1 - okf)
                        t[kk, js] = t[kk, js] * keep
            self.util[l][kk, js] = self.util[l][kk, js] * (1 - okf)
            self.uage[l][kk, js] = self.uage[l][kk, js] * (1 - okf)
            self.ur_t += ok.sum()

    def _zero_adam(self, p, sl):
        st = self.opt.state.get(p, {})
        for key in ("exp_avg", "exp_avg_sq"):
            if key in st:
                st[key][sl] = 0.0

    def _set(self, p, sl, value):
        """set a slice of a parameter, and its anchor (the start value of the new connections) if anchored"""
        p[sl] = value
        if id(p) in self.anc:
            self.anc[id(p)][sl] = p[sl]
        self._zero_adam(p, sl)

    @torch.no_grad()
    def full2_step(self, acts, feat):
        """full2: unit resets on the hidden layers and (--conv_reset) the conv channels, per-network rates
        (--adaptive), anchors kept in step with every reset."""
        a, mlp, K = self.a, self.q.mlp, self.K
        L = mlp.n_hidden
        fc = feat.view(K, feat.shape[1], 16, 64).abs().mean((1, 3))           # [K, 16] channel activity
        act_means = [h.abs().mean(1) for h in acts] + [fc]
        for i, m in enumerate(act_means):
            self.f2_win[i] += m
        self.updates_f2 = getattr(self, "updates_f2", 0) + 1
        if a.adaptive and self.updates_f2 % a.update_every == 0:              # measure need, set next window's rates
            layers = range(L + 1) if a.conv_reset else range(L)
            dorm = torch.zeros(K, device=self.dev)
            units = 0
            for i in layers:
                w = self.f2_win[i]
                dorm += (w / (w.mean(1, keepdim=True) + 1e-9) <= a.dormant_tau).float().sum(1)
                units += w.shape[1]
            d = (dorm / units).tolist()
            self.f2_scale = [x / a.adaptive_ref for x in d]
            self.f2_log.append((self.updates_f2, sum(d) / K, sum(self.f2_scale) / K))
            if self.rew:
                self.rew.zeta_scale = self.f2_scale
        if self.updates_f2 % a.update_every == 0:
            for w in self.f2_win:
                w.zero_()
        if a.unit_reset_rate <= 0:
            return
        layers = list(range(L)) + ([L] if a.conv_reset else [])
        for i in layers:
            if i < L:
                u = act_means[i] * mlp.W[i + 1].abs().sum(1)                   # [K, width]
            else:                                                             # conv channel c feeds 64 inputs of W0
                u = fc * mlp.W[0].abs().view(K, mlp.W[0].shape[1], 16, 64).sum((1, 3))
            self.f2_util[i].mul_(a.decay).add_((1 - a.decay) * u)
            self.f2_age[i] += 1
            width = u.shape[1]
            for k in range(K):
                self.f2_racc[i][k] += a.unit_reset_rate * width * self.f2_scale[k]
                n = int(self.f2_racc[i][k])
                if n == 0:
                    continue
                self.f2_racc[i][k] -= n
                mature = (self.f2_age[i][k] >= 100).nonzero().squeeze(1)
                if mature.numel() == 0:
                    continue
                js = mature[torch.topk(self.f2_util[i][k][mature], min(n, mature.numel()), largest=False).indices]
                for j in js.tolist():
                    if i < L:
                        self._reset_hidden(i, k, j)
                    else:
                        self._reset_channel(k, j)
                    self.f2_util[i][k, j] = 0.0
                    self.f2_age[i][k, j] = 0

    @torch.no_grad()
    def _reset_hidden(self, l, k, j):
        mlp = self.q.mlp
        W, b, Wn = mlp.W[l], mlp.b[l], mlp.W[l + 1]
        sparse = mlp.density < 1.0
        bound = 1 / math.sqrt(W.shape[2]) / (math.sqrt(mlp.density) if sparse else 1.0)
        new = (torch.rand(W.shape[2], device=self.dev, generator=self.g) * 2 - 1) * bound
        if sparse:
            m = torch.rand(W.shape[2], device=self.dev, generator=self.g) < mlp.density
            mlp.mask(l)[k, j] = m
            new = new * m
            if self.rew:
                self.rew.age[l][k, j] = 0
                if l + 1 < mlp.n_hidden:
                    self.rew.age[l + 1][k, :, j] = 0
        self._set(W, (k, j), new)
        self._set(b, (k, j), 0.0)
        self._set(Wn, (k, slice(None), j), 0.0)
        self.unit_resets += 1

    @torch.no_grad()
    def _reset_channel(self, k, c):
        q, mlp = self.q, self.q.mlp
        bound = 1 / math.sqrt(C * 9)
        self._set(q.cw, (k, c), (torch.rand(C, 3, 3, device=self.dev, generator=self.g) * 2 - 1) * bound)
        self._set(q.cb, (k, c), 0.0)
        cols = slice(c * 64, (c + 1) * 64)
        self._set(mlp.W[0], (k, slice(None), cols), 0.0)                      # outgoing weights (mask unchanged)
        if self.rew:
            self.rew.age[0][k, :, cols] = 0                                   # protect them from pruning while they regrow
        self.conv_resets += 1

    @torch.no_grad()
    def reinit_slots(self, ks):
        """re-initialize networks ks of the stack (weights, masks, target, optimizer state, anchors, bookkeeping), as at
        the start but with new random draws; the other networks are untouched (--twin)"""
        self.slot_inits += 1
        gens = [torch.Generator().manual_seed(s * 1_000_003 + 7 + self.offset + 104_729 * self.slot_inits)
                for s in self.seeds]
        fresh = StackedQ(self.K, self.a.width, self.dens, gens).to(self.dev)
        for p, pq, pt in zip(fresh.parameters(), self.q.parameters(), self.qt.parameters()):
            for k in ks:
                pq[k] = p[k]
                pt[k] = p[k]
                if id(pq) in self.anc:
                    self.anc[id(pq)][k] = p[k]
                self._zero_adam(pq, (k,))
        for b, bq, bt in zip(fresh.buffers(), self.q.buffers(), self.qt.buffers()):
            for k in ks:
                bq[k] = b[k]
                bt[k] = b[k]
        if self.rew:
            for l in range(self.q.mlp.n_hidden):
                for k in ks:
                    self.rew.age[l][k] = 10 ** 9
                    self.rew.asum[l][k] = 0.0
                    self.rew.dsum[l][k] = 0.0
        for name in ("f2_util", "f2_age", "f2_win", "util", "uage"):
            for t in getattr(self, name, []):
                for k in ks:
                    t[k] = 0.0
        if hasattr(self, "f2_racc"):
            for row in self.f2_racc:
                for k in ks:
                    row[k] = 0.0

    @torch.no_grad()
    def full_reset(self):
        """Re-initialize the whole network and the optimizer; keep the replay buffer."""
        self.full_resets += 1
        gens = [torch.Generator().manual_seed(s * 1_000_003 + 7 + 7919 * self.full_resets) for s in self.seeds]
        fresh = StackedQ(self.K, self.a.width, self.dens, gens).to(self.dev)
        part = self.a.reset_part                            # all / conv (convolutional layer only) / mlp (the rest)
        for (n, p), pq, pt in zip(fresh.named_parameters(), self.q.parameters(), self.qt.parameters()):
            if part != "all" and (n in ("cw", "cb")) != (part == "conv"):
                continue
            pq.copy_(p)                                     # in place: same tensors, so a captured graph stays valid
            pt.copy_(p)
            for v in self.opt.state.get(pq, {}).values():   # fresh optimizer state, in place
                if torch.is_tensor(v):
                    v.zero_()

    @torch.no_grad()
    def full2_full_reset(self):
        """full2 --full_reset_every: periodic full reset of the whole sparse network. Weights, biases, sparse masks
        (a fresh random mask, as at the start), optimizer state, target network, anchors (the new start values) and
        all bookkeeping of rewiring, unit resets and the adaptive rate start over; the replay buffer is kept."""
        self.full_resets += 1
        gens = [torch.Generator().manual_seed(s * 1_000_003 + 7 + 7919 * self.full_resets) for s in self.seeds]
        fresh = StackedQ(self.K, self.a.width, self.dens, gens).to(self.dev)
        if self.a.reset_part == "mlp":                      # keep the convolutional layer (rl_cheap_study.py)
            for (n, p), pq, pt in zip(fresh.named_parameters(), self.q.parameters(), self.qt.parameters()):
                if n in ("cw", "cb"):
                    continue
                pq.copy_(p)
                pt.copy_(p)
                for v in self.opt.state.get(pq, {}).values():
                    if torch.is_tensor(v):
                        v.zero_()
                if id(pq) in self.anc:
                    self.anc[id(pq)].copy_(p)
            for (_, b), (_, bq), (_, bt) in zip(fresh.named_buffers(), self.q.named_buffers(), self.qt.named_buffers()):
                bq.copy_(b)                                 # the sparse masks (all in the MLP)
                bt.copy_(b)
        else:
            for p, pq, pt in zip(fresh.parameters(), self.q.parameters(), self.qt.parameters()):
                pq.copy_(p)
                pt.copy_(p)
            for (_, b), (_, bq), (_, bt) in zip(fresh.named_buffers(), self.q.named_buffers(), self.qt.named_buffers()):
                bq.copy_(b)                                     # the sparse masks
                bt.copy_(b)
            for st in self.opt.state.values():
                for v in st.values():
                    if torch.is_tensor(v):
                        v.zero_()
            if self.p0 is not None:
                for p, p0 in zip(self.q.parameters(), self.p0):
                    p0.copy_(p)
        if self.rew:
            for l in range(self.q.mlp.n_hidden):
                self.rew.age[l].fill_(10 ** 9)               # as at the start: initial connections count as mature
                self.rew.asum[l].zero_()
                self.rew.dsum[l].zero_()
                self.rew.dsum_actor[l].zero_()
            self.rew.nwin = 0
        L = self.q.mlp.n_hidden
        for lst in (self.f2_util, self.f2_age, self.f2_win):
            for i, t in enumerate(lst):
                if self.a.reset_part != "mlp" or i < L:     # conv-channel bookkeeping is kept with the conv layer
                    t.zero_()
        self.f2_racc = [[0.0] * self.K if (self.a.reset_part != "mlp" or i < L) else r for i, r in enumerate(self.f2_racc)]
        self.f2_scale = [1.0] * self.K
        if self.rew:
            self.rew.zeta_scale = None if not self.a.adaptive else self.f2_scale

    # ---------------------------------------------------------------- triggered replacement of the later layers
    def _fresh_layers(self, start):
        """fresh weights for MLP layers start..end, initialized as SMLP does (sparse hidden layers get new masks)"""
        mlp, K, dev = self.q.mlp, self.K, self.dev
        W, b, M, W0, b0 = [], [], [], [], []
        for l in range(start, len(mlp.W)):
            o, i = mlp.W[l].shape[1:]
            bound = 1 / math.sqrt(i)
            w = (torch.rand(K, o, i, device=dev, generator=self.g) * 2 - 1) * bound
            bb = (torch.rand(K, o, device=dev, generator=self.g) * 2 - 1) * bound
            m = None
            if l < mlp.n_hidden and mlp.density < 1.0:
                m = torch.rand(K, o, i, device=dev, generator=self.g) < mlp.density
                w = w * m / math.sqrt(mlp.density)
            W.append(w.requires_grad_())
            b.append(bb.requires_grad_())
            M.append(m)
            W0.append(w.detach().clone())
            b0.append(bb.detach().clone())
        return W, b, M, W0, b0

    def _head(self, feat, start, W, b):
        """Q-values with MLP layers < start from the current network (frozen) and the rest from W, b"""
        mlp = self.q.mlp
        x = feat
        for l in range(len(mlp.W)):
            Wl, bl = (mlp.W[l].detach(), mlp.b[l].detach()) if l < start else (W[l - start], b[l - start])
            x = torch.baddbmm(bl.unsqueeze(1), x, Wl.transpose(1, 2))
            if l < mlp.n_hidden:
                x = F.relu(x)
        return x

    def _batch(self, buf, idx):
        o, act, r = buf["o"][self.ar, idx].float(), buf["a"][self.ar, idx], buf["r"][self.ar, idx]
        o2, d = buf["o2"][self.ar, idx].float(), buf["d"][self.ar, idx]
        with torch.no_grad():
            y = r + self.a.gamma * (1 - d) * self.qt(o2).max(-1).values
            feat = self.q.features(o)
        return feat, act, y

    def _td(self, q, act, y):
        return F.smooth_l1_loss(q.gather(-1, act.unsqueeze(-1)).squeeze(-1), y, reduction="none").mean(1)   # [K]

    def maybe_layer_reset(self, buf, size, ptr):
        a = self.a
        if a.trigger == "schedule":
            if self.updates % a.layer_reset_every != 0:
                return
            cand = list(range(self.K))
        else:
            if self.updates % a.probe_every != 0:
                return
            if a.trigger == "tderr":
                win = (self.lr_td / a.probe_every).tolist()
                self.lr_td.zero_()
                if self.lr_slow is None:
                    self.lr_slow = win
                    return
                cand = [k for k in range(self.K) if win[k] > (1 + a.td_margin) * self.lr_slow[k]]
                self.lr_slow = [0.9 * s + 0.1 * w for s, w in zip(self.lr_slow, win)]
                if not cand:
                    return
            else:
                cand = list(range(self.K))
        H = a.probe_holdout
        if size < H + 5 * a.batch:
            return
        start = len(self.q.mlp.W) - a.layer_reset
        W, b, M, W0, b0 = self._fresh_layers(start)
        opt = torch.optim.Adam(W + b, lr=a.lr)
        lam = a.anchor_l2 if a.anchor else 0.0
        for _ in range(a.probe_steps):                    # background training on all but the newest H transitions
            off = torch.randint(H, size, (self.K, a.batch), device=self.dev, generator=self.g)
            feat, act, y = self._batch(buf, (ptr - 1 - off) % a.buffer)
            loss = self._td(self._head(feat, start, W, b), act, y).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                for j, (w, bb) in enumerate(zip(W, b)):
                    if lam:
                        w.grad.add_(w - W0[j], alpha=lam)
                        bb.grad.add_(bb - b0[j], alpha=lam)
                    if M[j] is not None:
                        w.grad.mul_(M[j])
            opt.step()
            with torch.no_grad():
                for j, w in enumerate(W):
                    if M[j] is not None:
                        w.mul_(M[j])
        with torch.no_grad():                              # compare on the newest H transitions
            cur, fresh, n = torch.zeros(self.K, device=self.dev), torch.zeros(self.K, device=self.dev), 0
            for s0 in range(0, H, 250):
                off = torch.arange(s0, min(H, s0 + 250), device=self.dev).expand(self.K, -1)
                feat, act, y = self._batch(buf, (ptr - 1 - off) % a.buffer)
                cur += self._td(self.q.mlp(feat), act, y)
                fresh += self._td(self._head(feat, start, W, b), act, y)
                n += 1
            cur, fresh = (cur / n).tolist(), (fresh / n).tolist()
        swap = cand if a.trigger != "probe" else [k for k in cand if fresh[k] < (1 - a.probe_margin) * cur[k]]
        self.lr_log.append((self.updates, swap, [round(x, 5) for x in cur], [round(x, 5) for x in fresh]))
        if swap:
            self._swap(start, swap, W, b, M, W0, b0)

    @torch.no_grad()
    def _swap(self, start, ks, W, b, M, W0, b0):
        mlp, qtm = self.q.mlp, self.qt.mlp
        for j, l in enumerate(range(start, len(mlp.W))):
            for k in ks:
                for P, PT, new, new0 in ((mlp.W[l], qtm.W[l], W[j], W0[j]), (mlp.b[l], qtm.b[l], b[j], b0[j])):
                    P[k] = new[k]
                    PT[k] = new[k]
                    self._zero_adam(P, (k,))
                    if id(P) in self.anc and self.a.anchor_relocate:
                        self.anc[id(P)][k] = new0[k]          # anchored at the fresh copy's start values
                if M[j] is not None:
                    mlp.mask(l)[k] = M[j][k]
                    qtm.mask(l)[k] = M[j][k]
                    if self.rew:
                        self.rew.age[l][k] = 10 ** 9          # as at the start
                if l < mlp.n_hidden:
                    self.f2_util[l][k] = 0.0
                    self.f2_age[l][k] = 0
        self.layer_swaps += len(ks)

    @torch.no_grad()
    def redo(self, o):
        """ReDo (Sokar et al. 2023) on the dense hidden layers."""
        acts = []
        self.q.mlp.track = False
        self.q(o, acts)
        mlp = self.q.mlp
        for l, h in enumerate(acts):                        # h: [K, B, width]
            s = h.abs().mean(1)
            s = s / (s.mean(1, keepdim=True) + 1e-9)
            dormant = s <= self.a.redo_tau                 # [K, width]
            if not dormant.any():
                continue
            W, b, Wn = mlp.W[l], mlp.b[l], mlp.W[l + 1]
            bound = 1 / math.sqrt(W.shape[2])
            for k in range(self.K):
                idx = dormant[k].nonzero().squeeze(1)
                if idx.numel() == 0:
                    continue
                W[k, idx] = (torch.rand(idx.numel(), W.shape[2], device=self.dev, generator=self.g) * 2 - 1) * bound
                b[k, idx] = 0.0
                Wn[k][:, idx] = 0.0
                for p, sl in ((W, (k, idx)), (b, (k, idx)), (Wn, (k, slice(None), idx))):
                    st = self.opt.state.get(p, {})
                    for key in ("exp_avg", "exp_avg_sq"):
                        if key in st:
                            st[key][sl] = 0.0
                self.resets += idx.numel()

    @torch.no_grad()
    def dead_fraction(self, o):
        acts = []
        track = self.q.mlp.track
        self.q.mlp.track = False
        self.q(o, acts)
        self.q.mlp.track = track
        return torch.stack([(h.sum(1) == 0).float().mean(1) for h in acts]).mean(0).tolist()


class Twin:
    """--twin: two agents of the same method on the same replay data. For each network slot k one of them acts (the
    active network) and the other trains in the background (the candidate); both learn from every batch.
      gated     every --twin_check updates, both predict the newest finished episodes of the current game (up to
                --twin_holdout transitions); score = mean |Q(s,a) - actual discounted return| (--twin_crit mc) or TD loss
                against the active network's target (--twin_crit td). If the candidate's score is lower by the margin
                (screen), it AUDITIONS: it acts until --audition_episodes episodes finish (at most --audition_steps steps);
                if their mean return is at least the active network's mean over its last (up to 5) episodes in the same
                game, the swap is kept and the old active network is re-initialized as the new candidate; otherwise the
                old network takes back over. A candidate that has not won within --twin_refresh updates is re-initialized.
      schedule  every --twin_refresh updates, the candidate takes over and the old active network is re-initialized
                (AltNet's protocol, Maheshwari et al. 2025)."""

    def __init__(self, K, a, dev, seeds):
        a.no_graph = True                    # two agents with captured CUDA graphs failed on the GPU; normal updates are
        self.A = [Agent(K, a, dev, seeds), Agent(K, a, dev, seeds, offset=50_021)]     # identical (rl_compare --check)
        self.K, self.a, self.dev = K, a, dev
        self.active = [0] * K
        self.born = [0] * K                                   # update at which each slot's candidate was initialized
        self.aud = [None] * K
        self.updates, self.next_check = 0, a.twin_check
        self.g, self.ar = self.A[0].g, self.A[0].ar
        self.swaps = self.aud_pass = self.aud_fail = self.refreshes = 0
        self.log = []                                         # (update, k, active error, candidate error, event)

    # what run() reads from an agent
    rew = property(lambda self: self.A[0].rew)
    graph = property(lambda self: self.A[0].graph)
    resets = property(lambda self: self.A[0].resets)
    full_resets = property(lambda self: self.A[0].full_resets)
    unit_resets = property(lambda self: self.A[0].unit_resets + self.A[1].unit_resets)

    def dead_fraction(self, o):
        return self.A[0].dead_fraction(o)

    @torch.no_grad()
    def act(self, o, eps):
        g0 = self.A[0].q(o[:, None]).squeeze(1).argmax(-1)
        g1 = self.A[1].q(o[:, None]).squeeze(1).argmax(-1)
        greedy = torch.where(torch.tensor(self.active, device=self.dev).bool(), g1, g0)
        rand = torch.randint(0, A, (self.K,), device=self.dev, generator=self.g)
        explore = torch.rand(self.K, device=self.dev, generator=self.g) < eps
        return torch.where(explore, rand, greedy)

    def update_idx(self, buf, idx):
        for ag in self.A:
            ag.update_idx(buf, idx)
        self.updates += 1

    @torch.no_grad()
    def _scores(self, buf, size, ptr, t):
        a, K = self.a, self.K
        W = min(a.twin_holdout, size, t % a.visit_steps + 1)  # newest transitions of the current game only
        pos = (ptr - 1 - torch.arange(W, device=self.dev)) % a.buffer      # newest first
        r = buf["r"][:, pos].cpu().numpy()
        d = buf["d"][:, pos].cpu().numpy()
        G, valid = np.zeros((K, W)), np.zeros((K, W), bool)
        g, seen = np.zeros(K), np.zeros(K, bool)
        for i in range(W):                                    # backwards in time: G_t = r_t + gamma (1 - d_t) G_{t+1}
            g = r[:, i] + a.gamma * (1 - d[:, i]) * g
            seen |= d[:, i] > 0
            G[:, i], valid[:, i] = g, seen                    # valid only within finished episodes
        err = np.zeros((2, K))
        for s0 in range(0, W, 1000):
            p = pos[s0:s0 + 1000].expand(K, -1)
            o, act = buf["o"][self.ar, p].float(), buf["a"][self.ar, p]
            if a.twin_crit == "td":
                o2, rr, dd = buf["o2"][self.ar, p].float(), buf["r"][self.ar, p], buf["d"][self.ar, p]
                y0 = rr + a.gamma * (1 - dd) * self.A[0].qt(o2).max(-1).values
                y1 = rr + a.gamma * (1 - dd) * self.A[1].qt(o2).max(-1).values
                act_sel = torch.tensor(self.active, device=self.dev).bool()[:, None]
                y = torch.where(act_sel, y1, y0)              # the ACTIVE network's targets for both
            for j in range(2):
                q = self.A[j].q(o).gather(-1, act.unsqueeze(-1)).squeeze(-1)
                if a.twin_crit == "td":
                    err[j] += F.smooth_l1_loss(q, y, reduction="none").sum(1).cpu().numpy()
                else:
                    gt = torch.as_tensor(G[:, s0:s0 + 1000], device=self.dev, dtype=q.dtype)
                    m = torch.as_tensor(valid[:, s0:s0 + 1000], device=self.dev, dtype=q.dtype)
                    err[j] += ((q - gt).abs() * m).sum(1).cpu().numpy()
        n = np.full(K, W) if a.twin_crit == "td" else valid.sum(1)
        return err / np.maximum(n, 1), n

    def on_step(self, buf, size, ptr, t, episodes):
        """called once per environment step, after the updates"""
        a = self.a
        v = t // a.visit_steps
        for k, au in enumerate(self.aud):                     # auditions in progress
            if au is None:
                continue
            new = [x[3] for x in episodes[k][au["n0"]:] if x[1] == au["v"]]
            switched = v != au["v"]
            if len(new) >= a.audition_episodes or t - au["t0"] >= a.audition_steps or switched:
                ok = (au["prev"] is None or float(np.mean(new)) >= au["prev"]) if new else not switched
                if ok:
                    self.A[au["old"]].reinit_slots([k])       # the old active network becomes the new candidate
                    self.born[k] = self.updates
                    self.swaps += 1
                    self.aud_pass += 1
                else:
                    self.active[k] = au["old"]
                    self.aud_fail += 1
                self.log.append((self.updates, k, None, None, "keep" if ok else "revert"))
                self.aud[k] = None
        if self.updates < self.next_check:
            return
        self.next_check += a.twin_check
        if a.twin == "schedule":
            for k in range(self.K):
                if self.updates - self.born[k] >= a.twin_refresh:
                    old = self.active[k]
                    self.active[k] = 1 - old
                    self.A[old].reinit_slots([k])
                    self.born[k] = self.updates
                    self.swaps += 1
                    self.log.append((self.updates, k, None, None, "swap"))
            return
        err, n = self._scores(buf, size, ptr, t)
        for k in range(self.K):
            if self.aud[k] is not None:
                continue
            ea, ec = err[self.active[k], k], err[1 - self.active[k], k]
            if n[k] >= a.twin_min and ec < (1 - a.twin_margin) * ea:
                mine = [x[3] for x in episodes[k] if x[1] == v][-5:]
                self.aud[k] = dict(t0=t, n0=len(episodes[k]), v=v, prev=float(np.mean(mine)) if mine else None,
                                   old=self.active[k])
                self.active[k] = 1 - self.active[k]
                self.log.append((self.updates, k, round(float(ea), 4), round(float(ec), 4), "audition"))
            elif self.updates - self.born[k] >= a.twin_refresh:
                self.A[1 - self.active[k]].reinit_slots([k])
                self.born[k] = self.updates
                self.refreshes += 1
                self.log.append((self.updates, k, round(float(ea), 4), round(float(ec), 4), "refresh"))


def nets_of(a):
    """(game or None, seed) for each stacked network. With --stack_games every (game, seed) pair is a network that
    plays only its game; otherwise each seed is a network that follows the shared schedule."""
    if a.stack_games:
        assert a.cycles == 1, "--stack_games needs --cycles 1"
        return [(g, s) for g in a.games for s in a.seeds]
    return [(None, s) for s in a.seeds]


def run(a):
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    nets = nets_of(a)
    seeds, K = [s for _, s in nets], len(nets)
    torch.manual_seed(a.seeds[0])
    rng = np.random.default_rng(a.seeds[0])
    agent = Twin(K, a, dev, seeds) if a.twin != "off" else Agent(K, a, dev, seeds)
    shared = [g for _ in range(a.cycles) for g in a.games]
    sched = [[g] if g else shared for g, _ in nets]        # per network: the game of each visit
    n_visits = len(sched[0])
    N = n_visits * a.visit_steps
    # observations are binary: store them as uint8 (4x less memory than float)
    buf = {k: torch.zeros((K, a.buffer) + s, device=dev, dtype=torch.uint8 if s else torch.float32)
           for k, s in dict(o=(C, 10, 10), r=(), o2=(C, 10, 10), d=()).items()}
    buf["a"] = torch.zeros((K, a.buffer), dtype=torch.long, device=dev)
    ar = agent.ar
    envs, cur, ep_ret = None, None, np.zeros(K)
    episodes = [[] for _ in nets]                          # (step, visit, game, return)
    dead, t0, size, ptr = [[] for _ in nets], time.time(), 0, 0
    for t in range(N):
        v = t // a.visit_steps
        if t % a.visit_steps == 0:                         # (switch) game
            envs = [Environment(sched[k][v], sticky_action_prob=0.1) for k in range(K)]
            for e in envs:
                e.seed(int(rng.integers(1 << 30)))
                e.reset()
            cur = np.stack([obs(e) for e in envs])
            ep_ret[:] = 0
            if a.verbose:
                print(f"step {t:8d}  visit {v + 1}: {', '.join(sorted({sc[v] for sc in sched}))}", flush=True)
        eps = max(a.eps_end, 1.0 - (1.0 - a.eps_end) * (t % a.visit_steps) / a.eps_steps)
        act = agent.act(torch.as_tensor(cur, device=dev), eps).cpu().numpy()
        nxt, rew, done = np.zeros_like(cur), np.zeros(K), np.zeros(K)
        for k, e in enumerate(envs):
            r, d = e.act(int(act[k]))
            rew[k], done[k] = r, float(d)
            nxt[k] = obs(e)
            ep_ret[k] += r
            if d:
                episodes[k].append((t, v, sched[k][v], float(ep_ret[k])))
                ep_ret[k] = 0
                e.reset()
        for key, val in dict(o=cur, r=rew, o2=nxt, d=done).items():
            buf[key][:, ptr] = torch.as_tensor(val, dtype=buf[key].dtype, device=dev)
        buf["a"][:, ptr] = torch.as_tensor(act, device=dev)
        ptr = (ptr + 1) % a.buffer
        size = min(size + 1, a.buffer)
        cur = np.stack([obs(e) if done[k] else nxt[k] for k, e in enumerate(envs)])
        if t >= a.start_steps:
            for _ in range(a.replay_ratio):
                idx = torch.randint(0, size, (K, a.batch), device=dev, generator=agent.g)
                agent.update_idx(buf, idx)
                if a.method == "redo" and agent.updates % a.redo_every == 0:
                    idx = torch.randint(0, size, (K, 256), device=dev, generator=agent.g)
                    agent.redo(buf["o"][ar, idx].float())
                if a.method == "reset" and agent.updates % a.reset_every == 0:
                    agent.full_reset()
                if a.method == "full2" and a.full_reset_every > 0 and agent.updates % a.full_reset_every == 0:
                    agent.full2_full_reset()
                if a.method == "full2" and a.layer_reset > 0:
                    agent.maybe_layer_reset(buf, size, ptr)
            if a.twin != "off":
                agent.on_step(buf, size, ptr, t, episodes)
        if (t + 1) % a.log_every == 0:
            idx = torch.randint(0, size, (K, 512), device=dev, generator=agent.g)
            df = agent.dead_fraction(buf["o"][ar, idx].float())
            for k in range(K):
                dead[k].append(df[k])
            if a.verbose:
                recent = [np.mean([x[3] for x in ep if x[0] > t - a.log_every] or [np.nan]) for ep in episodes]
                print(f"step {t + 1:8d}  return " + " ".join(f"{x:6.1f}" for x in recent) +
                      f"  dead {np.mean(df) * 100:4.1f}%  {(t + 1) / (time.time() - t0):.0f} steps/s"
                      f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    mins = (time.time() - t0) / 60
    out = []
    for k, (game, s) in enumerate(nets):
        scores = []
        for v in range(n_visits):
            lo = v * a.visit_steps + int(0.75 * a.visit_steps)
            ep = [x[3] for x in episodes[k] if x[1] == v and x[0] >= lo]
            if not ep:                                      # long episodes (Freeway): last 3 finished in the visit
                ep = [x[3] for x in episodes[k] if x[1] == v][-3:]
            scores.append(float(np.mean(ep)) if ep else float("nan"))
        out.append(dict(method=a.method, seed=s, game=game, games=[game] if game else a.games, cycles=a.cycles,
                        visit_steps=a.visit_steps, schedule=sched[k], scores=scores, episodes=episodes[k],
                        dead=dead[k], density=a.density if agent.rew else 1.0, width=a.width, lr=a.lr,
                        zeta=a.zeta, grow_init=a.grow_init, update_every=a.update_every,
                        redo_tau=a.redo_tau, redo_every=a.redo_every, snp_wd=a.snp_wd, snp_noise=a.snp_noise,
                        redo_resets=agent.resets, full_resets=agent.full_resets, unit_resets=getattr(agent, "total_unit_resets", lambda: agent.unit_resets)(),
                        full_wd=a.full_wd, unit_reset_rate=a.unit_reset_rate, l2init=a.l2init, replay_ratio=a.replay_ratio,
                        reset_every=a.reset_every, conv_reset=a.conv_reset, anchor=a.anchor, anchor_l2=a.anchor_l2,
                        adaptive=a.adaptive, full_reset_every=a.full_reset_every, layer_reset=a.layer_reset, trigger=a.trigger,
                        probe_every=a.probe_every, probe_steps=a.probe_steps, probe_holdout=a.probe_holdout,
                        probe_margin=a.probe_margin, layer_reset_every=a.layer_reset_every, td_margin=a.td_margin,
                        anchor_relocate=a.anchor_relocate, layer_swaps=getattr(agent, "layer_swaps", 0),
                        layer_log=getattr(agent, "lr_log", None), dormant_tau=a.dormant_tau, adaptive_ref=a.adaptive_ref,
                        conv_resets=getattr(agent, "conv_resets", 0), adapt_log=getattr(agent, "f2_log", None),
                        rewire_log=agent.rew.log if agent.rew else None, twin=a.twin, twin_refresh=a.twin_refresh,
                        twin_margin=a.twin_margin, twin_check=a.twin_check, twin_crit=a.twin_crit, reset_part=a.reset_part,
                        twin_swaps=getattr(agent, "swaps", 0), twin_auditions=[getattr(agent, "aud_pass", 0),
                        getattr(agent, "aud_fail", 0)], twin_refreshes=getattr(agent, "refreshes", 0),
                        twin_log=[x for x in getattr(agent, "log", []) if x[1] == k],
                        stacked_with=nets, cuda_graph=agent.graph is not None, minutes=mins, device=str(dev)))
    return out


def check_graph(a):
    """Same updates with and without a CUDA graph from identical states and batches; compares parameters."""
    if not torch.cuda.is_available():
        print("no GPU: CUDA graphs are not used on this machine, nothing to check")
        return
    dev = torch.device("cuda")
    K = len(nets_of(a))
    seeds = [s for _, s in nets_of(a)]
    gen = torch.Generator().manual_seed(0)
    buf = {"o": (torch.rand(K, 5000, C, 10, 10, generator=gen) < 0.1).to(torch.uint8),
           "o2": (torch.rand(K, 5000, C, 10, 10, generator=gen) < 0.1).to(torch.uint8),
           "r": torch.randint(0, 2, (K, 5000), generator=gen).float(), "d": (torch.rand(K, 5000, generator=gen) < 0.05).float(),
           "a": torch.randint(0, A, (K, 5000), generator=gen)}
    buf = {k: v.to(dev) for k, v in buf.items()}
    idxs = [torch.randint(0, 5000, (K, a.batch), generator=gen).to(dev) for _ in range(a.check_updates)]
    if a.method == "snp":
        a.snp_noise = 0.0
        print("(shrink-and-perturb: noise set to 0 for this check; graph and normal runs draw different random numbers)")
    res = {}
    for graph in (False, True):
        a.no_graph = not graph
        agent = Agent(K, a, dev, seeds)
        torch.cuda.synchronize()
        t0 = time.time()
        for i, idx in enumerate(idxs):
            agent.update_idx(buf, idx)
            if a.method == "reset" and (i + 1) % max(1, a.check_updates // 3) == 0:
                agent.full_reset()                          # resets in the middle must not break the graph
        torch.cuda.synchronize()
        res[graph] = (agent, (time.time() - t0) / len(idxs) * 1000)
    diff = max((p1 - p2).abs().max().item() for p1, p2 in zip(res[False][0].q.parameters(), res[True][0].q.parameters()))
    scale = max(p.abs().max().item() for p in res[False][0].q.parameters())
    print(f"{K} networks, {a.check_updates} updates ({a.method}): largest parameter difference {diff:.2e} "
          f"(largest parameter {scale:.2f}); graph used: {res[True][0].graph is not None}")
    print(f"time per update: without graph {res[False][1]:.2f} ms, with graph {res[True][1]:.2f} ms "
          f"({res[False][1] / res[True][1]:.1f}x faster)")
    print("OK: graph and normal updates agree" if diff < 1e-3 * max(scale, 1) else
          "MISMATCH: run with --no_graph and report this output")


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["dqn", "redo", "snp", "static", "flow", "reset", "full", "cbp", "l2init",
                                        "full2"],
                   required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--games", nargs="+", default=GAMES)
    p.add_argument("--cycles", type=int, default=4)
    p.add_argument("--visit_steps", type=int, default=100_000)
    p.add_argument("--buffer", type=int, default=100_000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--start_steps", type=int, default=5000)
    p.add_argument("--target_every", type=int, default=1000)
    p.add_argument("--eps_steps", type=int, default=25_000, help="per visit: epsilon 1.0 -> eps_end")
    p.add_argument("--eps_end", type=float, default=0.05)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--density", type=float, default=0.25)
    p.add_argument("--zeta", type=float, default=0.1)
    p.add_argument("--grow_init", type=float, default=0.25)
    p.add_argument("--update_every", type=int, default=1000)
    p.add_argument("--maturity", type=int, default=2000)
    p.add_argument("--cbp_loop", action="store_true", help="dense unit replacement with the original per-unit loop")
    p.add_argument("--flow_signal", default="td")
    p.add_argument("--redo_tau", type=float, default=0.025)
    p.add_argument("--redo_every", type=int, default=1000)
    p.add_argument("--snp_wd", type=float, default=1e-3)
    p.add_argument("--snp_noise", type=float, default=1e-5)
    p.add_argument("--replay_ratio", type=int, default=1, help="gradient updates per environment step")
    p.add_argument("--full_wd", type=float, default=0.01, help="full: AdamW weight decay (L2)")
    p.add_argument("--l2init", type=float, default=1e-3, help="l2init: pull toward the initial weights")
    p.add_argument("--unit_reset_rate", type=float, default=1.6e-5, help="full: fraction of units reset per update")
    p.add_argument("--decay", type=float, default=0.99, help="full: utility running-average decay")
    p.add_argument("--conv_reset", type=int, default=1, help="full2: unit resets also on the conv channels")
    p.add_argument("--anchor", type=int, default=1, help="full2: L2 toward start values instead of toward zero")
    p.add_argument("--anchor_l2", type=float, default=1e-4, help="full2: strength of the pull toward start values")
    p.add_argument("--twin", default="off", choices=["off", "gated", "schedule"],
                   help="two agents, one acting and one training in the background (see the Twin class)")
    p.add_argument("--twin_refresh", type=int, default=200_000, help="--twin: candidate re-initialized / swapped after")
    p.add_argument("--twin_margin", type=float, default=0.0, help="--twin gated: screen margin")
    p.add_argument("--twin_check", type=int, default=10_000, help="--twin: updates between checks")
    p.add_argument("--twin_crit", default="mc", choices=["mc", "td"], help="--twin gated: screen criterion")
    p.add_argument("--twin_holdout", type=int, default=5_000, help="--twin gated: newest transitions compared")
    p.add_argument("--twin_min", type=int, default=1_000, help="--twin gated: minimum transitions in finished episodes")
    p.add_argument("--audition_episodes", type=int, default=5)
    p.add_argument("--audition_steps", type=int, default=5_000)
    p.add_argument("--reset_part", default="all", choices=["all", "conv", "mlp"],
                   help="reset, and full2 --full_reset_every: which part the periodic reset re-initializes")
    p.add_argument("--layer_reset", type=int, default=0,
                   help="full2: number of later layers replaced when triggered (1 output, 2 + hidden 2, 3 + hidden 1; 0 off)")
    p.add_argument("--trigger", default="probe", choices=["probe", "schedule", "tderr"],
                   help="full2 --layer_reset: when to replace (probe test, fixed schedule, TD-error spike)")
    p.add_argument("--probe_every", type=int, default=10_000, help="updates between probe / TD-error checks")
    p.add_argument("--probe_steps", type=int, default=2_000, help="updates of background training of the fresh copy")
    p.add_argument("--probe_holdout", type=int, default=1_000, help="newest transitions held out to compare losses")
    p.add_argument("--probe_margin", type=float, default=0.1,
                   help="swap when fresh loss < (1 - margin) x current loss on the newest transitions")
    p.add_argument("--layer_reset_every", type=int, default=200_000, help="--trigger schedule: updates between swaps")
    p.add_argument("--td_margin", type=float, default=1.0,
                   help="--trigger tderr: fire when the window TD loss exceeds (1 + margin) x its running mean")
    p.add_argument("--anchor_relocate", type=int, default=1,
                   help="full2 --layer_reset: move the anchors of swapped layers to their new start values")
    p.add_argument("--full_reset_every", type=int, default=0,
                   help="full2: updates between periodic full resets of the whole network (0 = none)")
    p.add_argument("--adaptive", type=int, default=1, help="full2: rates follow the dormant-unit fraction")
    p.add_argument("--dormant_tau", type=float, default=0.025, help="full2: dormant threshold (ReDo's default)")
    p.add_argument("--adaptive_ref", type=float, default=0.1, help="full2: dormant fraction at which rates = tuned rates")
    p.add_argument("--reset_every", type=int, default=200_000, help="reset: updates between full resets")
    p.add_argument("--log_every", type=int, default=10_000)
    p.add_argument("--stack_games", action="store_true", help="each (game, seed) pair its own network, one process")
    p.add_argument("--no_graph", action="store_true", help="do not use CUDA graphs")
    p.add_argument("--check_graph", action="store_true", help="self-test of the CUDA-graph update, then exit")
    p.add_argument("--check_updates", type=int, default=300)
    p.add_argument("--out_dir", default="minatar")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse()
    if a.check_graph:
        check_graph(a)
        raise SystemExit
    for r in run(a):
        d = a.out_dir.replace("{game}", r["game"]) if r["game"] else a.out_dir
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{a.method}_seed{r['seed']}.json")
        with open(p + ".tmp", "w") as f:
            json.dump(r, f)
        os.replace(p + ".tmp", p)
        print(json.dumps({"method": r["method"], "game": r["game"], "seed": r["seed"], "minutes": round(r["minutes"], 1),
                          "scores": [round(x, 1) for x in r["scores"]]}))

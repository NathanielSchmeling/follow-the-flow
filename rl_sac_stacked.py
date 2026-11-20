"""
Same algorithm as rl_sac.py, but several seeds train in ONE process: every seed's networks are
stacked along a leading dimension and run with batched matrix multiplies, so each GPU call does
the work of all seeds at once. Each seed still has its own networks, optimizer state, replay buffer,
environment and temperature; losses are summed over seeds, so each seed's gradient is exactly
what it would be on its own (checked by test_stacked.py). Only the speed changes, and the order
of random draws (results are statistically equivalent, not number-for-number identical).

  python rl_sac_stacked.py --method flow --seeds 0 1 2 --out_dir rl_pilot --verbose
Writes one JSON per seed (<out_dir>/<method>_seed<N>.json), in rl_sac.py's format.
"""
import argparse, copy, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym


class SMLP(nn.Module):
    """E independent ReLU MLPs stacked: weights [E, out, in]. Hidden layers can be masked."""

    def __init__(self, E, n_in, n_out, width, depth, density=1.0, gens=None, layernorm=False):
        super().__init__()
        self.layernorm = layernorm
        self.ln_g, self.ln_b = nn.ParameterList(), nn.ParameterList()   # per-network LayerNorm affine
        sizes = [n_in] + [width] * depth + [n_out]
        self.E, self.density, self.n_hidden = E, density, depth
        self.W, self.b = nn.ParameterList(), nn.ParameterList()
        for l, (i, o) in enumerate(zip(sizes[:-1], sizes[1:])):
            bound = 1 / math.sqrt(i)                          # nn.Linear's default init
            W = torch.stack([(torch.rand(o, i, generator=g) * 2 - 1) * bound for g in gens])
            b = torch.stack([(torch.rand(o, generator=g) * 2 - 1) * bound for g in gens])
            if density < 1.0 and l < depth:
                m = torch.stack([torch.rand(o, i, generator=g) < density for g in gens])
                W = W * m / math.sqrt(density)
                self.register_buffer(f"mask{l}", m)
            self.W.append(nn.Parameter(W))
            self.b.append(nn.Parameter(b))
            if layernorm and l < depth:
                self.ln_g.append(nn.Parameter(torch.ones(E, o)))
                self.ln_b.append(nn.Parameter(torch.zeros(E, o)))
        self.track = False
        self.inputs, self.pre = [], []

    def mask(self, l):
        return getattr(self, f"mask{l}")

    def forward(self, x, acts=None):                         # x: [E, B, n_in]
        self.inputs, self.pre = [], []
        for l in range(len(self.W)):
            if l < self.n_hidden and self.track:
                self.inputs.append(x.detach())
            z = torch.baddbmm(self.b[l].unsqueeze(1), x, self.W[l].transpose(1, 2))
            if l < self.n_hidden:
                if self.track and z.requires_grad:
                    z.retain_grad()                          # flow uses the gradient at the layer's output
                    self.pre.append(z)
                h = z
                if self.layernorm:
                    h = F.layer_norm(z, z.shape[-1:]) * self.ln_g[l].unsqueeze(1) + self.ln_b[l].unsqueeze(1)
                x = F.relu(h)
                if acts is not None:
                    acts.append(x)
            else:
                x = z
        return x


def squash(mu, log_std, deterministic):
    log_std = log_std.clamp(-5, 2)
    std = log_std.exp()
    u = mu if deterministic else mu + std * torch.randn_like(mu)
    a = torch.tanh(u)
    logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
    logp = logp - (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)
    return a, logp


class Rewirer:
    """rl_sac.Rewirer for stacked critics: each of the 2K networks rewires on its own."""

    def __init__(self, critic, opt, a, dev, gen):
        self.net, self.opt, self.a, self.dev, self.g = critic, opt, a, dev, gen
        L = critic.n_hidden
        self.age = [torch.full(critic.W[l].shape, 10 ** 9, device=dev) for l in range(L)]
        self.asum = [torch.zeros(critic.E, critic.W[l].shape[2], device=dev) for l in range(L)]
        self.dsum = [torch.zeros(critic.E, critic.W[l].shape[1], device=dev) for l in range(L)]
        self.dsum_actor = [torch.zeros(critic.E, critic.W[l].shape[1], device=dev) for l in range(L)]
        self.nwin, self.updates = 0, 0
        self.log = {"pruned": 0, "grown": 0}
        self.zeta_scale = None     # optional per-network multiplier of zeta (minatar_dqn.py full2 --adaptive)
        self.anchor = None         # optional per-layer anchor tensors: set to each regrown weight's start value

    def after_backward(self):
        for l in range(self.net.n_hidden):
            self.net.W[l].grad.mul_(self.net.mask(l))
            if self.a.method == "flow":
                self.asum[l] += self.net.inputs[l].abs().mean(1)
                self.dsum[l] += self.net.pre[l].grad.abs().mean(1)
        self.nwin += 1

    def after_actor_backward(self):
        """--flow_signal both: also credit connections for what they deliver to the actor
        (the gradient of the actor's loss flowing back through the critic)."""
        for l in range(self.net.n_hidden):
            self.asum[l] += self.net.inputs[l].abs().mean(1)
            self.dsum_actor[l] += self.net.pre[l].grad.abs().mean(1)

    @torch.no_grad()
    def after_step(self):
        for l in range(self.net.n_hidden):
            self.net.W[l].mul_(self.net.mask(l))
            self.age[l] += 1
        self.updates += 1
        if self.a.method in ("flow", "set") and self.updates % self.a.update_every == 0:
            self.rewire()

    @torch.no_grad()
    def rewire(self):
        a, net = self.a, self.net
        for l in range(net.n_hidden):
            Wl, Ml = net.W[l], net.mask(l)
            st = self.opt.state.get(Wl, {})
            for e in range(net.E):
                W, M, age = Wl[e], Ml[e], self.age[l][e]
                if a.method == "flow":
                    d = self.dsum[l][e] / (self.dsum[l][e].mean() + 1e-12)
                    if a.flow_signal == "both":     # the two signals have different scales: normalize, then add
                        d = d + self.dsum_actor[l][e] / (self.dsum_actor[l][e].mean() + 1e-12)
                    s = d[:, None] * W.abs() * self.asum[l][e][None, :]
                else:
                    s = W.abs()
                fM, fW, fA, fs = M.view(-1), W.view(-1), age.view(-1), s.reshape(-1)
                active = fM.nonzero().squeeze(1)
                mature = active[fA[active] >= a.maturity]
                zeta = a.zeta if self.zeta_scale is None else a.zeta * self.zeta_scale[e]
                n = min(int(zeta * active.numel()), mature.numel())
                if n == 0:
                    continue
                kill = mature[torch.topk(fs[mature], n, largest=False).indices]
                fM[kill] = False
                fW[kill] = 0.0
                inactive = (~fM).nonzero().squeeze(1)
                inactive = inactive[~torch.isin(inactive, kill)]
                grow = inactive[torch.randperm(inactive.numel(), generator=self.g, device=self.dev)[:n]]
                fM[grow] = True
                bnd = a.grow_init / math.sqrt(W.shape[1]) / math.sqrt(net.density)
                fW[grow] = (torch.rand(grow.numel(), generator=self.g, device=self.dev) * 2 - 1) * bnd
                fA[grow] = 0
                if self.anchor is not None:
                    self.anchor[l][e].view(-1)[grow] = fW[grow]
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in st:
                        v = st[key][e].view(-1)
                        v[kill] = 0.0
                        v[grow] = 0.0
                self.log["pruned"] += n
                self.log["grown"] += n
            self.asum[l].zero_()
            self.dsum[l].zero_()
            self.dsum_actor[l].zero_()
        self.nwin = 0


class Agent:
    def __init__(self, K, obs, act, a, dev, seeds):
        self.K, self.obs, self.act, self.a, self.dev, self.seeds = K, obs, act, a, dev, seeds
        self.fused = dev.type == "cuda"
        self.log_alpha = torch.zeros(K, device=dev, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=a.lr, fused=self.fused)
        self.target_ent = -act
        self.gen = torch.Generator(device=dev).manual_seed(seeds[0] * 7919 + 17)
        self.builds = 0
        self.build()

    def build(self):
        a, K, dev = self.a, self.K, self.dev
        dens = a.density if a.method in ("flow", "set", "static") else 1.0
        cg = lambda s, j: torch.Generator().manual_seed(s * 1_000_003 + 101 * self.builds + j)
        self.actor = SMLP(K, self.obs, 2 * self.act, a.width, 2, 1.0, [cg(s, 0) for s in self.seeds]).to(dev)
        self.critic = SMLP(2 * K, self.obs + self.act, 1, a.width, 2, dens,
                           [cg(s, 1) for s in self.seeds] + [cg(s, 2) for s in self.seeds], layernorm=a.layernorm).to(dev)
        self.critic_t = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=a.lr, fused=self.fused)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=a.lr, weight_decay=a.critic_wd, fused=self.fused)
        self.rew = Rewirer(self.critic, self.critic_opt, a, dev, self.gen) if dens < 1.0 else None
        self.critic.track = a.method == "flow"
        self.builds += 1

    def pi(self, o, deterministic=False):
        mu, log_std = self.actor(o).chunk(2, -1)
        return squash(mu, log_std, deterministic)

    def q(self, net, o, act):
        x = torch.cat([o, act], -1)
        out = net(torch.cat([x, x], 0)).squeeze(-1)           # [2K, B]: first K = Q1, last K = Q2
        return out[:self.K], out[self.K:]

    def update(self, o, act, r, o2, d):
        a = self.a
        alpha = self.log_alpha.exp().detach()[:, None]
        with torch.no_grad():
            a2, logp2 = self.pi(o2)
            t1, t2 = self.q(self.critic_t, o2, a2)
            y = r + a.gamma * (1 - d) * (torch.min(t1, t2) - alpha * logp2)
        q1, q2 = self.q(self.critic, o, act)
        lc = ((q1 - y) ** 2).mean(1).sum() + ((q2 - y) ** 2).mean(1).sum()   # per-seed means, summed
        self.critic_opt.zero_grad(set_to_none=True)
        lc.backward()
        if self.rew:
            self.rew.after_backward()
        self.critic_opt.step()
        if self.rew:
            self.rew.after_step()
        actor_flow = a.method == "flow" and a.flow_signal == "both"
        self.critic.track = actor_flow
        self.critic.requires_grad_(False)
        pa, logp = self.pi(o)
        p1, p2 = self.q(self.critic, o, pa)
        la = (alpha * logp - torch.min(p1, p2)).mean(1).sum()
        self.actor_opt.zero_grad(set_to_none=True)
        la.backward()
        if actor_flow and self.rew:
            self.rew.after_actor_backward()
        self.actor_opt.step()
        self.critic.requires_grad_(True)
        self.critic.track = a.method == "flow"
        lal = -(self.log_alpha[:, None] * (logp.detach() + self.target_ent)).mean(1).sum()
        self.alpha_opt.zero_grad(set_to_none=True)
        lal.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            tp, op = list(self.critic_t.parameters()), list(self.critic.parameters())
            torch._foreach_mul_(tp, 1 - a.tau)
            torch._foreach_add_(tp, op, alpha=a.tau)

    @torch.no_grad()
    def dead_fraction(self, o, act):
        """Per seed: fraction of critic hidden units (both Q networks) silent on a batch."""
        x = torch.cat([o, act], -1)
        acts, track = [], self.critic.track
        self.critic.track = False
        self.critic(torch.cat([x, x], 0), acts)
        self.critic.track = track
        f = torch.stack([(h.sum(1) == 0).float().mean(1) for h in acts]).mean(0)   # [2K]
        return ((f[:self.K] + f[self.K:]) / 2).tolist()


def set_friction(envs, defaults, factor):
    """Scale every geom's sliding friction to `factor` x its default (like the Slippery Ant task)."""
    for e, d in zip(envs, defaults):
        e.unwrapped.model.geom_friction[:, 0] = d * factor


def evaluate(envs, agent, episodes, seed, dev):
    """All seeds' evaluation episodes in lockstep, each seed with its own policy."""
    K = len(envs)
    rets = np.zeros((K, episodes))
    for ep in range(episodes):
        obs = np.stack([e.reset(seed=seed + ep)[0] for e in envs])
        done, ret = np.zeros(K, bool), np.zeros(K)
        while not done.all():
            with torch.no_grad():
                act = agent.pi(torch.as_tensor(obs, dtype=torch.float32, device=dev)[:, None], True)[0][:, 0].cpu().numpy()
            for k, e in enumerate(envs):
                if not done[k]:
                    o, r, term, trunc, _ = e.step(act[k])
                    obs[k], ret[k] = o, ret[k] + r
                    done[k] = term or trunc
        rets[:, ep] = ret
    return rets.mean(1).tolist()


def run(a):
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    seeds, K = a.seeds, len(a.seeds)
    torch.manual_seed(seeds[0])
    np.random.seed(seeds[0])
    envs = [gym.make(a.env) for _ in seeds]
    eval_envs = [gym.make(a.env) for _ in seeds]
    for e, s in zip(envs, seeds):
        e.action_space.seed(s)
    obs_dim, act_dim = envs[0].observation_space.shape[0], envs[0].action_space.shape[0]
    agent = Agent(K, obs_dim, act_dim, a, dev, seeds)
    N = a.steps
    if a.frictions:                                          # changing world: one segment per friction
        N = len(a.frictions) * a.change_every
        fr_def = [e.unwrapped.model.geom_friction[:, 0].copy() for e in envs]
        fr_def_eval = [e.unwrapped.model.geom_friction[:, 0].copy() for e in eval_envs]
    B = {k: torch.zeros((K, N) + s, device=dev) for k, s in
         dict(o=(obs_dim,), a=(act_dim,), r=(), o2=(obs_dim,), d=()).items()}
    obs = np.stack([e.reset(seed=s)[0] for e, s in zip(envs, seeds)])
    ar = torch.arange(K, device=dev)[:, None]
    evals, dead, dens = [[] for _ in seeds], [[] for _ in seeds], [[] for _ in seeds]
    t0, n_upd = time.time(), 0
    for t in range(N):
        if a.frictions and t % a.change_every == 0:
            f = a.frictions[t // a.change_every]
            set_friction(envs, fr_def, f)
            set_friction(eval_envs, fr_def_eval, f)
            if a.verbose:
                print(f"step {t:7d}  friction x{f:g}", flush=True)
        if t < a.start_steps:
            act = np.stack([e.action_space.sample() for e in envs])
        else:
            with torch.no_grad():
                act = agent.pi(torch.as_tensor(obs, dtype=torch.float32, device=dev)[:, None])[0][:, 0].cpu().numpy()
        true_next, carry, rew, term = np.zeros_like(obs), np.zeros_like(obs), np.zeros(K), np.zeros(K)
        for k, e in enumerate(envs):
            o2, r, te, tr, _ = e.step(act[k])
            true_next[k], rew[k], term[k] = o2, r, float(te)
            carry[k] = e.reset()[0] if (te or tr) else o2
        for key, v in dict(o=obs, a=act, r=rew, o2=true_next, d=term).items():
            B[key][:, t] = torch.as_tensor(v, dtype=torch.float32, device=dev)
        obs = carry
        if t >= a.start_steps:
            for _ in range(a.replay_ratio):
                idx = torch.randint(0, t + 1, (K, a.batch), device=dev, generator=agent.gen)
                agent.update(B["o"][ar, idx], B["a"][ar, idx], B["r"][ar, idx], B["o2"][ar, idx], B["d"][ar, idx])
                n_upd += 1
                if a.method == "reset" and n_upd % a.reset_every == 0:
                    agent.build()
        if (t + 1) % a.eval_every == 0:
            ev = evaluate(eval_envs, agent, a.eval_episodes, 10_000 + t, dev)
            idx = torch.randint(0, t + 1, (K, 1024), device=dev, generator=agent.gen)
            df = agent.dead_fraction(B["o"][ar, idx], B["a"][ar, idx])
            for k in range(K):
                evals[k].append(ev[k])
                dead[k].append(df[k])
                if agent.rew:
                    dens[k].append(float(np.mean([agent.critic.mask(l)[k].float().mean().item()
                                                  for l in range(agent.critic.n_hidden)])))
            if a.verbose:
                print(f"step {t + 1:7d}  return " + " ".join(f"{x:7.1f}" for x in ev) +
                      f"  dead {np.mean(df) * 100:4.1f}%  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    mins = (time.time() - t0) / 60
    out = []
    for k, s in enumerate(seeds):
        out.append(dict(method=a.method, env=a.env, seed=s, steps=N, replay_ratio=a.replay_ratio,
                        width=a.width, density=a.density if agent.rew else 1.0, critic_wd=a.critic_wd,
                        layernorm=a.layernorm, flow_signal=a.flow_signal,
                        frictions=a.frictions, change_every=a.change_every,
                        zeta=a.zeta, grow_init=a.grow_init, update_every=a.update_every, maturity=a.maturity,
                        reset_every=a.reset_every, eval_every=a.eval_every, returns=evals[k], dead=dead[k],
                        dens=dens[k], rewire_log=agent.rew.log if agent.rew else None, stacked_with=seeds,
                        minutes=mins, device=str(dev)))
    return out


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["sac", "reset", "flow", "set", "static"], required=True)
    p.add_argument("--env", default="Hopper-v5")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--replay_ratio", type=int, default=8)
    p.add_argument("--start_steps", type=int, default=5000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--critic_wd", type=float, default=0.0, help="AdamW weight decay on the critic")
    p.add_argument("--layernorm", action="store_true", help="LayerNorm after each critic hidden layer")
    p.add_argument("--flow_signal", choices=["td", "both"], default="td",
                   help="flow's output gradient: critic loss only, or critic loss + what the critic delivers to the actor")
    p.add_argument("--frictions", type=float, nargs="*", default=None,
                   help="changing world: friction multipliers, one segment each (overrides --steps)")
    p.add_argument("--change_every", type=int, default=80_000, help="environment steps per friction segment")
    p.add_argument("--reset_every", type=int, default=320_000)
    p.add_argument("--density", type=float, default=0.25)
    p.add_argument("--zeta", type=float, default=0.1)
    p.add_argument("--grow_init", type=float, default=0.25)
    p.add_argument("--update_every", type=int, default=1000)
    p.add_argument("--maturity", type=int, default=2000)
    p.add_argument("--eval_every", type=int, default=5000)
    p.add_argument("--eval_episodes", type=int, default=5)
    p.add_argument("--out_dir", default="rl_runs")
    p.add_argument("--tag", default="", help="suffix for output file names")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse()
    os.makedirs(a.out_dir, exist_ok=True)
    for r in run(a):
        p = os.path.join(a.out_dir, f"{a.method}{a.tag}_seed{r['seed']}.json")
        with open(p + ".tmp", "w") as f:
            json.dump(r, f)
        os.replace(p + ".tmp", p)
        k = max(1, len(r["returns"]) // 10)
        print(json.dumps({"method": r["method"], "seed": r["seed"], "minutes": round(r["minutes"], 1),
                          "final_return": round(float(np.mean(r["returns"][-k:])), 1)}))

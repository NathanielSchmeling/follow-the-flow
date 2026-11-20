"""
Soft actor-critic with a high replay ratio, where agents are known to lose plasticity,
and with the critic optionally trained as a flow-rewired sparse network.

Methods (--method):
  sac     plain SAC (dense actor and critic)
  reset   SAC with periodic full resets of actor, critic and their optimizers
          (the standard fix for plasticity loss at high replay ratios; the replay buffer is kept)
  flow    SAC whose critic hidden layers are sparse and rewired by flow:
          every --update_every updates, the --zeta fraction of mature connections with the lowest
          mean|input| x |w| x mean|output gradient| are removed and as many are regrown at random,
          starting at --grow_init x the initial weight range (same rule as plasticity_expr.py)
  set     same, pruning by |w| (SET with random starts)
  static  sparse critic with a fixed random mask
The actor stays dense in all methods (prior work found dynamic sparsity destabilizes the actor).

  python rl_sac.py --method flow --env Hopper-v5 --seed 0 --out run.json
Writes evaluation returns, dead-unit fraction of the critic, and the settings to one JSON file.
"""
import argparse, copy, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym


def device(cpu):
    return torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")


# ------------------------------------------------------------------------------- networks
class MLP(nn.Module):
    """ReLU MLP; hidden layers can be masked (sparse). Keeps inputs/pre-activations for flow."""

    def __init__(self, n_in, n_out, width, depth, density=1.0, gen=None):
        super().__init__()
        sizes = [n_in] + [width] * depth
        self.lins = nn.ModuleList([nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])] + [nn.Linear(width, n_out)])
        self.density = density
        self.masks = []
        if density < 1.0:
            for fc in self.lins[:-1]:
                m = torch.rand(fc.weight.shape, generator=gen) < density
                with torch.no_grad():
                    fc.weight.mul_(m).div_(math.sqrt(density))
                self.register_buffer(f"mask{len(self.masks)}", m)
                self.masks.append(f"mask{len(self.masks)}")
        self.track = False
        self.inputs, self.pre = [], []

    def mask(self, l):
        return getattr(self, self.masks[l])

    def forward(self, x):
        self.inputs, self.pre = [], []
        for l, fc in enumerate(self.lins):
            if l < len(self.lins) - 1:
                if self.track:
                    self.inputs.append(x.detach())
                z = fc(x)
                if self.track and z.requires_grad:
                    z.retain_grad()
                    self.pre.append(z)
                x = F.relu(z)
            else:
                x = fc(x)
        return x


class Actor(nn.Module):
    def __init__(self, obs, act, width):
        super().__init__()
        self.net = MLP(obs, 2 * act, width, 2)

    def forward(self, o, deterministic=False):
        mu, log_std = self.net(o).chunk(2, -1)
        log_std = log_std.clamp(-5, 2)
        std = log_std.exp()
        u = mu if deterministic else mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        logp -= (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return a, logp


class Critic(nn.Module):
    def __init__(self, obs, act, width, density, gen):
        super().__init__()
        self.q1 = MLP(obs + act, 1, width, 2, density, gen)
        self.q2 = MLP(obs + act, 1, width, 2, density, gen)

    def forward(self, o, a):
        x = torch.cat([o, a], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


# ------------------------------------------------------------------------------- rewiring
class Rewirer:
    """Prune-and-regrow for the critic's sparse hidden layers (fixed connection budget)."""

    def __init__(self, critic, opt, a, dev, gen):
        self.nets = [critic.q1, critic.q2]
        self.opt, self.a, self.dev, self.g = opt, a, dev, gen
        self.age, self.asum, self.dsum = {}, {}, {}
        for k, net in enumerate(self.nets):
            for l in range(len(net.masks)):
                W = net.lins[l].weight
                self.age[k, l] = torch.full(W.shape, 10 ** 9, device=dev)
                self.asum[k, l] = torch.zeros(W.shape[1], device=dev)
                self.dsum[k, l] = torch.zeros(W.shape[0], device=dev)
        self.nwin, self.updates = 0, 0
        self.log = {"pruned": 0, "grown": 0}

    def after_backward(self):
        """Mask gradients and accumulate flow statistics (call after critic loss.backward())."""
        for k, net in enumerate(self.nets):
            for l in range(len(net.masks)):
                net.lins[l].weight.grad.mul_(net.mask(l))
                if self.a.method == "flow":
                    self.asum[k, l] += net.inputs[l].abs().mean(0)
                    self.dsum[k, l] += net.pre[l].grad.abs().mean(0)
        self.nwin += 1

    @torch.no_grad()
    def after_step(self):
        for k, net in enumerate(self.nets):
            for l in range(len(net.masks)):
                net.lins[l].weight.mul_(net.mask(l))
                self.age[k, l] += 1
        self.updates += 1
        if self.a.method in ("flow", "set") and self.updates % self.a.update_every == 0:
            self.rewire()

    @torch.no_grad()
    def rewire(self):
        a = self.a
        for k, net in enumerate(self.nets):
            for l in range(len(net.masks)):
                fc, M = net.lins[l], net.mask(l)
                W = fc.weight
                if a.method == "flow":
                    s = (self.dsum[k, l][:, None] * W.abs() * self.asum[k, l][None, :]) / max(self.nwin, 1)
                else:
                    s = W.abs()
                fM, fW, fA, fs = M.view(-1), W.view(-1), self.age[k, l].view(-1), s.reshape(-1)
                active = fM.nonzero().squeeze(1)
                mature = active[fA[active] >= a.maturity]
                n = min(int(a.zeta * active.numel()), mature.numel())
                if n == 0:
                    continue
                kill = mature[torch.topk(fs[mature], n, largest=False).indices]
                fM[kill] = False
                fW[kill] = 0.0
                inactive = (~fM).nonzero().squeeze(1)
                inactive = inactive[~torch.isin(inactive, kill)]      # do not regrow what just died
                grow = inactive[torch.randperm(inactive.numel(), generator=self.g, device=self.dev)[:n]]
                fM[grow] = True
                b = a.grow_init / math.sqrt(fc.in_features) / math.sqrt(net.density)
                fW[grow] = (torch.rand(grow.numel(), generator=self.g, device=self.dev) * 2 - 1) * b
                fA[grow] = 0
                st = self.opt.state.get(W, {})                       # Adam moments start fresh
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in st:
                        st[key].view(-1)[kill] = 0.0
                        st[key].view(-1)[grow] = 0.0
                self.log["pruned"] += n
                self.log["grown"] += n
                self.asum[k, l].zero_()
                self.dsum[k, l].zero_()
        self.nwin = 0


# ------------------------------------------------------------------------------- agent
class Agent:
    def __init__(self, obs, act, a, dev, gen):
        self.obs, self.act, self.a, self.dev, self.g = obs, act, a, dev, gen
        self.log_alpha = torch.zeros(1, device=dev, requires_grad=True)
        self.fused = dev.type == "cuda"         # fused Adam: far fewer GPU kernel launches per update
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=a.lr, fused=self.fused)
        self.target_ent = -act
        self.build()

    def build(self):
        a, dev = self.a, self.dev
        dens = a.density if a.method in ("flow", "set", "static") else 1.0
        self.actor = Actor(self.obs, self.act, a.width).to(dev)
        cpu_gen = torch.Generator().manual_seed(int(torch.randint(0, 2 ** 31, (1,), generator=self.g, device=self.dev)))
        self.critic = Critic(self.obs, self.act, a.width, dens, cpu_gen).to(dev)
        self.critic_t = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=a.lr, fused=self.fused)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=a.lr, weight_decay=a.critic_wd, fused=self.fused)
        self.rew = Rewirer(self.critic, self.critic_opt, a, dev, self.g) if dens < 1.0 else None
        for q in (self.critic.q1, self.critic.q2):
            q.track = self.a.method == "flow"

    def update(self, o, a_, r, o2, d):
        a = self.a
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.actor(o2)
            t1, t2 = self.critic_t(o2, a2)
            y = r + a.gamma * (1 - d) * (torch.min(t1, t2) - alpha * logp2)
        q1, q2 = self.critic(o, a_)
        lc = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.critic_opt.zero_grad(set_to_none=True)
        lc.backward()
        if self.rew:
            self.rew.after_backward()
        self.critic_opt.step()
        if self.rew:
            self.rew.after_step()
        # actor and temperature (critic statistics are not tracked here)
        for q in (self.critic.q1, self.critic.q2):
            q.track = False
        pa, logp = self.actor(o)
        p1, p2 = self.critic(o, pa)
        la = (alpha * logp - torch.min(p1, p2)).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        la.backward()
        self.actor_opt.step()
        for q in (self.critic.q1, self.critic.q2):
            q.track = self.a.method == "flow"
        lal = -(self.log_alpha * (logp.detach() + self.target_ent)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        lal.backward()
        self.alpha_opt.step()
        with torch.no_grad():                       # Polyak averaging, one fused call
            tp, op = list(self.critic_t.parameters()), list(self.critic.parameters())
            torch._foreach_mul_(tp, 1 - a.tau)
            torch._foreach_add_(tp, op, alpha=a.tau)

    @torch.no_grad()
    def dead_fraction(self, o, a_):
        """Fraction of critic hidden units that never activate on a batch of stored transitions."""
        x = torch.cat([o, a_], -1)
        fr = []
        for net in (self.critic.q1, self.critic.q2):
            h = x
            for fc in net.lins[:-1]:
                h = F.relu(fc(h))
                fr.append(float((h.sum(0) == 0).float().mean()))
        return sum(fr) / len(fr)


def evaluate(env, agent, episodes, seed, dev):
    rets = []
    for i in range(episodes):
        o, _ = env.reset(seed=seed + i)
        done, ret = False, 0.0
        while not done:
            with torch.no_grad():
                act, _ = agent.actor(torch.as_tensor(o, dtype=torch.float32, device=dev)[None], deterministic=True)
            o, r, term, trunc, _ = env.step(act[0].cpu().numpy())
            ret += r
            done = term or trunc
        rets.append(ret)
    return float(np.mean(rets))


def run(a):
    dev = device(a.cpu)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    env, eval_env = gym.make(a.env), gym.make(a.env)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    agent = Agent(obs_dim, act_dim, a, dev, gen)
    N = a.steps
    B = {k: torch.zeros((N,) + s, device=dev) for k, s in
         dict(o=(obs_dim,), a=(act_dim,), r=(), o2=(obs_dim,), d=()).items()}
    o, _ = env.reset(seed=a.seed)
    evals, dead, dens, t0, n_upd = [], [], [], time.time(), 0
    for t in range(N):
        if t < a.start_steps:
            act = env.action_space.sample()
        else:
            with torch.no_grad():
                act = agent.actor(torch.as_tensor(o, dtype=torch.float32, device=dev)[None])[0][0].cpu().numpy()
        o2, r, term, trunc, _ = env.step(act)
        for k, v in dict(o=o, a=act, r=r, o2=o2, d=float(term)).items():
            B[k][t] = torch.as_tensor(v, dtype=torch.float32, device=dev)
        o = o2
        if term or trunc:
            o, _ = env.reset()
        if t >= a.start_steps:
            for _ in range(a.replay_ratio):
                idx = torch.randint(0, t + 1, (a.batch,), device=dev, generator=gen)
                agent.update(B["o"][idx], B["a"][idx], B["r"][idx], B["o2"][idx], B["d"][idx])
                n_upd += 1
                if a.method == "reset" and n_upd % a.reset_every == 0:
                    agent.build()
        if (t + 1) % a.eval_every == 0:
            evals.append(evaluate(eval_env, agent, a.eval_episodes, 10_000 + t, dev))
            idx = torch.randint(0, t + 1, (1024,), device=dev, generator=gen)
            dead.append(agent.dead_fraction(B["o"][idx], B["a"][idx]))
            if agent.rew:
                dens.append(float(np.mean([agent.critic.q1.mask(l).float().mean().item() for l in range(2)])))
            if a.verbose:
                print(f"step {t + 1:7d}  return {evals[-1]:8.1f}  dead {dead[-1] * 100:4.1f}%  "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    return dict(method=a.method, env=a.env, seed=a.seed, steps=N, replay_ratio=a.replay_ratio,
                width=a.width, density=a.density if agent.rew else 1.0, critic_wd=a.critic_wd,
                zeta=a.zeta, grow_init=a.grow_init, update_every=a.update_every, maturity=a.maturity,
                reset_every=a.reset_every, eval_every=a.eval_every, returns=evals, dead=dead, dens=dens,
                rewire_log=agent.rew.log if agent.rew else None,
                minutes=(time.time() - t0) / 60, device=str(dev))


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["sac", "reset", "flow", "set", "static"], required=True)
    p.add_argument("--env", default="Hopper-v5")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=200_000, help="environment steps")
    p.add_argument("--replay_ratio", type=int, default=8, help="gradient updates per environment step")
    p.add_argument("--start_steps", type=int, default=5000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--critic_wd", type=float, default=0.0, help="AdamW weight decay on the critic")
    p.add_argument("--reset_every", type=int, default=320_000, help="reset: updates between resets")
    p.add_argument("--density", type=float, default=0.25, help="sparse critic: fraction of hidden connections")
    p.add_argument("--zeta", type=float, default=0.1)
    p.add_argument("--grow_init", type=float, default=0.25)
    p.add_argument("--update_every", type=int, default=1000, help="updates between rewirings")
    p.add_argument("--maturity", type=int, default=2000, help="updates before a new connection can be removed")
    p.add_argument("--eval_every", type=int, default=5000)
    p.add_argument("--eval_episodes", type=int, default=5)
    p.add_argument("--out", default="rl_result.json")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse()
    r = run(a)
    with open(a.out + ".tmp", "w") as f:
        json.dump(r, f)
    os.replace(a.out + ".tmp", a.out)
    k = max(1, len(r["returns"]) // 10)
    print(json.dumps({"method": r["method"], "seed": r["seed"], "minutes": round(r["minutes"], 1),
                      "final_return": round(float(np.mean(r["returns"][-k:])), 1)}))

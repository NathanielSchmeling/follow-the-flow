# Mycorrhizal sparse networks vs loss of plasticity

Does a sparse network that rewires itself the way mycorrhizal fungi build their networks
stay able to learn new tasks, where ordinary networks gradually lose that ability?

## The test
**Permuted MNIST, continual version.** Each task scrambles the pixels of the same 10,000
MNIST images with a new random permutation, and the network keeps training from one task
to the next without resets. Online accuracy on each new task (the prediction on every batch
before learning from it) shows whether the network can still learn. In ordinary networks it
slowly falls, and more and more units go dead: loss of plasticity (Dohare et al., Nature 2024).

Protocol (defaults in `plasticity_expr.py`): 400 tasks, 10,000 images per task seen once,
batch 16, SGD learning rate 0.1, 3 hidden ReLU layers of 256 units. This is a reduced version
of the paper's setup (one image at a time, 60,000 per task, 800 tasks, 2000 units), which
would take many hours per run. In a sandbox check, plain backprop reached about 86% around
task 15, fell to about 80% by task 300, and its dead units rose from 0% to about 25%, so the
reduced protocol does show loss of plasticity.

## Methods (13)
| group | method | what it is |
|---|---|---|
| dense, original code | `bp`, `l2`, `snp`, `cbp` | backprop, L2, shrink-and-perturb, continual backprop (the `lop/` package from github.com/shibhansh/loss-of-plasticity, MIT license, unmodified) |
| dense, reimplemented | `wreinit` | selective weight reinitialization with gradient utility (resets weights with the lowest running \|w * grad\|). Written from the paper's description, not their code |
| sparse, standard | `static`, `set`, `grad-dst`, `flow-dst` | 10% of connections; fixed mask, or dynamic sparse training pruning by magnitude, by gradient utility, or by flow |
| mycorrhizal | `myco` | flow + fusion + self-regulated density (full system) |
| leave-one-out | `myco-mag`, `myco-grad` | full system with magnitude / gradient utility instead of flow |
| leave-one-out | `myco-nobranch` | full system with a fixed connection budget |
| leave-one-out | `flow-dst` | full system without fusion (identical rules once fusion is off) |

Mycorrhizal rules (after Oyarte Galvez et al., Nature 2025, the robot-imaging study):
- **withering:** every 100 steps the 5% of mature connections carrying the least flow die
  (flow = mean |input| x |weight| x mean |output gradient|).
- **branching:** 10% new random connections are proposed each time (twice what died).
- **fusion:** a proposal into neuron j is dropped if j already has an input whose activity is
  strongly correlated with the proposal's (a duplicate pathway). The threshold is set per layer
  at the first update so half the proposals fuse at the starting density; more inputs per
  neuron means more chances to fuse, so fusion rises with density, as in the fungus.
- **self-regulated density:** surviving proposals are added, never exceeding the starting
  density (no method gets more parameters than `set`), but density may settle lower.

## Run it (Linux machine with the NVIDIA GPU)
    source ~/fantastic_weights_flow/.venv/bin/activate     # the environment from before
    python prepare_mnist.py                                 # downloads MNIST once -> data/mnist.pt
    python plasticity_expr.py --method myco --tasks 5 --verbose --out /tmp/test.json   # ~1 min check
    python run_grid.py --lanes 3                            # 13 methods x 3 seeds = 39 runs
    python summarize.py                                     # table, paired comparisons, plasticity_curves.png

`run_grid.py` skips finished runs, so it can be stopped and restarted. Each run writes
`results/<method>_seed<N>.json`; logs go to `logs/`.

## What to look at
- **Sanity checks first:** `cbp` should beat `bp`, and `set` should beat `static`.
  If not, the protocol needs adjusting before anything else is interpreted.
- **Final accuracy** (last 10% of tasks) is the main number; **drop** (peak minus final)
  shows how much ability to learn was lost; **dead units** shows one known cause.
- The leave-one-out comparisons show what each mycorrhizal piece contributes.

## Known caveats
- Dense methods have about 10x more connections than the sparse ones; compare the sparse
  family with itself first, and dense methods as context.
- In 30-task sandbox checks, flow-based methods left many more dead units (35-43%) than
  `set` (6%) while reaching higher accuracy (about 83.5% vs 82%). Flow strips the inputs of
  units that stopped receiving gradient, so capacity is concentrated on live units. Whether
  that helps or hurts over 400 tasks is part of what this experiment will show.
- Hyperparameters were set once, not tuned per method. `cbp`'s replacement rate is the
  paper's 1e-4 per example (x16 per batch of 16); `wreinit`'s reset fraction (0.1% of
  weights per update) is a guess, since the paper's full text could not be read.

## Follow-up: random starting weights for new connections
In the main run, flow-based methods ended with ~93% dead units: once a unit stops firing,
every connection touching it scores zero and is pruned, and new connections start at zero
weight, which cannot revive it. `--grow_init 1.0` gives new connections random starting
weights drawn like the initial weights (`0.1` = a tenth of that range). Sandbox check at
task 30: flow's dead units 43% -> 5.5%, accuracy 83.5% -> 81.6% (set: 82.0%).

    python run_grid.py --results results_randinit --methods set grad-dst flow-dst myco myco-mag myco-grad myco-nobranch -- --grow_init 1.0
    python run_grid.py --results results_randinit_small --methods set grad-dst flow-dst myco myco-mag myco-grad myco-nobranch -- --grow_init 0.1
    python summarize.py results results_randinit results_randinit_small

## Follow-up: does mycorrhizal rewiring add anything on top of weight decay?
In the size-matched, everyone-tuned sweep, the mycorrhizal network beat continual backprop
and weight reinitialization but lost narrowly to small dense networks with L2 or
shrink-and-perturb. This test gives the sparse networks weight decay too (`--sparse_l2`),
tuned the same way (tuning seed 100, evaluation seeds 0-2):
- `myco-nobranch` + L2: decay {1e-4 ... 1e-2} x the two best rewiring settings
- `static` + L2 (fixed mask, no rewiring) and `set` + L2 (standard sparse training) as controls

    python sweep.py --space l2            # 20 tuning runs + 9 final runs, resumable
    python summarize.py results results_tuned results_tuned_l2

Read the "WITH L2" lines. If mycorrhizal + L2 beats dense L2 (and static + L2), the rewiring
adds something weight decay doesn't. If it only matches, weight decay does the heavy lifting.

### Follow-up: more seeds and leave-one-out, both with L2
    python followup_l2.py            # 40 runs, resumable, ~2.5 h at 3 lanes
    python followup_l2.py --report   # comparison table again
Step 1 re-runs mycorrhizal + L2, SET + L2 and the tuned small dense L2 and shrink-and-perturb
networks on seeds 3-7 (8 seeds each). Step 2 removes one mycorrhizal piece at a time (flow,
fusion, random-start growth), keeping the tuned decay and turnover, on seeds 0-4.
Step 3 adds a fairer SET control: SET + L2 with random starting weights for new connections,
as in the original SET paper (our `set` starts them at zero, the RigL convention). It is tuned
on seed 100 and run on seeds 0-7, into results_l2_setrand.

## The full study (study.py)
Tests whether sparse rewiring with random starts and L2 ("recipe") keeps networks able to learn
better than the established fixes at the same weight count, on three benchmarks, with every
method tuned the same way, and whether more complementary fixes stack on top of it.
The docstring at the top of study.py lists the methods and the comparisons fixed in advance.

    python prepare_cifar.py                      # once: CIFAR-10 -> data/cifar10.pt
    # 6-minute CIFAR check: accuracy should climb well above 10% early, then sag
    python plasticity_expr.py --method bp --benchmark lpcifar --width 30 --tasks 200 --images_per_task 10000 --lr 0.01 --verbose --out /tmp/cifar_pilot.json
    python study.py                              # everything, ~20 h at 3 lanes, resumable
    python study.py --benchmarks pmnist rlmnist  # or split benchmarks across machines
    python study.py --report                     # the report at any point

Results go to study/<benchmark>/tune and study/<benchmark>/final; the earlier results folders
are not used or changed. Per benchmark: 61 tuning runs (seed 100) and 70 final runs (seeds 0-4).
Label-permuted CIFAR at lr 0.01 showed no plasticity loss in a 200-task pilot (accuracy kept
rising), so `rlcifar` (random-label CIFAR-10, the memorization version) was added as an
alternative: `python study.py --benchmarks rlcifar`.

## Follow-up study (study2.py)
Fixes the problems in study.py's results: learning rate tuned per method on CIFAR (0.01/0.03/0.1),
extended grids (L2-toward-init up to 0.1, sparse L2 down to 0.0003), and a leave-one-out of the
mycorrhizal pieces on random-label MNIST. Reuses study/ results where the setting is identical;
writes to study2/.
    python study2.py              # ~10-12 h, resumable; order: rlmnist, lpcifar, pmnist
    python study2.py --report

## Reinforcement learning pilot (rl_sac.py, rl_pilot.py)
SAC at 8 updates per environment step on Hopper-v5 (200k steps), seeds 0-2: plain SAC, SAC with
periodic resets, SAC with a flow-rewired sparse critic (25% density), SAC with a SET-rewired critic.
    pip install "gymnasium[mujoco]"
    python rl_sac.py --method flow --steps 20000 --verbose --out /tmp/rl_test.json   # timing check
    python rl_pilot.py            # 12 runs, resumable
    python rl_pilot.py --report   # table + rl_pilot_curves.png

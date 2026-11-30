# Follow the Flow: fungal rewiring keeps neural networks plastic

Code and results for the paper *Follow the Flow: How the Wood Wide Web's Fungal Rewiring Keeps Neural Networks Plastic*.

Networks trained on a long stream of tasks gradually lose the ability to learn new ones (loss of plasticity). Our method
keeps a sparse network and acts at three levels, at an exactly fixed number of weights:

- **connections:** every 100 steps, withdraw the connections that carry the least *flow*
  (mean |input| × |weight| × mean |output gradient|) and regrow as many at random positions with small random weights;
- **units:** reset the least useful units, as in continual backpropagation (Dohare et al., 2024);
- **weights:** L2 weight decay.

Every layer holds exactly its initial number of connections after every step (`--exact_budget --trim_every_step`), and in
the MLPs the first layer's share of the budget is tuned per benchmark (`--first_density`). The *extended version* adds the
Smooth-Leaky activation (Lillo et al., 2026) and an effective-rank step (Prakash et al., 2026).

## Setup

Python 3 with PyTorch (tested with 2.7.1 and 2.8.0, CUDA), torchvision, NumPy, SciPy and tqdm; matplotlib for figures.

    pip install torch torchvision numpy scipy tqdm matplotlib
    python prepare_mnist.py      # once: data/mnist.pt
    python prepare_cifar.py      # once: data/cifar10.pt

`lop/` is the code of Dohare et al. (github.com/shibhansh/loss-of-plasticity, MIT license), included unmodified; the
dense baselines (backprop, L2, shrink-and-perturb, continual backpropagation) use it.

## A single run

`plasticity_expr.py` (MLPs) and `cnn_expr.py` (CNN) run one method on one benchmark with one seed and write a JSON file
with the per-task accuracy, the probe (with `--probe`) and diagnostics, including each sparse layer's live connection
count and budget; `--help` lists every setting. For example, flow rewiring on permuted MNIST at an exact budget:

    python plasticity_expr.py --method flow-dst --benchmark pmnist --exact_budget --trim_every_step --verbose --out run.json

The defaults are not the paper's selected settings: the study scripts below build each run's full command from the
settings selected by tuning, and record them in each result file (`sweep_config`).

## Reproducing the paper

Every study is a script with its plan, seeds and pre-registered reading in its docstring. Each one is resumable, skips
finished runs, and prints its report with `--report`; most also have `--plan` (what it will run) and `--lanes N` (runs
at once). The result file of every run is included, so `--report` recomputes every number in the paper without rerunning
anything. Later studies read the settings selected by earlier ones, so to rerun from scratch, run them in this order.

**Every number in the paper** comes from the exact-budget studies:

| Paper | Script | Results |
|---|---|---|
| Dense baselines, tuned (all eight) | `budget_study.py`, `newbase_study.py` (methods in `newbase.py`) | `budget/`, `newbase/` |
| Extended version's Smooth-Leaky and effective-rank settings | `swap_study.py`, `er_followup_study.py` | `swap/`, `erfollow/` |
| Splitting the budget between layers (App. I) | `allocation_screen.py` | `alloc_screen/` |
| The split on fresh seeds (Sec. 5.4, App. I) | `exact_split_check.py` | `exact_split/` |
| Where the plasticity comes from: arms without periodic rewiring (Sec. 5.3, App. G) | `exact_rewire_control.py` | `exact_rewire/` |
| Joint tuning at the exact budget (Sec. 5.4, Table 4, App. H) | `exact_tuning_study.py` | `exact_tuning/` |
| Probe, accuracy, ablations, all on fresh seeds 60–64 (Sec. 5.1–5.5, App. B–E) | `exact_confirm_study.py` | `exact_confirm/` |
| Warm start (Sec. 5.5, App. L) | `warmstart_exact_study.py` (uses `warmstart_expr.py`, `warmstart_study.py`, `warmstart_followup.py`) | `warmstart_exact/` (and the dense tuning runs in `warmstart2/`) |
| Figures 1–3 (Figure 3 in App. F) | `make_exact_data.py`, then `make_figures_exact.py` | `figures_data/` |

Shared pieces: `probe.py` (the trainability probe), `stats_extra.py` (hierarchical bootstrap and sign test).

**The budget correction** (App. M, protocol history): `budget_drift.py` reads the density records of the earlier runs
and shows how far their connection count drifted; `budget_pilot.py` is the pilot of the exact budget.

Results are written to one folder per study, logs to `logs/`. Some reports count a crashed or diverged tuning run as
failed by reading its log, so keep `logs/` together with the results.

## Earlier studies

The paper's protocol history reports how the method was developed. Those studies ran with an earlier implementation whose
connection count drifted upward under unit resets (up to 30–150% above the budget); their numbers are superseded and none
supports a claim of the paper, but their code and results are kept here:

- tuning and development: `study.py`, `study2.py`, `cnn_study.py`, `combo_study.py`, `turnover_study.py`;
- confirmation and probe: `confirm_study.py`, `probe_study.py`, `probe_ext_study.py`, `probe_end_study.py`,
  `probe_rep_study.py`, `probe_rep2_study.py`, `probe_pooled.py`;
- analyses and review experiments: `plasticity_table.py`, `pmnist_diag.py`, `pmnist_screen.py`, `width_screen.py`,
  `kernel_study.py`, `alloc_study.py`, `reset_study.py`, `review_study.py`, `analysis_review.py`;
- warm start with the drifting budget: `warmstart_study.py` and `warmstart_followup.py` on their own (results in
  `warmstart2/`);
- figures of the earlier version: `make_figures_icml.py`, `make_curves_icml.py`;
- reinforcement-learning experiments (`minatar_dqn.py`, `minatar_pilot.py`, `rl_*.py`, `rescore.py`), which the paper does
  not use (it reports them as inconclusive);
- an exploratory warm-start pilot (`warmstart.py`, `warmstart_pilot.py`) and early development scripts (`run_grid.py`,
  `sweep.py`, `followup_l2.py`, `summarize.py`).

## Hardware

One NVIDIA RTX 4080 Laptop GPU and rented cloud GPUs, usually eight runs at a time.
Small differences in the last digits between machines are expected from GPU nondeterminism.

## License

MIT (see `LICENSE`). `lop/` keeps its own MIT license.

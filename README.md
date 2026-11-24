# Follow the Flow: fungal rewiring keeps neural networks plastic

Code and results for the paper *Follow the Flow: How the Wood Wide Web's Fungal Rewiring Keeps Neural Networks Plastic*.

Networks trained on a long stream of tasks gradually lose the ability to learn new ones (loss of plasticity). Our method
keeps a sparse network (10% of connections) and acts at three levels at a fixed weight budget:

- **connections:** every 100 steps, withdraw the connections that carry the least *flow*
  (mean |input| × |weight| × mean |output gradient|) and regrow as many at random positions with small random weights;
- **units:** reset the least useful units, as in continual backpropagation (Dohare et al., 2024);
- **weights:** L2 weight decay.

The *extended version* adds the Smooth-Leaky activation (Lillo et al., 2026) and an effective-rank step
(Prakash et al., 2026).

## Setup

Python 3 with PyTorch (tested with 2.7.1 and 2.8.0, CUDA), torchvision, NumPy, SciPy and tqdm; matplotlib for figures.

    pip install torch torchvision numpy scipy tqdm matplotlib
    python prepare_mnist.py      # once: data/mnist.pt
    python prepare_cifar.py      # once: data/cifar10.pt

`lop/` is the code of Dohare et al. (github.com/shibhansh/loss-of-plasticity, MIT license), included unmodified; the
dense baselines (backprop, L2, shrink-and-perturb, continual backpropagation) use it.

## A single run

`plasticity_expr.py` (MLPs) and `cnn_expr.py` (CNN) run one method on one benchmark with one seed and write a JSON file
with the per-task accuracy and diagnostics; `--help` lists every setting. For example, flow rewiring on permuted MNIST
with default settings:

    python plasticity_expr.py --method flow-dst --benchmark pmnist --verbose --out run.json

The defaults are not the paper's selected settings: the study scripts below build each run's full command from the
settings selected by tuning, and record them in each result file (`sweep_config`).

## Reproducing the paper

Every study is a script with its plan, seeds and pre-registered reading in its docstring. Each one is resumable,
skips finished runs, and prints its report with `--report`; most also have `--plan` (what it will run) and `--lanes N`
(runs at once). The result file of every run is included, so `--report` recomputes every number in the paper without
rerunning anything. Later studies read the settings selected by earlier ones, so to rerun from scratch, run them in
this order.

| Paper | Script(s) |
|---|---|
| Tuning, MLP benchmarks | `study.py`, `study2.py` |
| Tuning, CNN | `cnn_study.py` |
| Unit resets; rewiring and resets share a forgetting budget (Sec. 5.4) | `combo_study.py`, `turnover_study.py` |
| Confirmation on fresh seeds (Table 1, Figure 1) | `confirm_study.py` |
| Baselines re-tuned at our tuning budget | `budget_study.py` |
| The three 2026 remedies (Table 2) | `newbase_study.py` (methods in `newbase.py`) |
| Our method with Smooth-Leaky (Table 3) | `swap_study.py` |
| The extended version (Table 4) | `er_followup_study.py` |
| Permuted MNIST analysis (Table 5) | `plasticity_table.py`, `pmnist_diag.py`, `pmnist_screen.py`, `width_screen.py` |
| Trainability probe (Tables 6, 7) | `probe.py`, `probe_study.py`, `probe_ext_study.py`, `probe_end_study.py`, `probe_rep_study.py`, `probe_rep2_study.py`, `probe_pooled.py` |
| Ablations and what did not help (Sec. 5.5): pruning scores, fixed mask, random starts | `study2.py`, `cnn_study.py` |
| Whole-kernel rewiring; layer allocation; resets and rewiring interfering? | `kernel_study.py`, `alloc_study.py`, `reset_study.py` |
| Warm start (appendix) | `warmstart_expr.py`, `warmstart_study.py`, `warmstart_followup.py` |
| Learning-curves figure | `make_curves_icml.py` |

Results are written to one folder per study (for example `confirm/`, `probe/`, `warmstart2/`), logs to `logs/`.

## Other files

The paper's appendix (protocol history) reports how the method was developed, including studies that are not part of
its claims. Their code is kept here for completeness:

- reinforcement-learning experiments (`minatar_dqn.py`, `minatar_pilot.py`, `rl_*.py`, `rescore.py`), which the paper
  does not use;
- an exploratory warm-start pilot (`warmstart.py`, `warmstart_pilot.py`), superseded by `warmstart_study.py`;
- early development scripts (`run_grid.py`, `sweep.py`, `followup_l2.py`, `summarize.py`).

## Hardware

One NVIDIA RTX 4080 Laptop GPU; some studies also ran on rented NVIDIA RTX 4090s. Small differences in the last digits
between machines are expected from GPU nondeterminism.

## License

MIT (see `LICENSE`). `lop/` keeps its own MIT license.

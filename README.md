# Bias–Variance IBR

**Resource-aware neural architecture selection for TinyML and edge intelligence.**

Bias–Variance IBR (`bvibr`) helps developers select compact neural networks under a resource budget while treating training fit and model-to-model variability as separate objectives. It provides a model-agnostic discrete search engine and a reusable PyTorch classification adapter. Use it with your own candidate architectures, datasets, training protocol and deployment constraints.

## What you can do

- Search a discrete space of model depths, widths or other architecture descriptors.
- Estimate training fit and variability of held-out error by independently training multiple models on sampled training subsets.
- Enforce a resource budget before candidate training, with user-defined parameter, MAC, memory or latency costs.
- Explore competing objectives using local bias and variance responses, Pareto filtering and discrete response mediation.
- Inspect the selected architecture, per-model measurements, confidence intervals and search trace.
- Retrain the selected PyTorch classifier and export its weights for subsequent deployment preparation.

## Installation

Python 3.10 or later. The core requires NumPy and SciPy; neural network training is optional.

```bash
# From the repository root
python -m pip install -e .
```

For the complete CPU demonstration (PyTorch and scikit-learn):

```bash
python -m pip install -e '.[demo]'
```

For the CIFAR-10 example (PyTorch and torchvision):

```bash
python -m pip install -e '.[vision]'
```

Install a compatible PyTorch build for your CPU or GPU when needed.

## Quick start: train and select a network

Run the offline digits example. The dataset is bundled with scikit-learn; no separate dataset download is required.

```bash
python examples/digits.py --budget 5000 --epochs 3 --k 3 --repeats 2
```

The example searches a depth/width grid of small MLP classifiers, evaluates candidates on a fixed validation split, selects a feasible architecture, then trains it on the training pool and evaluates it on an independent test split. Its output directory contains:

| File | Contents |
| --- | --- |
| `runs/digits/search.json` | Configuration, selected depth/width, parameter count, per-model training losses and validation errors, repeat summaries, search trace, stop reason and final test metrics |
| `runs/digits/model.pt` | Selected architecture descriptor, CPU model weights and training settings |

To load the selected model:

```python
import torch
from bvibr.models import TinyMLP

checkpoint = torch.load('runs/digits/model.pt', map_location='cpu', weights_only=True)
model = TinyMLP(*checkpoint['candidate'])
model.load_state_dict(checkpoint['state_dict'])
model.eval()
# Inputs: flattened 8x8 grayscale images, scaled to [0, 1].
with torch.no_grad():
    logits = model(torch.zeros(1, 64))
```

For image classification with a configurable CNN:

```bash
python examples/cifar10.py --budget 100000 --epochs 2 --k 3 --repeats 2 --device cpu
```

This downloads CIFAR-10 via torchvision. Use `--device cuda` on a compatible GPU. The example writes the same two artifacts under `runs/cifar10/`. The search uses a split of the official training set; the official test set is reserved for final evaluation. For both scripts, `--help` lists the options, including `--eta`, `--iterations`, `--train-size`, `--final-epochs` and `--output`.

## Integrate your own training pipeline

The search engine is independent of the model framework. A candidate is a hashable descriptor, such as `(depth, width)`. Supply `evaluate(candidate)` to return two nonnegative metrics and `cost(candidate)` to return a resource value in the same units as the budget.

The PyTorch adapter handles repeated training and statistical reporting for classification datasets yielding `(input, integer_class)` pairs:

```python
from bvibr import search
from bvibr.training import ClassificationEvaluator, TrainingConfig

# Supply your own disjoint training/validation datasets and model factory.
# factory((depth, width)) must return a fresh torch.nn.Module.
candidates = [(d, w) for d in (1, 2, 3) for w in (16, 32, 64)]
widths = (16, 32, 64)

def distance(a, b):
    return abs(a[0] - b[0]) + abs(widths.index(a[1]) - widths.index(b[1]))

task = ClassificationEvaluator(
    factory, train_dataset, validation_dataset,
    TrainingConfig(epochs=5, k=3, repeats=3, train_size=500)
)
result = search(
    candidates, task, task.cost, budget=5000,
    eta=0.5, iterations=5, distance=distance,
    neighbors=lambda a: [b for b in candidates if distance(a, b) <= 1]
)
print(result.selected, result.reason)
print(task.records[result.selected])
# Optional: retrain on the training pool and export the selected model.
task.export_selected(result.selected, 'runs/custom/model.pt', epochs=10)
```

For regression, segmentation, time-series models or other frameworks, implement the same callbacks directly with `bvibr.Metrics(bias, variance)`. The generic solver does not impose a neural architecture, optimizer or dataset format. Choose fit and held-out error metrics appropriate to the task. For several hard limits, use a cost equal to the maximum of normalized resource ratios (e.g. `max(params / param_limit, macs / mac_limit)`) with budget `1.0`.

## Search method

The three objectives are represented by a training-fit minimizer, an error-variability minimizer, and a resource enforcer. This software uses the following discrete response-selection rule:

1. Filter candidates by the hard resource budget. Start at the cheapest feasible candidate unless `initial` is supplied.
2. Evaluate uncached candidates in the current feasible neighborhood, including the incumbent.
3. Find the minimum-bias response `b` and minimum-variance response `v` separately.
4. Retain non-dominated candidates in the neighborhood with respect to bias, variance and resource cost.
5. Select the candidate `a` minimizing `eta * distance(a,b)**2 + (1-eta) * distance(a,v)**2`; break ties by cost and input order.
6. Repeat until the selection is unchanged, a cycle is detected, or the iteration limit is reached.

`eta` adjusts preference toward the bias response (1) or variance response (0) through descriptor distance, rather than adding the raw error metrics. Provide meaningful distances for your search space. If omitted, the default distance is categorical mismatch; omitting `neighbors` evaluates the full feasible grid. Every evaluated candidate is cached during the search. The result is a feasible architecture, not a guaranteed global optimum or a computed Nash equilibrium. Stability is defined operationally by the stop reason.

### Metric definitions

The classification adapter uses mean training cross-entropy across K independently initialized/subsampled models as a **bias proxy** and the population variance (`ddof=0`) of their held-out classification error rates as a **variance proxy**. These are empirical measures of fit and error-rate variability, not an exact statistical decomposition of classification error. Repeat the complete K-model estimate R times to obtain mean, sample standard deviation and a Student t confidence interval. A fixed validation split and paired seed schedule support comparable candidate evaluations. The separate `predictive_dispersion()` function provides confidence and per-example probability-dispersion proxies; do not mix metric definitions in the same search.

### Tuning

| Option | Meaning |
| --- | --- |
| `budget` | Maximum permitted resource cost; examples use parameter count |
| `eta` | Response preference from 0 (variance) to 1 (bias) |
| `iterations` | Maximum number of response updates |
| `k`, `repeats` | Models per estimate and complete estimator repeats; each candidate costs K × R trainings |
| `epochs`, `train_size`, `lr` | Candidate training fidelity and expense |
| `neighbors`, `distance` | Search locality and geometry of architecture descriptors |

Use a fixed training/evaluation protocol across candidates. Increase K, R and training fidelity when measurements are noisy. Small-sample confidence intervals may be wide or cross zero. A parameter cap alone does not certify RAM, MACs, latency or energy; measure relevant target-device costs separately. Use validation data for search and hyperparameter tuning, then evaluate the final choice on untouched test data.

## Repository layout

```text
bvibr/
  core.py          Feasibility, local responses, Pareto selection and trace
  estimators.py    Empirical metrics and statistical summaries
  training.py      Reusable PyTorch evaluation, retraining and weight export
  models.py        Configurable TinyMLP and TinyCNN
examples/
  digits.py        Offline real-data end-to-end example
  cifar10.py       CNN search on CIFAR-10
  toy.py           Minimal callback API illustration
tests/            Unit and adapter tests
docs/             Developer's handbook
```

Run the tests after installing the demo dependencies:

```bash
python -m unittest discover -s tests -v
```

## Citation

The software is based on the bias–variance game formulation in:

Swarnava Dey, Pallab Dasgupta and Partha P. Chakrabarti. *Bias–variance games for tiny model synthesis in resource-constrained Earth Observation systems*. Journal of Systems Architecture, 175, 103769, 2026. [DOI: 10.1016/j.sysarc.2026.103769](https://doi.org/10.1016/j.sysarc.2026.103769).

GitHub can also export the citation from `CITATION.cff`.

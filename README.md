# Bias–Variance IBR

A research-inspired reference implementation for budget-constrained architecture selection. Instead of ranking candidates by accuracy alone, it evaluates training fit and variability of held-out prediction error separately, then selects a concrete feasible architecture using discrete response proposals.

**Release status:** new, independently developed reference code accompanying the research idea in [Dey, Dasgupta and Chakrabarti, Journal of Systems Architecture (2026)](https://doi.org/10.1016/j.sysarc.2026.103769). This is **not** the original experiment code, a verified reproduction of the paper, or evidence of its reported benchmark results. The TinyCNN model is recovered from the original CIFAR notebook. No benchmark performance claims are made here. License and institutional/coauthor release approval remain to be established before public distribution.

## Install and run

Python 3.10+; CPU for the toy example; GPU recommended for real training.

```bash
python -m pip install -e .
python examples/toy.py
python -m pip install -e '.[vision]'
python examples/cifar10.py --epochs 2 --k 3 --repeats 2 --budget 100000
python -m unittest discover -s tests -v
```

The CIFAR example downloads the public dataset via torchvision; it uses a fixed validation split of the official training data, not the official test set, for architecture search. It trains K models per candidate per repeat, on independently seeded training subsets (which can overlap). Across candidates, identical split and seed schedules permit paired comparison. Logs go to `runs/cifar10.json`, including raw losses and errors, estimator summaries, parameter counts and the search trace. The defaults are a quick starting configuration, not paper settings. No final test evaluation is implemented: retrain and test the selected architecture under a separately defined protocol before reporting performance.

## Method

- Bias proxy B: mean post-training cross-entropy on the respective training subsets.
- Variance proxy V: population variance (ddof=0) of held-out classification error rates across K models. This differs from per-example predictive probability dispersion and is not an exact decomposition of classification error.
- Resource: deterministic hard budget, e.g. total parameter count. Reject infeasible candidates before any training.
- At each step, find the minimum-B and minimum-V candidates in the feasible neighborhood, retain its non-dominated candidates in B, V and cost, and choose the one minimizing `eta*d(a,b)^2 + (1-eta)*d(a,v)^2`, with lower cost and fixed input order breaking ties. The distance acts on architecture descriptors, not loss magnitudes. `eta` is a preference parameter, not a convergence guarantee. Stop at unchanged architecture, detected cycle, or iteration cap. Return a single feasible candidate and audit trace. No Nash equilibrium computation or convergence guarantee is claimed. This mediation rule is a **new design decision**, not recovered from the paper.

## Bring your own model

```python
from bvibr import Metrics, search
# evaluate(a) trains K models and returns Metrics(bias, variance)
# cost(a) returns a deterministic resource cost in the units of budget
result = search(candidates, evaluate, cost, budget=100000,
                initial=None, eta=0.5, iterations=5,
                distance=architecture_distance, neighbors=local_neighbors)
print(result.selected, result.reason, result.trace)
```

Candidates must be hashable. `neighbors(a)` returns allowed one-step alternatives; the incumbent is always included. Omit it for full feasible-grid evaluation (costly). Supply a meaningful normalized distance for structured architectures; the default is categorical mismatch. Evaluations are cached for the duration of a call. If you change the dataset, seed schedule, or training protocol, rerun with a new cache. Resource units can be parameters, MACs, or measured latency; use a single deterministic cost callback or prefilter for multiple limits. Parameter count is not a direct RAM/latency guarantee.

## Statistical reporting

Use `summarize()` across R independently repeated full K-model estimates, rather than constructing variance CIs from raw error-rate standard errors. Small R gives weak uncertainty estimates; symmetric t intervals can extend below zero. The optional `predictive_dispersion()` recovers the mathematical CIFAR PoC proxies: confidence loss of ensemble mean and per-example probability dispersion. It is not equivalent to training loss or variance of error rates. Do not mix the two definitions across comparisons.

## Repository layout

- `bvibr/core.py`: constrained response selection, cache, trace, stopping.
- `bvibr/estimators.py`: empirical proxies and repeat-level summaries.
- `bvibr/models.py`: recovered TinyCNN architecture.
- `examples/toy.py`: explicit illustrative fixture, not evidence.
- `examples/cifar10.py`: newly implemented real-data training and search example.
- `tests/test_core.py`: CPU tests for constraints, estimator arithmetic, and model shape.
- `docs/`: developer handbook.

## Citation

Swarnava Dey, Pallab Dasgupta, Partha P. Chakrabarti. Bias–variance games for tiny model synthesis in resource-constrained Earth Observation systems. *Journal of Systems Architecture*, 2026, article 103769. https://doi.org/10.1016/j.sysarc.2026.103769

Before publishing, review release rights, choose an approved license, and decide whether to add validated EO adapters and reproducibility assets. No datasets, original checkpoints, private notebook paths or paper result tables are bundled in this reference package.

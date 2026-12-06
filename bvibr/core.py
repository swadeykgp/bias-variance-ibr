"""Discrete, budget-constrained architecture selection via objective responses."""
from dataclasses import dataclass
import math
from typing import Callable, Hashable, Iterable

@dataclass(frozen=True)
class Metrics:
    bias: float
    variance: float
    def __post_init__(self):
        if not all(math.isfinite(x) and x >= 0 for x in (self.bias, self.variance)):
            raise ValueError('metrics must be finite and nonnegative')

@dataclass(frozen=True)
class Step:
    current: Hashable
    bias_response: Hashable
    variance_response: Hashable
    selected: Hashable

@dataclass
class Result:
    selected: Hashable
    reason: str
    trace: list
    measured: dict


def search(candidates: Iterable[Hashable], evaluate: Callable, cost: Callable,
           budget: float, *, initial=None, eta=0.5, iterations=10,
           distance=None, neighbors=None) -> Result:
    """Each objective picks a best feasible neighbor; mediate using distance.

    eta weights proximity to bias response, not the raw loss scale. Each
    candidate is measured once per invocation. Stable = unchanged architecture,
    not Nash equilibrium. Cost must be deterministic and in the budget's units.
    """
    if not math.isfinite(budget) or budget < 0 or not 0 <= eta <= 1 or iterations < 1:
        raise ValueError('invalid budget, eta or iteration limit')
    keys = list(dict.fromkeys(candidates))
    costs = {a: float(cost(a)) for a in keys}
    if any(not math.isfinite(c) or c < 0 for c in costs.values()):
        raise ValueError('invalid cost')
    feasible = [a for a in keys if costs[a] <= budget]
    if not feasible:
        raise ValueError('no feasible architecture')
    rank = {a:i for i,a in enumerate(keys)}
    if initial is not None and initial not in feasible:
        raise ValueError('initial architecture must be feasible')
    current = initial if initial is not None else min(feasible,key=lambda a:(costs[a],rank[a]))
    if distance is None:
        distance = lambda a,b: float(a != b)
    measured = {}
    def metric(a):
        if a not in measured:
            m = evaluate(a)
            if not isinstance(m, Metrics): raise TypeError('evaluate must return Metrics')
            measured[a] = m
        return measured[a]
    trace=[]; seen={current}
    for _ in range(iterations):
        # Local response set, including incumbent, intersected with budget.
        allowed = set(neighbors(current)) if neighbors else set(feasible)
        pool = [a for a in feasible if a == current or a in allowed]
        for a in pool: metric(a)
        b=min(pool,key=lambda a:(metric(a).bias,costs[a],rank[a]))
        v=min(pool,key=lambda a:(metric(a).variance,costs[a],rank[a]))
        def mediation(a):
            ds = [float(distance(a,b)),float(distance(a,v))]
            if any(not math.isfinite(x) or x<0 for x in ds): raise ValueError('invalid distance')
            return (eta*ds[0]**2+(1-eta)*ds[1]**2, costs[a], rank[a])
        # Only consider non-dominated neighbors in bias, variance, and cost.
        def dominates(x,y):
            m,n=metric(x),metric(y)
            X=(m.bias,m.variance,costs[x]); Y=(n.bias,n.variance,costs[y])
            return all(i<=j for i,j in zip(X,Y)) and any(i<j for i,j in zip(X,Y))
        frontier=[a for a in pool if not any(dominates(x,a) for x in pool)]
        selected=min(frontier,key=mediation)
        trace.append(Step(current,b,v,selected))
        if selected==current: return Result(selected,'unchanged',trace,measured)
        if selected in seen: return Result(selected,'cycle',trace,measured)
        seen.add(selected); current=selected
    return Result(current,'iteration_limit',trace,measured)

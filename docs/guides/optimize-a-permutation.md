# Optimize a Permutation

Use `PermutationSpace` when each candidate is an ordering of `0..N-1`. This
guide configures a genetic algorithm for a small tour-cost problem.

## Define the tour objective

```python
from typing_extensions import override

from variopt import Objective, PermutationSpace, Problem, Study
from variopt.algorithms.population import (
    GAProfile,
    GeneticAlgorithmOptimizer,
    OrderCrossover,
    SwapMutation,
)
from variopt.evaluators import SequentialEvaluator


DISTANCES = [
    [0, 10, 15, 20],
    [10, 0, 35, 25],
    [15, 35, 0, 30],
    [20, 25, 30, 0],
]


class TourCostObjective(Objective[tuple[int, ...]]):
    @override
    def evaluate(self, candidate: tuple[int, ...]) -> float:
        total = 0.0
        for index in range(len(candidate)):
            next_index = (index + 1) % len(candidate)
            total += DISTANCES[candidate[index]][candidate[next_index]]
        return total
```

## Select permutation operators

Use crossover and mutation operators that preserve the permutation contract:

```python
space = PermutationSpace(size=4)

optimizer = GeneticAlgorithmOptimizer(
    space=space,
    population_size=20,
    crossover_operator=OrderCrossover(space=space),
    mutation_operator=SwapMutation(space=space),
    profile=GAProfile(
        crossover_probability=0.9,
        mutation_probability=0.3,
    ),
    random_state=0,
)
```

Generic numeric crossover can create duplicates or omit values and is therefore
not valid for this space. `OrderCrossover`, `SwapMutation`, and
`InversionMutation` preserve permutation candidates.

The following components reject a `PermutationSpace` with more than one
position, whether it is the whole space or nested in a record, tuple, or array:

- `DifferentialEvolutionOptimizer` and CSA's `DifferentialEvolutionVariation`
  raise `TypeError` at construction.
- The structured local-search kernels raise `TypeError` if any proposal in the
  batch enables search. A batch that explicitly disables search for every
  proposal still evaluates the original permutations.

## Run the study

```python
study = Study(
    problem=Problem(space=space, objective=TourCostObjective()),
    run_method=optimizer,
    evaluator=SequentialEvaluator[tuple[int, ...], tuple[int, ...]](),
)

result, _ = study.optimize(max_evaluations=200)
print(f"best tour: {result.best_observation.candidate}")
print(f"tour cost: {result.best_observation.value}")
```

The candidate remains a `tuple[int, ...]`; no vector decoding step is needed.
See [Population Algorithms](../concepts/population-algorithms.md) for the role
of genetic operators and [the population API](../reference/api/population.md)
for the complete public operator surface.

## Optimize several orderings with CSA

Use `CSAOptimizer.from_space_defaults()` when a record, tuple, or array
contains permutations. For example, schedule the same four jobs on two days.
Job 0 should run early on the first day and job 3 early on the second. Each
job that runs in the same time slot both days adds a penalty.

```python
from variopt import ArraySpace, PermutationSpace, Problem, Study
from variopt.algorithms.population import CSAOptimizer
from variopt.evaluators import SequentialEvaluator


def schedule_cost(days: tuple[tuple[int, ...], ...]) -> float:
    first, second = days
    repeated_slots = sum(a == b for a, b in zip(first, second, strict=True))
    return float(first.index(0) + second.index(3) + repeated_slots)


space = ArraySpace(PermutationSpace(4), length=2)
study = Study(
    problem=Problem(space=space, objective=schedule_cost),
    run_method=CSAOptimizer.from_space_defaults(
        space=space, bank_capacity=8, random_state=0
    ),
    evaluator=SequentialEvaluator(),
)
result, _ = study.optimize(max_evaluations=80)
print(result.best_observation.candidate)
```

CSA can change either day's ordering while keeping all four jobs in that
day. If you supply a schedule yourself, its operators must preserve each
permutation. See [CSA preset axes](../reference/presets-and-contracts.md#csa-preset-axes)
for how CSA selects edits.

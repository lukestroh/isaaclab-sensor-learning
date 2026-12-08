#!/usr/bin/env python3
"""
Genetic operators for the sensor-rig genome  [radius_idx, colat_idx, n_sensors, model_0, ..., model_{max_total-1}].

- Platform genes (radius, colatitude, sensor count) are ordinal: mutation steps them by +-1. Crossover swaps them
  between parents (uniform): with only ~5-20 values per gene, swapping keeps every child a recombination of its
  parents.
- Model genes are categorical (model on Lloyd site i): uniform crossover and random-reset mutation.
All randomness comes from pymoo's ``random_state`` so runs are reproducible from the seed.
"""
import numpy as np
from pymoo.core.crossover import Crossover
from pymoo.core.duplicate import ElementwiseDuplicateElimination
from pymoo.core.mutation import Mutation
from pymoo.core.repair import Repair
from pymoo.core.sampling import Sampling
from pymoo.core.variable import Real

from moo.rig_codec import N_PLATFORM_GENES, Genome, SearchSpace

RADIUS, COLAT, N_SENSORS = 0, 1, 2
# Operator settings (run_nsga2.py --crossover-prob etc.; stored in run.yaml "operators")
DEFAULT_OPERATORS = {
    "crossover_prob": 0.9,  # share of parent pairs crossed (the rest are copied, then mutated)
    "crossover_swap_prob": 0.5,  # uniform crossover: per-gene chance the children swap their parents' values
    "mutation_platform_prob": 0.3,  # per platform gene (radius, colatitude, count): chance of a +-1 step
    "mutation_model_rate": 1.0,  # expected model resets per child: each used site resets with rate / n_sensors
}


def _clip(X: np.ndarray, space: SearchSpace) -> np.ndarray:
    return np.clip(np.rint(X), space.xl, space.xu).astype(int)


class RigSampling(Sampling):
    """
    The initial population: every gene uniform over its range; seed genomes (``--seed-rigs``, none by default) then
    replace the first rows, one sampled rig each, so the population size (and the evaluation budget) is unchanged.
    Row order carries no meaning: selection draws random permutations.
    """

    def __init__(self, space: SearchSpace, seeds: list[np.ndarray] | None = None):
        super().__init__()
        self.space = space
        self.seeds = [np.asarray(s, dtype=int) for s in (seeds or [])]
        return

    def _do(self, problem, n_samples, *args, random_state=None, **kwargs):
        rng = random_state
        X = rng.integers(self.space.xl, self.space.xu + 1, size=(n_samples, self.space.n_var))
        for i, seed in enumerate(self.seeds[:n_samples]):
            X[i] = seed
        return _clip(X, self.space)


class RigCrossover(Crossover):
    """
    Two parents -> two children. With probability ``prob`` (pymoo applies it per pair) the pair is crossed by uniform
    crossover: each gene is swapped between the children with probability ``swap_prob``; otherwise the children are
    copies of the parents.
    """

    def __init__(self, space: SearchSpace, prob: float = DEFAULT_OPERATORS["crossover_prob"],
                 swap_prob: float = DEFAULT_OPERATORS["crossover_swap_prob"]):  # fmt: skip
        super().__init__(n_parents=2, n_offsprings=2, prob=prob)
        self.space = space
        self.swap_prob = swap_prob
        return

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        rng = random_state
        _, n_matings, n_var = X.shape
        swap = rng.random((n_matings, n_var)) < self.swap_prob
        children = X.copy()
        children[0][swap], children[1][swap] = X[1][swap], X[0][swap]
        return children


class RigMutation(Mutation):
    """
    Per child: each platform gene steps by +-1 with probability ``prob_platform``; each used model gene resets to a
    uniformly random model with probability ``model_rate / n_sensors`` (capped at 1), i.e. ``model_rate`` resets per
    child on average. At least one gene always changes.
    """

    def __init__(self, space: SearchSpace, prob_platform: float = DEFAULT_OPERATORS["mutation_platform_prob"],
                 model_rate: float = DEFAULT_OPERATORS["mutation_model_rate"], **kwargs):  # fmt: skip
        super().__init__(**kwargs)
        self.space = space
        self.prob_platform = prob_platform
        self.model_rate = model_rate
        return

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        rng = random_state
        X = X.astype(int).copy()
        n_models = len(self.space.allowed_models)
        for x in X:
            before = x.copy()
            for gene in (RADIUS, COLAT, N_SENSORS):
                if rng.random() < self.prob_platform:
                    x[gene] += rng.choice((-1, 1))
            if n_models > 1:
                n_used = int(np.clip(x[N_SENSORS], self.space.min_total, self.space.max_total))
                p_reset = min(1.0, self.model_rate / n_used)
                for site in range(n_used):
                    if rng.random() < p_reset:
                        x[N_PLATFORM_GENES + site] = rng.integers(0, n_models)
            x[:] = _clip(x, self.space)
            if Genome.from_x(x, self.space).canonical() == Genome.from_x(before, self.space).canonical():
                self._force_change(x, rng)
        return X

    def _force_change(self, x: np.ndarray, rng) -> None:
        """Step one platform gene that can move (keeps mutation from returning the parent unchanged)."""
        for gene in rng.permutation([RADIUS, COLAT, N_SENSORS]):
            options = [x[gene] + d for d in (-1, 1) if self.space.xl[gene] <= x[gene] + d <= self.space.xu[gene]]
            if options:
                x[gene] = rng.choice(options)
                return
        return


class RigRepair(Repair):
    """Round and clip every gene to its bounds (also enforces the hard sensor-count bounds)."""

    def __init__(self, space: SearchSpace):
        super().__init__()
        self.space = space
        return

    def _do(self, problem, X, **kwargs):
        return _clip(X, self.space)


class RigDuplicateElimination(ElementwiseDuplicateElimination):
    """Two genomes are the same rig when their canonical forms match (unused model genes are ignored)."""

    def __init__(self, space: SearchSpace):
        super().__init__()
        self.space = space
        return

    def is_equal(self, a, b) -> bool:
        return Genome.from_x(a.X, self.space).canonical() == Genome.from_x(b.X, self.space).canonical()


def operator_settings(overrides: dict | None = None) -> dict:
    """DEFAULT_OPERATORS with ``overrides`` (None values ignored), validated: probabilities in [0, 1], rate >= 0."""
    unknown = set(overrides or {}) - set(DEFAULT_OPERATORS)
    if unknown:
        raise ValueError(f"unknown operator settings {sorted(unknown)}")
    settings = {**DEFAULT_OPERATORS, **{k: v for k, v in (overrides or {}).items() if v is not None}}
    for key in ("crossover_prob", "crossover_swap_prob", "mutation_platform_prob"):
        if not 0.0 <= settings[key] <= 1.0:
            raise ValueError(f"{key} must be in [0, 1], got {settings[key]}")
    if settings["mutation_model_rate"] < 0.0:
        raise ValueError(f"mutation_model_rate must be >= 0, got {settings['mutation_model_rate']}")
    return {k: float(v) for k, v in settings.items()}


def apply_operator_settings(crossover: RigCrossover, mutation: RigMutation, settings: dict) -> None:
    """Set the operators' rates from a run's settings (on --resume, run.yaml is authoritative over the checkpoint)."""
    crossover.prob = Real(settings["crossover_prob"], bounds=(0.5, 1.0), strict=(0.0, 1.0))
    crossover.swap_prob = settings["crossover_swap_prob"]
    mutation.prob_platform = settings["mutation_platform_prob"]
    mutation.model_rate = settings["mutation_model_rate"]
    return

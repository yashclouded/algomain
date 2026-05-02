"""
Genome representation, mutation, and crossover.

The genome has two parts:
1. **Trait genes** — 12 float values controlling organism properties
2. **Neural network weights** — 70 floats encoding the brain

v3 — 12 genes including membrane_thickness, toxicity, fertility, heat_tolerance
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict

from src.neural_net import TOTAL_WEIGHTS, create_random_weights

# ── Gene index constants ──────────────────────────────────
GENE_SPEED = 0
GENE_VISION = 1
GENE_METABOLISM = 2
GENE_REPRO_THRESHOLD = 3
GENE_MUTATION_RATE = 4
GENE_LIFESPAN = 5
GENE_SIZE = 6
GENE_AGGRESSION = 7
GENE_MEMBRANE = 8
GENE_TOXICITY = 9
GENE_FERTILITY = 10
GENE_HEAT_TOLERANCE = 11

GENE_NAMES: List[str] = [
    "speed",
    "vision_radius",
    "metabolism_rate",
    "reproduction_threshold",
    "mutation_rate",
    "lifespan_base",
    "size",
    "aggression",
    "membrane_thickness",
    "toxicity",
    "fertility",
    "heat_tolerance",
]

NUM_GENES = len(GENE_NAMES)


@dataclass
class Genome:
    """
    Structured genome with trait genes + neural network weights.
    """

    genes: np.ndarray = field(default_factory=lambda: np.zeros(NUM_GENES, dtype=np.float64))
    nn_weights: np.ndarray = field(default_factory=lambda: np.zeros(TOTAL_WEIGHTS, dtype=np.float64))
    mutation_load: int = 0

    # ── Gene accessors ────────────────────────────────────

    @property
    def speed(self) -> float:
        return float(self.genes[GENE_SPEED])

    @property
    def vision_radius(self) -> float:
        return float(self.genes[GENE_VISION])

    @property
    def metabolism_rate(self) -> float:
        return float(self.genes[GENE_METABOLISM])

    @property
    def reproduction_threshold(self) -> float:
        return float(self.genes[GENE_REPRO_THRESHOLD])

    @property
    def mutation_rate(self) -> float:
        return float(self.genes[GENE_MUTATION_RATE])

    @property
    def lifespan_base(self) -> float:
        return float(self.genes[GENE_LIFESPAN])

    @property
    def size(self) -> float:
        return float(self.genes[GENE_SIZE])

    @property
    def aggression(self) -> float:
        return float(self.genes[GENE_AGGRESSION])

    @property
    def membrane_thickness(self) -> float:
        return float(self.genes[GENE_MEMBRANE])

    @property
    def toxicity(self) -> float:
        return float(self.genes[GENE_TOXICITY])

    @property
    def fertility(self) -> float:
        return float(self.genes[GENE_FERTILITY])

    @property
    def heat_tolerance(self) -> float:
        return float(self.genes[GENE_HEAT_TOLERANCE])

    def copy(self) -> "Genome":
        """Return a deep copy."""
        return Genome(
            genes=self.genes.copy(),
            nn_weights=self.nn_weights.copy(),
            mutation_load=self.mutation_load,
        )


# ── Factory ───────────────────────────────────────────────

def create_default_genome(gene_specs: Dict[str, Tuple[float, float, float]]) -> Genome:
    """Create a genome with default trait values and random NN weights."""
    genes = np.array(
        [gene_specs[name][0] for name in GENE_NAMES],
        dtype=np.float64,
    )
    rng = np.random.default_rng()
    return Genome(genes=genes, nn_weights=create_random_weights(rng), mutation_load=0)


def create_random_genome(
    gene_specs: Dict[str, Tuple[float, float, float]],
    rng: np.random.Generator | None = None,
) -> Genome:
    """Create a genome with random trait genes and random NN weights."""
    if rng is None:
        rng = np.random.default_rng()

    genes = np.array(
        [rng.uniform(gene_specs[name][1], gene_specs[name][2]) for name in GENE_NAMES],
        dtype=np.float64,
    )
    return Genome(genes=genes, nn_weights=create_random_weights(rng), mutation_load=0)


# ── Mutation ──────────────────────────────────────────────

def _get_ranges(gene_specs: Dict[str, Tuple[float, float, float]]) -> Tuple[np.ndarray, np.ndarray]:
    """Extract min and max arrays from gene_specs."""
    mins = np.array([gene_specs[n][1] for n in GENE_NAMES], dtype=np.float64)
    maxs = np.array([gene_specs[n][2] for n in GENE_NAMES], dtype=np.float64)
    return mins, maxs


def mutate_traits(
    genes: np.ndarray,
    mutation_rate: float,
    gene_specs: Dict[str, Tuple[float, float, float]],
    rng: np.random.Generator,
) -> np.ndarray:
    """Mutate trait genes with Gaussian drift + rare jump mutation."""
    mins, maxs = _get_ranges(gene_specs)
    ranges = maxs - mins

    # Gaussian drift
    drift_mask = rng.random(NUM_GENES) < mutation_rate
    if drift_mask.any():
        noise = rng.normal(0.0, 0.05 * ranges)
        genes[drift_mask] += noise[drift_mask]

    # Jump mutation (rare)
    jump_mask = rng.random(NUM_GENES) < (mutation_rate * 0.1)
    if jump_mask.any():
        genes[jump_mask] = rng.uniform(mins[jump_mask], maxs[jump_mask])

    # Clamp
    np.clip(genes, mins, maxs, out=genes)
    return genes


def mutate_nn_weights(
    weights: np.ndarray,
    weight_mut_rate: float,
    weight_mut_std: float,
    weight_range: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mutate neural network weights with Gaussian perturbation."""
    mask = rng.random(len(weights)) < weight_mut_rate
    if mask.any():
        weights[mask] += rng.normal(0.0, weight_mut_std, mask.sum())
    np.clip(weights, -weight_range, weight_range, out=weights)
    return weights


def mutate(
    genome: Genome,
    gene_specs: Dict[str, Tuple[float, float, float]],
    rng: np.random.Generator,
    nn_weight_mut_rate: float = 0.12,
    nn_weight_mut_std: float = 0.25,
    nn_weight_range: float = 3.0,
) -> Genome:
    """Mutate both trait genes and neural network weights."""
    child = genome.copy()
    mut_rate = child.mutation_rate

    child.genes = mutate_traits(child.genes, mut_rate, gene_specs, rng)
    child.nn_weights = mutate_nn_weights(
        child.nn_weights, nn_weight_mut_rate, nn_weight_mut_std, nn_weight_range, rng
    )

    return child


# ── Crossover ─────────────────────────────────────────────

def crossover(
    parent_a: Genome,
    parent_b: Genome,
    rng: np.random.Generator,
) -> Genome:
    """Single-point crossover of traits + uniform crossover of NN weights."""
    split = rng.integers(1, NUM_GENES)
    genes = np.concatenate([parent_a.genes[:split], parent_b.genes[split:]])

    mask = rng.random(TOTAL_WEIGHTS) < 0.5
    nn_weights = np.where(mask, parent_a.nn_weights, parent_b.nn_weights)

    load = (parent_a.mutation_load + parent_b.mutation_load) // 2 + 1

    return Genome(genes=genes, nn_weights=nn_weights, mutation_load=load)


def self_crossover(
    parent: Genome,
    gene_specs: Dict[str, Tuple[float, float, float]],
    rng: np.random.Generator,
    nn_weight_mut_rate: float = 0.12,
    nn_weight_mut_std: float = 0.25,
    nn_weight_range: float = 3.0,
) -> Genome:
    """Asexual reproduction: copy + mutate + increment load."""
    child = parent.copy()
    child.mutation_load = parent.mutation_load + 1
    child = mutate(child, gene_specs, rng, nn_weight_mut_rate, nn_weight_mut_std, nn_weight_range)
    return child


# ── Genome distance (for species clustering) ─────────────

def genome_distance(a: Genome, b: Genome, gene_specs: Dict[str, Tuple[float, float, float]]) -> float:
    """Normalised Euclidean distance between two genomes (trait genes only)."""
    mins, maxs = _get_ranges(gene_specs)
    ranges = maxs - mins
    ranges[ranges == 0] = 1.0
    norm_a = (a.genes - mins) / ranges
    norm_b = (b.genes - mins) / ranges
    return float(np.linalg.norm(norm_a - norm_b))

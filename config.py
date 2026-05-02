"""
Configuration dataclass for the ALife simulation engine.
All tuneable parameters are defined here with sensible defaults.

v3 — Rebalanced for harder survival, more death pressure, more random traits.
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class SimConfig:
    """Central configuration for the simulation."""

    # ── World ──────────────────────────────────────────────
    world_width: int = 1200
    world_height: int = 800

    # ── Population ─────────────────────────────────────────
    initial_population: int = 120
    max_population: int = 500          # hard cap

    # ── Food ───────────────────────────────────────────────
    food_spawn_rate: float = 6.0
    max_food: int = 500
    food_energy: float = 18.0          # energy per food item
    corpse_food_value: float = 10.0

    # ── Simulation timing ──────────────────────────────────
    tick_delay_ms: int = 5             # ms between ticks
    gui_update_interval_ms: int = 120  # ms between GUI canvas redraws
    graph_update_interval_ms: int = 600
    analytics_sample_rate: int = 10

    # ── Genetics defaults ──────────────────────────────────
    base_mutation_rate: float = 0.06

    # ── Gene definitions ───────────────────────────────────
    # Each gene: (default_value, min, max)
    # 12 GENES — including weirder biological traits
    gene_specs: Dict[str, Tuple[float, float, float]] = field(
        default_factory=lambda: {
            # Movement & perception
            "speed":                    (1.0,  0.2,  3.5),
            "vision_radius":            (50.0, 20.0, 80.0),
            # Energy & survival
            "metabolism_rate":          (0.8,  0.3,  2.5),
            "reproduction_threshold":   (40.0, 30.0, 70.0),
            "mutation_rate":            (0.06, 0.005, 0.15),
            "lifespan_base":            (500.0, 100.0, 1200.0),
            # Morphology
            "size":                     (1.0,  0.3,  3.0),
            "aggression":              (0.0,  -1.0, 1.0),
            # Weird biological traits
            "membrane_thickness":       (0.5,  0.1,  1.5),    # defense vs cannibalism
            "toxicity":                 (0.0,  0.0,  1.0),    # poison — damages attacker
            "fertility":               (1.0,  0.3,  2.0),    # energy transfer efficiency
            "heat_tolerance":           (0.5,  0.0,  1.0),    # survival in hot zones
        }
    )

    # ── Organism defaults ──────────────────────────────────
    initial_energy: float = 80.0
    reproduction_energy_transfer: float = 0.50  # 50% energy given to child
    movement_energy_factor: float = 0.6         # cost = speed * metabolism * factor
    eating_distance_factor: float = 2.0
    base_existence_cost: float = 0.03           # flat energy drain per tick
    size_energy_multiplier: float = 0.03        # bigger = more expensive
    min_speed_factor: float = 0.10

    # ── Aging parameters ───────────────────────────────────
    mutation_load_decay: float = 0.025          # lifespan reduction per mutation load
    aging_safe_ratio: float = 0.5               # death risk starts earlier
    aging_death_coefficient: float = 3.0        # steeper death curve

    # ── Environmental hazards ──────────────────────────────
    disease_chance: float = 0.002               # random disease per tick per organism
    disease_energy_drain: float = 8.0           # energy lost to disease
    radiation_zone_chance: float = 0.001        # random radiation damage
    radiation_damage: float = 5.0

    # ── Species clustering ─────────────────────────────────
    species_update_interval: int = 50
    species_distance_threshold: float = 0.3

    # ── Cannibalism ────────────────────────────────────────
    cannibalism_energy_ratio: float = 2.0       # attacker needs 2× victim's energy
    cannibalism_energy_gain: float = 0.4        # fraction of victim's energy gained
    cannibalism_distance: float = 8.0
    attack_energy_cost: float = 3.0             # attacking costs energy even if failed

    # ── Sexual reproduction ────────────────────────────────
    mating_distance: float = 10.0
    mating_genome_similarity: float = 0.6
    mating_cooldown: int = 80                   # longer cooldown
    asexual_cooldown: int = 40                  # cooldown for asexual too

    # ── Neural network ─────────────────────────────────────
    nn_weight_mutation_rate: float = 0.12
    nn_weight_mutation_std: float = 0.25
    nn_weight_range: float = 3.0

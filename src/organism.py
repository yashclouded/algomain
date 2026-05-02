"""
Organism logic — neural-net-driven behaviour, aging, reproduction, cannibalism.

v3 — Much harder survival: existence tax, size-based costs, disease,
     toxicity defense, membrane defense, fertility-based reproduction.
     Organisms MUST move (min speed), reproduction has cooldowns.
"""

from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, List, Tuple

from src.genome import (
    Genome,
    self_crossover,
    crossover,
    mutate,
    GENE_SPEED,
    GENE_VISION,
    GENE_METABOLISM,
    GENE_REPRO_THRESHOLD,
    GENE_LIFESPAN,
    GENE_SIZE,
    GENE_AGGRESSION,
    GENE_MEMBRANE,
    GENE_TOXICITY,
    GENE_FERTILITY,
    GENE_HEAT_TOLERANCE,
)
from src.neural_net import (
    weights_to_nn,
    NeuralNet,
    OUT_MOVE_ANGLE,
    OUT_SPEED_FACTOR,
    OUT_AGGRESSION,
    OUT_MATE_DESIRE,
)

if TYPE_CHECKING:
    from src.environment import Environment
    from config import SimConfig


# ── Death causes ──────────────────────────────────────────
DEATH_STARVATION = "starvation"
DEATH_OLD_AGE = "old_age"
DEATH_EATEN = "eaten"
DEATH_CANNIBALIZED = "cannibalized"
DEATH_DISEASE = "disease"
DEATH_RADIATION = "radiation"
DEATH_TOXIN = "toxin"


# Global organism ID counter
_next_id: int = 0


def _new_id() -> int:
    global _next_id
    _next_id += 1
    return _next_id


def reset_id_counter() -> None:
    global _next_id
    _next_id = 0


@dataclass
class Organism:
    """A single organism with a neural network brain."""

    genome: Genome
    x: float
    y: float
    energy: float = 40.0
    age: int = 0
    generation: int = 0
    alive: bool = True
    species_id: int = 0
    id: int = field(default_factory=_new_id)

    # Death tracking
    death_cause: Optional[str] = None
    kills: int = 0

    # Cooldowns
    _mate_cooldown: int = 0
    _repro_cooldown: int = 0

    # Cached neural net
    _brain: Optional[NeuralNet] = field(default=None, repr=False)
    _nn_outputs: Optional[np.ndarray] = field(default=None, repr=False)
    _dir_x: float = field(default=0.0, repr=False)
    _dir_y: float = field(default=0.0, repr=False)

    def __post_init__(self) -> None:
        self._brain = weights_to_nn(self.genome.nn_weights)

    # ── Genome-derived properties ─────────────────────────

    @property
    def speed(self) -> float:
        return self.genome.speed

    @property
    def vision_radius(self) -> float:
        return self.genome.vision_radius

    @property
    def metabolism_rate(self) -> float:
        return self.genome.metabolism_rate

    @property
    def reproduction_threshold(self) -> float:
        return self.genome.reproduction_threshold

    @property
    def lifespan_base(self) -> float:
        return self.genome.lifespan_base

    @property
    def size(self) -> float:
        return self.genome.size

    @property
    def aggression(self) -> float:
        return self.genome.aggression

    @property
    def membrane_thickness(self) -> float:
        return self.genome.membrane_thickness

    @property
    def toxicity(self) -> float:
        return self.genome.toxicity

    @property
    def fertility(self) -> float:
        return self.genome.fertility

    @property
    def heat_tolerance(self) -> float:
        return self.genome.heat_tolerance

    @property
    def effective_lifespan(self) -> float:
        """Lifespan reduced by mutation load."""
        decay = max(0.1, 1.0 - 0.025 * self.genome.mutation_load)
        return self.lifespan_base * decay

    # ── Neural net sensing & decision ─────────────────────

    def think(
        self,
        nearest_food: Optional[Tuple[float, float, float]],
        nearest_org: Optional["Organism"],
        config: "SimConfig",
    ) -> np.ndarray:
        """Run the neural network on sensory inputs."""
        inputs = np.zeros(6, dtype=np.float64)
        vision = self.vision_radius

        if nearest_food is not None:
            fx, fy, _ = nearest_food
            dx = fx - self.x
            dy = fy - self.y
            dx -= config.world_width * round(dx / config.world_width)
            dy -= config.world_height * round(dy / config.world_height)
            dist = math.sqrt(dx * dx + dy * dy)
            inputs[0] = min(1.0, dist / vision)
            inputs[1] = math.atan2(dy, dx) / math.pi
        else:
            inputs[0] = 1.0
            inputs[1] = 0.0

        if nearest_org is not None:
            dx = nearest_org.x - self.x
            dy = nearest_org.y - self.y
            dx -= config.world_width * round(dx / config.world_width)
            dy -= config.world_height * round(dy / config.world_height)
            dist = math.sqrt(dx * dx + dy * dy)
            inputs[2] = min(1.0, dist / vision)
            inputs[3] = math.atan2(dy, dx) / math.pi
            my_energy = max(0.1, self.energy)
            energy_ratio = min(3.0, nearest_org.energy / my_energy)
            inputs[4] = energy_ratio / 3.0
        else:
            inputs[2] = 1.0
            inputs[3] = 0.0
            inputs[4] = 0.5

        inputs[5] = min(2.0, self.energy / max(1.0, self.reproduction_threshold)) / 2.0

        self._nn_outputs = self._brain.forward(inputs)
        return self._nn_outputs

    def move_from_nn(self, config: "SimConfig") -> None:
        """Move based on neural net outputs. Minimum speed enforced."""
        if self._nn_outputs is None:
            return

        angle = self._nn_outputs[OUT_MOVE_ANGLE] * math.pi
        speed_factor = (self._nn_outputs[OUT_SPEED_FACTOR] + 1.0) / 2.0

        # ENFORCE minimum speed — no sitting still to cheat death
        speed_factor = max(config.min_speed_factor, speed_factor)

        nn_dx = math.cos(angle)
        nn_dy = math.sin(angle)
        self._dir_x = 0.6 * self._dir_x + 0.4 * nn_dx
        self._dir_y = 0.6 * self._dir_y + 0.4 * nn_dy
        mag = math.sqrt(self._dir_x ** 2 + self._dir_y ** 2)
        if mag > 0:
            self._dir_x /= mag
            self._dir_y /= mag

        step = self.speed * speed_factor
        self.x += self._dir_x * step
        self.y += self._dir_y * step

        # Toroidal wrapping
        self.x %= config.world_width
        self.y %= config.world_height

        # Movement cost: speed × metabolism × factor × size penalty
        cost = step * self.metabolism_rate * config.movement_energy_factor
        cost *= (0.8 + 0.2 * self.size)  # bigger organisms pay more
        self.energy -= cost

    @property
    def wants_to_attack(self) -> bool:
        if self._nn_outputs is None:
            return False
        return float(self._nn_outputs[OUT_AGGRESSION]) > 0.3 and self.aggression > 0.0

    @property
    def wants_to_mate(self) -> bool:
        if self._nn_outputs is None:
            return False
        return float(self._nn_outputs[OUT_MATE_DESIRE]) > 0.0

    @property
    def wants_to_flee(self) -> bool:
        if self._nn_outputs is None:
            return False
        return float(self._nn_outputs[OUT_AGGRESSION]) < -0.3

    # ── Food sensing ──────────────────────────────────────

    def sense_nearest_food(
        self, food_positions: np.ndarray, food_alive: np.ndarray,
        world_w: float, world_h: float,
    ) -> Optional[Tuple[float, float, int]]:
        if len(food_positions) == 0:
            return None
        alive_mask = food_alive
        if not alive_mask.any():
            return None

        alive_indices = np.where(alive_mask)[0]
        fx = food_positions[alive_indices, 0]
        fy = food_positions[alive_indices, 1]

        dx = fx - self.x
        dy = fy - self.y
        dx = dx - world_w * np.round(dx / world_w)
        dy = dy - world_h * np.round(dy / world_h)
        dists = np.sqrt(dx * dx + dy * dy)

        within = dists <= self.vision_radius
        if not within.any():
            return None

        best = np.argmin(dists[within])
        idx = alive_indices[np.where(within)[0][best]]
        return (float(food_positions[idx, 0]), float(food_positions[idx, 1]), int(idx))

    def sense_nearest_organism(
        self, nearby: List["Organism"], world_w: float, world_h: float,
    ) -> Optional["Organism"]:
        best_dist = float("inf")
        best_org = None
        for other in nearby:
            if other.id == self.id or not other.alive:
                continue
            dx = other.x - self.x
            dy = other.y - self.y
            dx -= world_w * round(dx / world_w)
            dy -= world_h * round(dy / world_h)
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < best_dist and dist <= self.vision_radius:
                best_dist = dist
                best_org = other
        return best_org

    # ── Eating ────────────────────────────────────────────

    def try_eat(
        self, food_positions: np.ndarray, food_alive: np.ndarray,
        config: "SimConfig",
    ) -> bool:
        if len(food_positions) == 0:
            return False
        alive_indices = np.where(food_alive)[0]
        if len(alive_indices) == 0:
            return False

        fx = food_positions[alive_indices, 0]
        fy = food_positions[alive_indices, 1]
        dx = fx - self.x
        dy = fy - self.y
        dx -= config.world_width * np.round(dx / config.world_width)
        dy -= config.world_height * np.round(dy / config.world_height)
        dists = np.sqrt(dx * dx + dy * dy)

        eat_dist = self.size * config.eating_distance_factor
        within = dists <= eat_dist
        if not within.any():
            return False

        best = np.argmin(dists[within])
        idx = alive_indices[np.where(within)[0][best]]
        food_alive[idx] = False
        self.energy += config.food_energy
        return True

    # ── Cannibalism ───────────────────────────────────────

    def can_cannibalize(self, victim: "Organism", config: "SimConfig") -> bool:
        if not victim.alive or victim.id == self.id:
            return False
        if self.energy < config.cannibalism_energy_ratio * victim.energy:
            return False
        dx = victim.x - self.x
        dy = victim.y - self.y
        dx -= config.world_width * round(dx / config.world_width)
        dy -= config.world_height * round(dy / config.world_height)
        dist = math.sqrt(dx * dx + dy * dy)
        return dist <= config.cannibalism_distance

    def cannibalize(self, victim: "Organism", config: "SimConfig") -> float:
        """
        Eat another organism. Returns toxin damage taken by attacker.
        
        - Membrane reduces energy gained by attacker
        - Toxicity damages the attacker
        """
        # Membrane defense: reduces energy gained
        defense = max(0.1, 1.0 - victim.membrane_thickness * 0.4)
        energy_gained = victim.energy * config.cannibalism_energy_gain * defense
        self.energy += energy_gained

        # Attack costs energy
        self.energy -= config.attack_energy_cost

        # Toxin damage to attacker!
        toxin_damage = victim.toxicity * 15.0
        self.energy -= toxin_damage

        self.kills += 1
        victim.alive = False
        victim.death_cause = DEATH_CANNIBALIZED

        return toxin_damage

    # ── Metabolism & aging ────────────────────────────────

    def metabolise(self, config: "SimConfig") -> None:
        """
        Per-tick metabolism cost:
        1. Base existence cost (just being alive costs energy)
        2. Metabolism rate cost
        3. Size maintenance cost (bigger = more expensive)
        4. Vision cost (better eyes = more brain power)
        5. Toxicity maintenance cost (producing poison is expensive)
        """
        # 1. Flat existence tax
        cost = config.base_existence_cost

        # 2. Metabolism base
        cost += self.metabolism_rate * 0.08

        # 3. Size maintenance
        cost += self.size * config.size_energy_multiplier

        # 4. Vision upkeep
        cost += self.vision_radius * 0.001

        # 5. Toxin production cost
        cost += self.toxicity * 0.04

        self.energy -= cost

    def age_tick(self, rng: np.random.Generator, config: "SimConfig") -> None:
        """Advance age with AGGRESSIVE death curve."""
        self.age += 1
        eff_lifespan = self.effective_lifespan

        if eff_lifespan <= 0:
            self.alive = False
            self.death_cause = DEATH_OLD_AGE
            return

        age_ratio = self.age / eff_lifespan

        # Hard death at max age
        if age_ratio >= 1.0:
            self.alive = False
            self.death_cause = DEATH_OLD_AGE
            return

        # Death risk starts earlier (50% of lifespan) and climbs steeper
        if age_ratio > config.aging_safe_ratio:
            overage = age_ratio - config.aging_safe_ratio
            death_prob = (overage ** 2) * config.aging_death_coefficient
            if rng.random() < death_prob:
                self.alive = False
                self.death_cause = DEATH_OLD_AGE

    def check_energy_death(self) -> None:
        if self.energy <= 0:
            self.alive = False
            self.death_cause = DEATH_STARVATION

    def suffer_disease(self, rng: np.random.Generator, config: "SimConfig") -> None:
        """Random disease chance each tick. Bigger organisms more susceptible."""
        disease_chance = config.disease_chance * (0.5 + 0.5 * self.size)
        if rng.random() < disease_chance:
            # Heat tolerance provides some disease resistance
            resistance = self.heat_tolerance * 0.5
            damage = config.disease_energy_drain * (1.0 - resistance)
            self.energy -= max(1.0, damage)
            if self.energy <= 0:
                self.alive = False
                self.death_cause = DEATH_DISEASE

    def suffer_radiation(self, rng: np.random.Generator, config: "SimConfig") -> None:
        """Random radiation damage. Heat tolerance helps."""
        if rng.random() < config.radiation_zone_chance:
            resistance = self.heat_tolerance * 0.6
            damage = config.radiation_damage * (1.0 - resistance)
            self.energy -= max(0.5, damage)
            if self.energy <= 0:
                self.alive = False
                self.death_cause = DEATH_RADIATION

    # ── Cooldowns ─────────────────────────────────────────

    def tick_cooldowns(self) -> None:
        if self._mate_cooldown > 0:
            self._mate_cooldown -= 1
        if self._repro_cooldown > 0:
            self._repro_cooldown -= 1

    # ── Sexual reproduction ───────────────────────────────

    def can_mate_with(self, other: "Organism", config: "SimConfig") -> bool:
        if not other.alive or other.id == self.id:
            return False
        if self._mate_cooldown > 0 or other._mate_cooldown > 0:
            return False
        if self.energy < self.reproduction_threshold:
            return False
        if other.energy < other.reproduction_threshold:
            return False

        dx = other.x - self.x
        dy = other.y - self.y
        dx -= config.world_width * round(dx / config.world_width)
        dy -= config.world_height * round(dy / config.world_height)
        dist = math.sqrt(dx * dx + dy * dy)
        if dist > config.mating_distance:
            return False

        from src.genome import genome_distance
        gdist = genome_distance(self.genome, other.genome, config.gene_specs)
        if gdist > config.mating_genome_similarity:
            return False

        return True

    def mate_with(
        self, other: "Organism", config: "SimConfig", rng: np.random.Generator,
    ) -> "Organism":
        """Sexual reproduction — expensive for both parents."""
        child_genome = crossover(self.genome, other.genome, rng)
        child_genome = mutate(
            child_genome, config.gene_specs, rng,
            config.nn_weight_mutation_rate, config.nn_weight_mutation_std,
            config.nn_weight_range,
        )

        # Fertility gene affects how much energy transfers to child
        avg_fertility = (self.fertility + other.fertility) / 2.0
        transfer_rate = config.reproduction_energy_transfer * avg_fertility

        self_transfer = self.energy * transfer_rate * 0.5
        other_transfer = other.energy * transfer_rate * 0.5
        self.energy -= self_transfer
        other.energy -= other_transfer
        self.genome.mutation_load += 1
        other.genome.mutation_load += 1

        self._mate_cooldown = config.mating_cooldown
        other._mate_cooldown = config.mating_cooldown

        child = Organism(
            genome=child_genome,
            x=(self.x + rng.normal(0, 5)) % config.world_width,
            y=(self.y + rng.normal(0, 5)) % config.world_height,
            energy=self_transfer + other_transfer,
            age=0,
            generation=max(self.generation, other.generation) + 1,
            alive=True,
        )
        return child

    # ── Asexual reproduction ──────────────────────────────

    def can_reproduce(self) -> bool:
        return self.alive and self.energy >= self.reproduction_threshold and self._repro_cooldown <= 0

    def reproduce(self, config: "SimConfig", rng: np.random.Generator) -> "Organism":
        """Asexual reproduction — also expensive."""
        child_genome = self_crossover(
            self.genome, config.gene_specs, rng,
            config.nn_weight_mutation_rate, config.nn_weight_mutation_std,
            config.nn_weight_range,
        )

        transfer_rate = config.reproduction_energy_transfer * self.fertility
        energy_transfer = self.energy * transfer_rate
        self.energy -= energy_transfer
        self.genome.mutation_load += 1
        self._repro_cooldown = config.asexual_cooldown

        child = Organism(
            genome=child_genome,
            x=(self.x + rng.normal(0, 5)) % config.world_width,
            y=(self.y + rng.normal(0, 5)) % config.world_height,
            energy=energy_transfer,
            age=0,
            generation=self.generation + 1,
            alive=True,
        )
        return child

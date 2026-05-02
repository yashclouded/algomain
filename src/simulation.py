"""
Simulation engine — main loop with neural net decisions, sexual reproduction,
cannibalism, disease, radiation, and death consequences.

v3 — Much harder survival, proper death tracking, population control.
"""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np

from config import SimConfig
from src.genome import create_random_genome
from src.organism import Organism, reset_id_counter
from src.environment import Environment, create_environment
from src.analytics import Analytics, TickMetrics


class Simulation:
    """Core simulation engine."""

    def __init__(self, config: SimConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng()

        self.environment: Environment = create_environment(config)

        reset_id_counter()
        self.organisms: List[Organism] = []
        self._init_population()

        self.analytics = Analytics(config)

        self.tick: int = 0
        self._births_this_tick: int = 0
        self._deaths_this_tick: int = 0
        self._kills_this_tick: int = 0
        self._matings_this_tick: int = 0

        self.latest_metrics: Optional[TickMetrics] = None

    def _init_population(self) -> None:
        for _ in range(self.config.initial_population):
            genome = create_random_genome(self.config.gene_specs, self.rng)
            x = self.rng.uniform(0, self.config.world_width)
            y = self.rng.uniform(0, self.config.world_height)
            org = Organism(
                genome=genome, x=x, y=y,
                energy=self.config.initial_energy,
            )
            self.organisms.append(org)

    def step(self) -> TickMetrics:
        """Execute a single simulation tick."""
        self.tick += 1
        self._births_this_tick = 0
        self._deaths_this_tick = 0
        self._kills_this_tick = 0
        self._matings_this_tick = 0

        config = self.config
        rng = self.rng
        env = self.environment

        # 1. Spawn food
        env.spawn_food(config, rng)

        # 2. Rebuild spatial index
        env.rebuild_spatial_index(self.organisms)

        # 3. Organism actions: sense → think → move → metabolise → eat → disease → age
        for org in self.organisms:
            if not org.alive:
                continue

            org.tick_cooldowns()

            # Sense food
            nearest_food = org.sense_nearest_food(
                env.food_positions, env.food_alive, env.width, env.height,
            )

            # Sense nearest organism
            nearby = env.get_nearby_organisms(org.x, org.y)
            nearest_org = org.sense_nearest_organism(nearby, env.width, env.height)

            # Think (neural net)
            org.think(nearest_food, nearest_org, config)

            # Move
            org.move_from_nn(config)

            # Metabolise (MUCH more expensive now)
            org.metabolise(config)

            # Try eat food
            org.try_eat(env.food_positions, env.food_alive, config)

            # Random disease
            org.suffer_disease(rng, config)

            # Random radiation
            org.suffer_radiation(rng, config)

            # Age (more aggressive death curve)
            org.age_tick(rng, config)

            # Energy death
            org.check_energy_death()

        # 4. Cannibalism pass
        for org in self.organisms:
            if not org.alive or not org.wants_to_attack:
                continue

            nearby = env.get_nearby_organisms(org.x, org.y)
            for target in nearby:
                if not target.alive or target.id == org.id:
                    continue
                if org.can_cannibalize(target, config):
                    toxin_dmg = org.cannibalize(target, config)
                    self._kills_this_tick += 1
                    # Check if attacker died from toxin
                    if org.energy <= 0:
                        org.alive = False
                        org.death_cause = "toxin"
                    break

        # 5. Sexual reproduction
        mated_set: set = set()
        birth_queue: List[Organism] = []

        for org in self.organisms:
            if not org.alive or not org.wants_to_mate:
                continue
            if org.id in mated_set:
                continue
            if len(self.organisms) + len(birth_queue) >= config.max_population:
                break

            nearby = env.get_nearby_organisms(org.x, org.y)
            for partner in nearby:
                if partner.id == org.id or partner.id in mated_set:
                    continue
                if not partner.alive:
                    continue
                if org.can_mate_with(partner, config):
                    child = org.mate_with(partner, config, rng)
                    birth_queue.append(child)
                    mated_set.add(org.id)
                    mated_set.add(partner.id)
                    self._births_this_tick += 1
                    self._matings_this_tick += 1
                    break

        # 6. Asexual reproduction (unmated organisms with enough energy)
        for org in self.organisms:
            if not org.alive:
                continue
            if org.id in mated_set:
                continue
            if len(self.organisms) + len(birth_queue) >= config.max_population:
                break
            if org.can_reproduce():
                child = org.reproduce(config, rng)
                birth_queue.append(child)
                self._births_this_tick += 1

        # 7. Count deaths, track causes, drop corpse food
        dead_positions = []
        for org in self.organisms:
            if not org.alive:
                dead_positions.append((org.x, org.y))
                if org.death_cause and not getattr(org, '_death_tracked', False):
                    self.analytics.track_death_cause(org.death_cause)
                    org._death_tracked = True

        self._deaths_this_tick = len(dead_positions)

        # Drop food at death locations
        if dead_positions and config.corpse_food_value > 0:
            env.drop_corpse_food(dead_positions)

        # 8. Add newborns, remove dead
        self.organisms.extend(birth_queue)
        self.organisms = [o for o in self.organisms if o.alive]

        # Compact food periodically
        if self.tick % 50 == 0:
            env.compact_food()

        # Species clustering
        if self.tick % config.species_update_interval == 0:
            self.analytics.update_species(self.organisms)

        # 9. Update cumulative counters
        self.analytics.cumulative_deaths += self._deaths_this_tick
        self.analytics.cumulative_kills += self._kills_this_tick
        self.analytics.cumulative_matings += self._matings_this_tick

        # Record metrics
        if self.tick % config.analytics_sample_rate == 0 or self.tick == 1:
            metrics = self.analytics.record(
                tick=self.tick,
                organisms=self.organisms,
                food_count=env.food_count(),
                births=self._births_this_tick,
                deaths=self._deaths_this_tick,
                kills=self._kills_this_tick,
                matings=self._matings_this_tick,
            )
            self.latest_metrics = metrics

        # Quick metrics snapshot for GUI
        if self.latest_metrics is None or self.tick % config.analytics_sample_rate != 0:
            self.latest_metrics = TickMetrics(
                tick=self.tick,
                population=len(self.organisms),
                cumulative_deaths=self.analytics.cumulative_deaths,
                births_this_tick=self._births_this_tick,
                deaths_this_tick=self._deaths_this_tick,
                kills_this_tick=self._kills_this_tick,
                matings_this_tick=self._matings_this_tick,
                food_count=env.food_count(),
                cumulative_kills=self.analytics.cumulative_kills,
                cumulative_matings=self.analytics.cumulative_matings,
            )

        return self.latest_metrics

    def get_snapshot(self) -> dict:
        """Lightweight snapshot for GUI."""
        org_data = []
        for o in self.organisms:
            org_data.append((o.x, o.y, o.size, o.species_id, o.energy, o.aggression))

        food_data = []
        if len(self.environment.food_positions) > 0 and len(self.environment.food_alive) > 0:
            alive_mask = self.environment.food_alive
            alive_food = self.environment.food_positions[alive_mask]
            food_data = alive_food.tolist()

        best = self.analytics.get_best_organism(self.organisms)

        return {
            "tick": self.tick,
            "organisms": org_data,
            "food": food_data,
            "metrics": self.latest_metrics,
            "best_organism": best,
            "population": len(self.organisms),
        }

    def finalise(self) -> None:
        if self.organisms:
            self.analytics.save_final_state(self.organisms)
        self.analytics.close()

"""
Analytics — metrics collection, species clustering, and CSV/JSON logging.
Tracks kills, matings, death causes, and all evolution metrics.
"""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, TYPE_CHECKING

import numpy as np

from src.genome import genome_distance, GENE_NAMES, NUM_GENES

if TYPE_CHECKING:
    from src.organism import Organism
    from config import SimConfig


@dataclass
class TickMetrics:
    """Snapshot of metrics for a single tick."""

    tick: int = 0

    # Population
    population: int = 0
    cumulative_deaths: int = 0
    births_this_tick: int = 0
    deaths_this_tick: int = 0
    kills_this_tick: int = 0
    matings_this_tick: int = 0

    # Genetics (average gene values — 12 genes)
    avg_speed: float = 0.0
    avg_vision: float = 0.0
    avg_metabolism: float = 0.0
    avg_repro_threshold: float = 0.0
    avg_mutation_rate: float = 0.0
    avg_lifespan_base: float = 0.0
    avg_size: float = 0.0
    avg_aggression: float = 0.0
    avg_membrane: float = 0.0
    avg_toxicity: float = 0.0
    avg_fertility: float = 0.0
    avg_heat_tolerance: float = 0.0

    # Aging
    avg_age: float = 0.0
    avg_effective_lifespan: float = 0.0
    avg_mutation_load: float = 0.0
    max_generation: int = 0

    # Evolution
    species_count: int = 0
    genetic_diversity: float = 0.0

    # Death causes (cumulative)
    deaths_starvation: int = 0
    deaths_old_age: int = 0
    deaths_eaten: int = 0
    deaths_disease: int = 0
    deaths_radiation: int = 0
    deaths_toxin: int = 0
    cumulative_kills: int = 0
    cumulative_matings: int = 0

    # Food
    food_count: int = 0


@dataclass
class SpeciesCentroid:
    """Centroid for a species cluster."""
    id: int
    genes: np.ndarray
    count: int = 0


class Analytics:
    """
    Tracks simulation metrics, species clustering, and handles logging.
    """

    def __init__(self, config: "SimConfig", log_dir: str = "logs") -> None:
        self.config = config
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        self.history: List[TickMetrics] = []
        self.cumulative_deaths: int = 0
        self.cumulative_kills: int = 0
        self.cumulative_matings: int = 0
        self.deaths_by_cause: Dict[str, int] = {
            "starvation": 0,
            "old_age": 0,
            "eaten": 0,
            "cannibalized": 0,
            "disease": 0,
            "radiation": 0,
            "toxin": 0,
        }

        # Species tracking
        self.centroids: List[SpeciesCentroid] = []
        self._next_species_id: int = 1

        # CSV file setup
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self._csv_path = os.path.join(log_dir, f"metrics_{timestamp}.csv")
        self._json_path = os.path.join(log_dir, f"final_state_{timestamp}.json")
        self._csv_file = None
        self._csv_writer = None

    def _ensure_csv(self) -> None:
        """Open CSV file and write header if not already open."""
        if self._csv_file is None:
            self._csv_file = open(self._csv_path, "w", newline="")
            fieldnames = list(TickMetrics.__dataclass_fields__.keys())
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=fieldnames)
            self._csv_writer.writeheader()

    def record(
        self,
        tick: int,
        organisms: List["Organism"],
        food_count: int,
        births: int,
        deaths: int,
        kills: int = 0,
        matings: int = 0,
    ) -> TickMetrics:
        """Record metrics for the current tick. Cumulatives are managed by simulation.py."""

        metrics = TickMetrics(
            tick=tick,
            population=len(organisms),
            cumulative_deaths=self.cumulative_deaths,
            births_this_tick=births,
            deaths_this_tick=deaths,
            kills_this_tick=kills,
            matings_this_tick=matings,
            food_count=food_count,
            cumulative_kills=self.cumulative_kills,
            cumulative_matings=self.cumulative_matings,
            deaths_starvation=self.deaths_by_cause.get("starvation", 0),
            deaths_old_age=self.deaths_by_cause.get("old_age", 0),
            deaths_eaten=self.deaths_by_cause.get("eaten", 0) + self.deaths_by_cause.get("cannibalized", 0),
            deaths_disease=self.deaths_by_cause.get("disease", 0),
            deaths_radiation=self.deaths_by_cause.get("radiation", 0),
            deaths_toxin=self.deaths_by_cause.get("toxin", 0),
        )

        if len(organisms) > 0:
            genes = np.array([o.genome.genes for o in organisms], dtype=np.float64)
            ages = np.array([o.age for o in organisms], dtype=np.float64)
            eff_lifespans = np.array([o.effective_lifespan for o in organisms], dtype=np.float64)
            mut_loads = np.array([o.genome.mutation_load for o in organisms], dtype=np.float64)
            generations = np.array([o.generation for o in organisms], dtype=int)

            avg_genes = genes.mean(axis=0)
            metrics.avg_speed = float(avg_genes[0])
            metrics.avg_vision = float(avg_genes[1])
            metrics.avg_metabolism = float(avg_genes[2])
            metrics.avg_repro_threshold = float(avg_genes[3])
            metrics.avg_mutation_rate = float(avg_genes[4])
            metrics.avg_lifespan_base = float(avg_genes[5])
            metrics.avg_size = float(avg_genes[6])
            metrics.avg_aggression = float(avg_genes[7])
            metrics.avg_membrane = float(avg_genes[8])
            metrics.avg_toxicity = float(avg_genes[9])
            metrics.avg_fertility = float(avg_genes[10])
            metrics.avg_heat_tolerance = float(avg_genes[11])

            metrics.avg_age = float(ages.mean())
            metrics.avg_effective_lifespan = float(eff_lifespans.mean())
            metrics.avg_mutation_load = float(mut_loads.mean())
            metrics.max_generation = int(generations.max())

            species_ids = set(o.species_id for o in organisms)
            metrics.species_count = len(species_ids)

            # Genetic diversity (sampled)
            if len(organisms) >= 2:
                sample_size = min(50, len(organisms))
                rng = np.random.default_rng()
                indices = rng.choice(len(organisms), size=sample_size, replace=False)
                sampled_genes = genes[indices]
                specs = self.config.gene_specs
                mins = np.array([specs[n][1] for n in GENE_NAMES], dtype=np.float64)
                maxs = np.array([specs[n][2] for n in GENE_NAMES], dtype=np.float64)
                ranges = maxs - mins
                ranges[ranges == 0] = 1.0
                norm = (sampled_genes - mins) / ranges
                diffs = norm[:, np.newaxis, :] - norm[np.newaxis, :, :]
                dists = np.sqrt((diffs ** 2).sum(axis=2))
                n = len(norm)
                metrics.genetic_diversity = float(dists.sum() / (n * (n - 1))) if n > 1 else 0.0

        self.history.append(metrics)

        # Write to CSV
        self._ensure_csv()
        self._csv_writer.writerow({
            k: getattr(metrics, k) for k in TickMetrics.__dataclass_fields__
        })
        self._csv_file.flush()

        return metrics

    def track_death_cause(self, cause: str) -> None:
        """Track a death cause."""
        if cause in self.deaths_by_cause:
            self.deaths_by_cause[cause] += 1

    def update_species(self, organisms: List["Organism"]) -> None:
        """Assign species IDs via distance-threshold clustering."""
        if len(organisms) == 0:
            return

        specs = self.config.gene_specs
        mins = np.array([specs[n][1] for n in GENE_NAMES], dtype=np.float64)
        maxs = np.array([specs[n][2] for n in GENE_NAMES], dtype=np.float64)
        ranges = maxs - mins
        ranges[ranges == 0] = 1.0

        threshold = self.config.species_distance_threshold

        for org in organisms:
            if not org.alive:
                continue

            norm_genes = (org.genome.genes - mins) / ranges
            best_dist = float("inf")
            best_centroid: Optional[SpeciesCentroid] = None

            for centroid in self.centroids:
                norm_c = (centroid.genes - mins) / ranges
                dist = float(np.linalg.norm(norm_genes - norm_c))
                if dist < best_dist:
                    best_dist = dist
                    best_centroid = centroid

            if best_centroid is not None and best_dist <= threshold:
                org.species_id = best_centroid.id
                n = best_centroid.count
                best_centroid.genes = (best_centroid.genes * n + org.genome.genes) / (n + 1)
                best_centroid.count += 1
            else:
                new_id = self._next_species_id
                self._next_species_id += 1
                self.centroids.append(SpeciesCentroid(
                    id=new_id,
                    genes=org.genome.genes.copy(),
                    count=1,
                ))
                org.species_id = new_id

        active_ids = set(o.species_id for o in organisms if o.alive)
        self.centroids = [c for c in self.centroids if c.id in active_ids]

    def get_best_organism(self, organisms: List["Organism"]) -> Optional[Dict[str, Any]]:
        """Return genome summary of the most successful organism."""
        if not organisms:
            return None

        best = max(organisms, key=lambda o: o.energy)
        return {
            "id": best.id,
            "energy": round(best.energy, 2),
            "age": best.age,
            "generation": best.generation,
            "species_id": best.species_id,
            "kills": best.kills,
            "genes": {name: round(float(best.genome.genes[i]), 4) for i, name in enumerate(GENE_NAMES)},
            "mutation_load": best.genome.mutation_load,
        }

    def save_final_state(self, organisms: List["Organism"]) -> str:
        """Save final simulation state to JSON."""
        state = {
            "total_ticks": self.history[-1].tick if self.history else 0,
            "final_population": len(organisms),
            "cumulative_deaths": self.cumulative_deaths,
            "cumulative_kills": self.cumulative_kills,
            "cumulative_matings": self.cumulative_matings,
            "deaths_by_cause": self.deaths_by_cause,
            "best_organism": self.get_best_organism(organisms),
            "species_count": len(set(o.species_id for o in organisms)),
            "final_avg_genes": {},
        }

        if organisms:
            genes = np.array([o.genome.genes for o in organisms], dtype=np.float64)
            avg = genes.mean(axis=0)
            state["final_avg_genes"] = {
                name: round(float(avg[i]), 4) for i, name in enumerate(GENE_NAMES)
            }

        with open(self._json_path, "w") as f:
            json.dump(state, f, indent=2)

        return self._json_path

    def close(self) -> None:
        """Close the CSV file handle."""
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None

    @property
    def csv_path(self) -> str:
        return self._csv_path

    @property
    def json_path(self) -> str:
        return self._json_path

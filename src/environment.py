"""
Environment — 2D toroidal world with dynamic food system and spatial indexing.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from config import SimConfig
    from src.organism import Organism


@dataclass
class Environment:
    """
    Continuous 2D world with toroidal wrapping.

    Food is stored as parallel NumPy arrays for fast vectorised operations.
    A grid-based spatial hash enables O(1) neighbour queries.
    """

    width: float
    height: float

    # Food arrays
    food_positions: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float64))
    food_alive: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))

    # Spatial hash (populated each tick)
    _cell_size: float = 50.0
    _grid_w: int = 0
    _grid_h: int = 0
    _organism_grid: dict = field(default_factory=dict, repr=False)
    _food_grid: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._grid_w = max(1, int(self.width / self._cell_size))
        self._grid_h = max(1, int(self.height / self._cell_size))

    # ── Food management ───────────────────────────────────

    def spawn_food(self, config: "SimConfig", rng: np.random.Generator) -> None:
        """
        Spawn new food items. Spawn rate scales inversely with current food count
        to create natural carrying capacity (no fixed-percentage rules).
        """
        current_food = int(self.food_alive.sum()) if len(self.food_alive) > 0 else 0
        if current_food >= config.max_food:
            return

        # Dynamic spawn rate: decreases as food count approaches max
        ratio = current_food / config.max_food
        actual_spawn = max(0, int(config.food_spawn_rate * (1.0 - ratio)))

        if actual_spawn == 0:
            return

        new_x = rng.uniform(0, self.width, size=actual_spawn)
        new_y = rng.uniform(0, self.height, size=actual_spawn)
        new_positions = np.column_stack([new_x, new_y])
        new_alive = np.ones(actual_spawn, dtype=bool)

        if len(self.food_positions) > 0:
            self.food_positions = np.vstack([self.food_positions, new_positions])
            self.food_alive = np.concatenate([self.food_alive, new_alive])
        else:
            self.food_positions = new_positions
            self.food_alive = new_alive

    def compact_food(self) -> None:
        """Remove consumed food entries to prevent unbounded array growth."""
        if len(self.food_alive) == 0:
            return

        alive_mask = self.food_alive
        if alive_mask.all():
            return

        self.food_positions = self.food_positions[alive_mask].copy()
        self.food_alive = np.ones(len(self.food_positions), dtype=bool)

    def food_count(self) -> int:
        """Number of currently available food items."""
        return int(self.food_alive.sum()) if len(self.food_alive) > 0 else 0

    def drop_corpse_food(self, positions: list) -> None:
        """
        Drop food items at organism death locations.
        Dead organisms become nutrients for the ecosystem.
        """
        if not positions:
            return

        new_positions = np.array(positions, dtype=np.float64)
        if new_positions.ndim == 1:
            new_positions = new_positions.reshape(1, 2)
        new_alive = np.ones(len(new_positions), dtype=bool)

        if len(self.food_positions) > 0:
            self.food_positions = np.vstack([self.food_positions, new_positions])
            self.food_alive = np.concatenate([self.food_alive, new_alive])
        else:
            self.food_positions = new_positions
            self.food_alive = new_alive

    # ── Spatial indexing ──────────────────────────────────

    def _cell_key(self, x: float, y: float) -> tuple:
        """Map a position to a grid cell key."""
        cx = int(x / self._cell_size) % self._grid_w
        cy = int(y / self._cell_size) % self._grid_h
        return (cx, cy)

    def rebuild_spatial_index(self, organisms: List["Organism"]) -> None:
        """
        Rebuild the spatial hash grid for organisms and food.
        Called once per tick.
        """
        self._organism_grid.clear()
        self._food_grid.clear()

        # Index organisms
        for org in organisms:
            if not org.alive:
                continue
            key = self._cell_key(org.x, org.y)
            if key not in self._organism_grid:
                self._organism_grid[key] = []
            self._organism_grid[key].append(org)

        # Index food
        if len(self.food_positions) > 0:
            alive_indices = np.where(self.food_alive)[0]
            for idx in alive_indices:
                fx, fy = self.food_positions[idx]
                key = self._cell_key(fx, fy)
                if key not in self._food_grid:
                    self._food_grid[key] = []
                self._food_grid[key].append(int(idx))

    def get_nearby_organisms(self, x: float, y: float) -> List["Organism"]:
        """Get organisms in the 3×3 neighbourhood of the given position."""
        cx, cy = self._cell_key(x, y)
        result = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                key = ((cx + dx) % self._grid_w, (cy + dy) % self._grid_h)
                if key in self._organism_grid:
                    result.extend(self._organism_grid[key])
        return result

    def get_nearby_food_indices(self, x: float, y: float) -> List[int]:
        """Get food indices in the 3×3 neighbourhood of the given position."""
        cx, cy = self._cell_key(x, y)
        result = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                key = ((cx + dx) % self._grid_w, (cy + dy) % self._grid_h)
                if key in self._food_grid:
                    result.extend(self._food_grid[key])
        return result


def create_environment(config: "SimConfig") -> Environment:
    """Factory function to create an environment from config."""
    return Environment(
        width=float(config.world_width),
        height=float(config.world_height),
        _cell_size=50.0,
    )

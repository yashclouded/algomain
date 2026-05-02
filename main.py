#!/usr/bin/env python3
"""
ALife Simulation Engine — Entry Point

Launch the real-time GUI dashboard for the artificial life simulation.

Usage:
    python main.py              # Launch GUI
    python main.py --headless   # Run headless (no GUI, logs only)
"""

import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SimConfig


def main() -> None:
    config = SimConfig()

    if "--headless" in sys.argv:
        run_headless(config)
    else:
        run_gui(config)


def run_gui(config: SimConfig) -> None:
    """Launch the tkinter GUI dashboard."""
    from src.gui import SimulationGUI
    app = SimulationGUI()
    app.run()


def run_headless(config: SimConfig, ticks: int = 1000) -> None:
    """
    Run the simulation without GUI for testing/benchmarking.

    Prints progress every 100 ticks and saves logs at the end.
    """
    from src.simulation import Simulation

    print(f"Running headless simulation for {ticks} ticks...")
    print(f"Initial population: {config.initial_population}")
    print(f"World: {config.world_width}×{config.world_height}")
    print()

    sim = Simulation(config)

    for t in range(1, ticks + 1):
        metrics = sim.step()

        if t % 100 == 0:
            pop = len(sim.organisms)
            food = sim.environment.food_count()
            deaths = sim.analytics.cumulative_deaths
            print(f"  Tick {t:>5d}  |  Pop: {pop:>5d}  |  Food: {food:>4d}  |  Deaths: {deaths:>6d}")

        # Stop if extinction
        if len(sim.organisms) == 0:
            print(f"\n  EXTINCTION at tick {t}!")
            break

    sim.finalise()
    print(f"\nSimulation complete.")
    print(f"  CSV log:  {sim.analytics.csv_path}")
    print(f"  JSON log: {sim.analytics.json_path}")
    print(f"  Final population: {len(sim.organisms)}")


if __name__ == "__main__":
    main()

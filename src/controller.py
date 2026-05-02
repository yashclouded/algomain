"""
Simulation controller — thread-safe start/pause/resume/stop/step controls.
"""

from __future__ import annotations

import threading
import time
from typing import Optional, Callable

from config import SimConfig
from src.simulation import Simulation


class SimulationController:
    """
    Manages the simulation lifecycle in a background daemon thread.

    The GUI runs on the main thread (tkinter mainloop) and polls
    snapshots via get_snapshot(). The simulation runs in a daemon
    thread controlled by threading events.

    States: idle → running ↔ paused → stopped
    """

    def __init__(self, config: SimConfig) -> None:
        self.config = config
        self.simulation: Optional[Simulation] = None

        self._thread: Optional[threading.Thread] = None
        self._pause_event = threading.Event()   # CLEAR = paused, SET = running
        self._stop_event = threading.Event()    # SET = stop requested
        self._step_flag = threading.Event()     # SET = run exactly one tick

        self._pause_event.set()  # Start un-paused

        self.state: str = "idle"  # idle | running | paused | stopped
        self._lock = threading.Lock()

    def start(self) -> None:
        """Create a new simulation and start the engine loop in a daemon thread."""
        with self._lock:
            if self.state == "running":
                return

            self.simulation = Simulation(self.config)
            self._stop_event.clear()
            self._pause_event.set()
            self.state = "running"

            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

    def pause(self) -> None:
        """Pause the simulation loop (thread blocks on pause_event)."""
        with self._lock:
            if self.state == "running":
                self._pause_event.clear()
                self.state = "paused"

    def resume(self) -> None:
        """Resume from paused state."""
        with self._lock:
            if self.state == "paused":
                self._pause_event.set()
                self.state = "running"

    def stop(self) -> None:
        """
        Stop the simulation cleanly:
        1. Signal the thread to stop
        2. Unblock it if paused
        3. Wait for thread to finish (with timeout)
        4. Save logs and release resources
        """
        with self._lock:
            if self.state in ("idle", "stopped"):
                return
            self._stop_event.set()
            self._pause_event.set()  # unblock if paused
            self._step_flag.set()    # unblock if waiting for step
            self.state = "stopped"

        # Wait for thread outside lock to avoid deadlock
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        # Save final state
        if self.simulation is not None:
            self.simulation.finalise()

    def step(self) -> None:
        """
        Advance exactly one tick (while paused).

        If not paused, this does nothing — use pause first.
        """
        if self.simulation is None:
            return

        with self._lock:
            if self.state == "paused":
                self._step_flag.set()
            elif self.state == "idle":
                # Create simulation but in paused state
                self.simulation = Simulation(self.config)
                self._stop_event.clear()
                self._pause_event.clear()  # Start paused
                self.state = "paused"

                self._thread = threading.Thread(target=self._run_loop, daemon=True)
                self._thread.start()

                self._step_flag.set()

    def get_snapshot(self) -> Optional[dict]:
        """Get the latest simulation snapshot (thread-safe read)."""
        if self.simulation is None:
            return None
        return self.simulation.get_snapshot()

    def _run_loop(self) -> None:
        """
        Main simulation loop running in a daemon thread.

        Checks stop_event each tick and blocks on pause_event when paused.
        """
        sim = self.simulation
        if sim is None:
            return

        while not self._stop_event.is_set():
            # Block if paused (unless stepping)
            if not self._pause_event.is_set():
                # Wait for either resume or step
                while not self._pause_event.is_set() and not self._step_flag.is_set():
                    if self._stop_event.is_set():
                        return
                    time.sleep(0.01)

                if self._step_flag.is_set():
                    self._step_flag.clear()
                    sim.step()
                    continue

            if self._stop_event.is_set():
                return

            # Run one tick
            sim.step()

            # Tick delay (configurable speed)
            if self.config.tick_delay_ms > 0:
                time.sleep(self.config.tick_delay_ms / 1000.0)

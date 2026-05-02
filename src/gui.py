"""
GUI — Real-time tkinter dashboard with matplotlib graphs.

v4 — Wider side panel, fixed stat display bug (0.0 treated as falsy),
     macOS-compatible button colors, no clipped values.
"""

from __future__ import annotations

import colorsys
import platform
import tkinter as tk
from tkinter import ttk
from typing import Optional, List, Tuple

import numpy as np

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from config import SimConfig
from src.controller import SimulationController

IS_MAC = platform.system() == "Darwin"
BG = "#111122"


def species_color(species_id: int, aggression: float = 0.0) -> str:
    hue = (species_id * 0.618033988749895) % 1.0
    if aggression > 0.3:
        hue = hue * 0.5
        saturation = 0.9
    else:
        saturation = 0.7
    r, g, b = colorsys.hsv_to_rgb(hue, saturation, 0.90)
    return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"


def _fmt(val, fmt=".1f") -> str:
    """Format a numeric value. Handles None but NOT 0.0 as missing."""
    if val is None:
        return "—"
    try:
        return f"{val:{fmt}}"
    except (TypeError, ValueError):
        return str(val)


class SimulationGUI:
    """tkinter dashboard — wider panel, all stats visible."""

    CANVAS_W = 600
    CANVAS_H = 400
    SIDE_W = 380

    def __init__(self) -> None:
        self.config = SimConfig()
        self.controller = SimulationController(self.config)

        self._pop_history: List[Tuple[int, int]] = []
        self._fitness_history: List[Tuple[int, float]] = []
        self._lifespan_history: List[Tuple[int, float]] = []
        self._max_graph_points = 500

        self._build_window()
        self._build_layout()

    def _build_window(self) -> None:
        self.root = tk.Tk()
        self.root.title("ALife Simulation Engine v3")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground="#c8d6e5", font=("Menlo", 10))
        style.configure("Title.TLabel", background=BG, foreground="#e94560", font=("Menlo", 14, "bold"))
        style.configure("Header.TLabel", background=BG, foreground="#0fbcf9", font=("Menlo", 11, "bold"))
        style.configure("Stat.TLabel", background=BG, foreground="#c8d6e5", font=("Menlo", 9))
        style.configure("TScale", background=BG, troughcolor="#1a2040")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_layout(self) -> None:
        pad = 8

        # Title
        title_frame = ttk.Frame(self.root)
        title_frame.grid(row=0, column=0, columnspan=2, sticky="ew", padx=pad, pady=(pad, 2))
        ttk.Label(title_frame, text="ALife Engine v3", style="Title.TLabel").pack(anchor="w")
        ttk.Label(title_frame, text="Neural brains  |  Cannibalism  |  Disease  |  Evolution",
                  style="Stat.TLabel").pack(anchor="w")

        # Main: Canvas + Side
        main_frame = ttk.Frame(self.root)
        main_frame.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=pad, pady=2)

        # Canvas
        canvas_frame = ttk.Frame(main_frame)
        canvas_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.canvas = tk.Canvas(
            canvas_frame, width=self.CANVAS_W, height=self.CANVAS_H,
            bg="#080818", highlightthickness=1, highlightbackground="#1a2040",
        )
        self.canvas.pack()

        # Side panel — wider, no scroll
        side_frame = tk.Frame(main_frame, bg=BG, width=self.SIDE_W)
        side_frame.grid(row=0, column=1, sticky="nsew")
        side_frame.grid_propagate(False)

        self._build_controls(side_frame)
        self._build_stats_panel(side_frame)
        self._build_config_panel(side_frame)

        # Graphs
        graph_frame = ttk.Frame(self.root)
        graph_frame.grid(row=2, column=0, columnspan=2, sticky="ew", padx=pad, pady=(2, pad))
        self._build_graph_panel(graph_frame)

    # ── Control buttons ───────────────────────────────────

    def _build_controls(self, parent: tk.Frame) -> None:
        frame = tk.Frame(parent, bg=BG)
        frame.pack(fill="x", padx=8, pady=(6, 4))

        ttk.Label(frame, text="CONTROLS", style="Header.TLabel").pack(anchor="w", pady=(0, 4))

        btn_frame = tk.Frame(frame, bg=BG)
        btn_frame.pack(fill="x")

        buttons = [
            ("▶ START",  "#1a6b3c", self._on_start),
            ("⏸ PAUSE",  "#8b6914", self._on_pause),
            ("▶ RESUME", "#1a4b8b", self._on_resume),
            ("⏹ STOP",   "#8b1a1a", self._on_stop),
            ("⏭ STEP",   "#4a1a6b", self._on_step),
        ]

        for i, (text, color, cmd) in enumerate(buttons):
            if IS_MAC:
                # macOS ignores bg on tk.Button. Use highlightbackground + highlightthickness.
                btn = tk.Button(
                    btn_frame, text=text, command=cmd,
                    font=("Menlo", 10, "bold"),
                    highlightbackground=color,
                    highlightthickness=3,
                    fg="#e0e0e0",
                    padx=6, pady=3,
                    cursor="hand2",
                )
            else:
                btn = tk.Button(
                    btn_frame, text=text, command=cmd,
                    font=("Menlo", 10, "bold"),
                    bg=color, activebackground=color,
                    fg="#e0e0e0", activeforeground="#ffffff",
                    bd=0, relief="flat",
                    padx=6, pady=3,
                    cursor="hand2",
                )
            btn.grid(row=i // 3, column=i % 3, sticky="ew", padx=2, pady=2)

        for c in range(3):
            btn_frame.columnconfigure(c, weight=1)

        self._status_label = tk.Label(
            frame, text="STATUS: Idle", bg=BG, fg="#aaa",
            font=("Menlo", 9, "bold"), anchor="w",
        )
        self._status_label.pack(anchor="w", pady=(4, 0))

    # ── Stats panel — grid layout for proper alignment ────

    def _build_stats_panel(self, parent: tk.Frame) -> None:
        frame = tk.Frame(parent, bg=BG)
        frame.pack(fill="x", padx=8, pady=(2, 4))

        ttk.Label(frame, text="LIVE STATISTICS", style="Header.TLabel").pack(anchor="w")

        # Use grid inside a sub-frame for aligned columns
        grid_frame = tk.Frame(frame, bg=BG)
        grid_frame.pack(fill="x")
        grid_frame.columnconfigure(0, weight=1)  # label column stretches
        grid_frame.columnconfigure(1, weight=0, minsize=100)  # value column fixed

        self._stat_labels = {}
        stats = [
            ("Population",     "population",     "#c8d6e5"),
            ("Deaths",         "deaths",         "#ff6b6b"),
            ("Avg Lifespan",   "avg_lifespan",   "#c8d6e5"),
            ("Avg Speed",      "avg_speed",      "#c8d6e5"),
            ("Avg Aggression", "avg_aggression",  "#ff6b6b"),
            ("Avg Toxicity",   "avg_toxicity",    "#e056fd"),
            ("Avg Membrane",   "avg_membrane",    "#c8d6e5"),
            ("Avg Fertility",  "avg_fertility",   "#c8d6e5"),
            ("Species",        "species",         "#c8d6e5"),
            ("Food",           "food",            "#2ed573"),
            ("Tick",           "tick",            "#c8d6e5"),
            ("Gen (max)",      "generation",      "#ffa502"),
            ("Kills",          "total_kills",     "#ff6b6b"),
            ("Matings",        "total_matings",   "#ff9ff3"),
        ]

        for row_idx, (display_name, key, color) in enumerate(stats):
            lbl_name = tk.Label(grid_frame, text=f"{display_name}:", bg=BG,
                                fg="#777", font=("Menlo", 9), anchor="w")
            lbl_name.grid(row=row_idx, column=0, sticky="w", pady=0)

            lbl_val = tk.Label(grid_frame, text="—", bg=BG,
                               fg=color, font=("Menlo", 9, "bold"), anchor="e")
            lbl_val.grid(row=row_idx, column=1, sticky="e", padx=(8, 0), pady=0)
            self._stat_labels[key] = lbl_val

        # Best organism
        ttk.Label(frame, text="TOP ORGANISM", style="Header.TLabel").pack(anchor="w", pady=(6, 0))
        self._best_text = tk.Text(
            frame, height=3, width=42,
            bg="#080818", fg="#a0ffa0", font=("Menlo", 8),
            bd=1, relief="solid", highlightthickness=0, state="disabled",
        )
        self._best_text.pack(fill="x", pady=2)

    def _build_config_panel(self, parent: tk.Frame) -> None:
        frame = tk.Frame(parent, bg=BG)
        frame.pack(fill="x", padx=8, pady=2)

        ttk.Label(frame, text="CONFIG", style="Header.TLabel").pack(anchor="w", pady=(0, 2))

        self._sliders = {}
        slider_defs = [
            ("Mutation Rate", "base_mutation_rate", 0.001, 0.2),
            ("Food Spawn", "food_spawn_rate", 1.0, 20.0),
            ("Tick Delay", "tick_delay_ms", 0, 50),
        ]

        for display, key, lo, hi in slider_defs:
            row = tk.Frame(frame, bg=BG)
            row.pack(fill="x", pady=1)
            tk.Label(row, text=display, bg=BG, fg="#888",
                     font=("Menlo", 8)).pack(anchor="w")
            var = tk.DoubleVar(value=getattr(self.config, key))
            slider = ttk.Scale(
                row, from_=lo, to=hi, orient="horizontal", variable=var,
                command=lambda val, k=key, v=var: self._on_slider_change(k, v),
            )
            slider.pack(fill="x")
            self._sliders[key] = var

    def _on_slider_change(self, key: str, var: tk.DoubleVar) -> None:
        val = var.get()
        if key == "tick_delay_ms":
            val = int(val)
        setattr(self.config, key, val)

    def _build_graph_panel(self, parent: ttk.Frame) -> None:
        self._fig = Figure(figsize=(9.5, 2.0), dpi=100, facecolor=BG)
        self._ax_pop = self._fig.add_subplot(131)
        self._ax_fit = self._fig.add_subplot(132)
        self._ax_life = self._fig.add_subplot(133)

        for ax, title in [
            (self._ax_pop, "Population"),
            (self._ax_fit, "Fitness"),
            (self._ax_life, "Lifespan"),
        ]:
            ax.set_facecolor("#080818")
            ax.set_title(title, color="#0fbcf9", fontsize=8, fontweight="bold")
            ax.tick_params(colors="#444", labelsize=6)
            for spine in ax.spines.values():
                spine.set_color("#1a2040")
            ax.grid(True, alpha=0.1, color="#333")

        self._fig.tight_layout(pad=1.5)
        self._graph_canvas = FigureCanvasTkAgg(self._fig, parent)
        self._graph_canvas.get_tk_widget().pack(fill="x")

    # ── Button callbacks ──────────────────────────────────

    def _on_start(self) -> None:
        if self.controller.state in ("idle", "stopped"):
            self._pop_history.clear()
            self._fitness_history.clear()
            self._lifespan_history.clear()
            self.controller = SimulationController(self.config)
            self.controller.start()
            self._status_label.config(text="STATUS: Running", fg="#2ed573")

    def _on_pause(self) -> None:
        self.controller.pause()
        self._status_label.config(text="STATUS: Paused", fg="#ffa502")

    def _on_resume(self) -> None:
        self.controller.resume()
        self._status_label.config(text="STATUS: Running", fg="#2ed573")

    def _on_stop(self) -> None:
        self.controller.stop()
        self._status_label.config(text="STATUS: Stopped", fg="#ff6b6b")

    def _on_step(self) -> None:
        if self.controller.state == "idle":
            self.controller = SimulationController(self.config)
        self.controller.step()
        self._status_label.config(text="STATUS: Stepped", fg="#e056fd")

    def _on_close(self) -> None:
        self.controller.stop()
        self.root.destroy()

    # ── Polling ───────────────────────────────────────────

    def _poll_simulation(self) -> None:
        snapshot = self.controller.get_snapshot()
        if snapshot is not None:
            self._update_canvas(snapshot)
            self._update_stats(snapshot)
            self._accumulate_graph_data(snapshot)
        self.root.after(self.config.gui_update_interval_ms, self._poll_simulation)

    def _poll_graphs(self) -> None:
        self._update_graphs()
        self.root.after(self.config.graph_update_interval_ms, self._poll_graphs)

    # ── Canvas ────────────────────────────────────────────

    def _update_canvas(self, snapshot: dict) -> None:
        self.canvas.delete("all")

        world_w = self.config.world_width
        world_h = self.config.world_height
        scale_x = self.CANVAS_W / world_w
        scale_y = self.CANVAS_H / world_h

        food = snapshot.get("food", [])
        for fx, fy in food:
            cx = fx * scale_x
            cy = fy * scale_y
            self.canvas.create_oval(cx - 1.5, cy - 1.5, cx + 1.5, cy + 1.5,
                                    fill="#27ae60", outline="")

        organisms = snapshot.get("organisms", [])
        for data in organisms:
            x, y, size, sp_id, energy, aggr = data
            cx = x * scale_x
            cy = y * scale_y
            r = max(2, size * 1.8 * min(scale_x, scale_y))
            color = species_color(sp_id, aggr)
            self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r,
                                    fill=color, outline="")

        tick = snapshot.get("tick", 0)
        pop = snapshot.get("population", 0)
        self.canvas.create_text(
            5, 5, anchor="nw",
            text=f"Tick:{tick}  Pop:{pop}  World:{world_w}x{world_h}",
            fill="#555", font=("Menlo", 8),
        )

    # ── Stats ─────────────────────────────────────────────

    def _update_stats(self, snapshot: dict) -> None:
        m = snapshot.get("metrics")
        if m is None:
            return

        self._stat_labels["population"].config(text=str(m.population))
        self._stat_labels["deaths"].config(text=str(m.cumulative_deaths))
        self._stat_labels["avg_lifespan"].config(text=_fmt(m.avg_effective_lifespan))
        self._stat_labels["avg_speed"].config(text=_fmt(m.avg_speed, ".2f"))
        self._stat_labels["avg_aggression"].config(text=_fmt(m.avg_aggression, ".2f"))
        self._stat_labels["avg_toxicity"].config(text=_fmt(getattr(m, 'avg_toxicity', 0), ".2f"))
        self._stat_labels["avg_membrane"].config(text=_fmt(getattr(m, 'avg_membrane', 0), ".2f"))
        self._stat_labels["avg_fertility"].config(text=_fmt(getattr(m, 'avg_fertility', 0), ".2f"))
        self._stat_labels["species"].config(text=str(m.species_count))
        self._stat_labels["food"].config(text=str(m.food_count))
        self._stat_labels["tick"].config(text=str(m.tick))
        self._stat_labels["generation"].config(text=_fmt(m.max_generation, "d"))
        self._stat_labels["total_kills"].config(text=str(m.cumulative_kills))
        self._stat_labels["total_matings"].config(text=str(m.cumulative_matings))

        best = snapshot.get("best_organism")
        self._best_text.config(state="normal")
        self._best_text.delete("1.0", "end")
        if best:
            genes = best.get("genes", {})
            line1 = f"E:{best['energy']} Gen:{best['generation']} K:{best.get('kills',0)}"
            gstr = " ".join(f"{k[:4]}={v}" for k, v in genes.items())
            self._best_text.insert("1.0", line1 + "\n" + gstr)
        self._best_text.config(state="disabled")

    # ── Graph data ────────────────────────────────────────

    def _accumulate_graph_data(self, snapshot: dict) -> None:
        m = snapshot.get("metrics")
        if m is None or m.tick == 0:
            return
        if self._pop_history and self._pop_history[-1][0] >= m.tick:
            return

        self._pop_history.append((m.tick, m.population))
        self._fitness_history.append((m.tick, m.avg_speed * 10 + getattr(m, 'avg_size', 1.0) * 5))
        self._lifespan_history.append((m.tick, m.avg_effective_lifespan))

        if len(self._pop_history) > self._max_graph_points:
            self._pop_history = self._pop_history[-self._max_graph_points:]
            self._fitness_history = self._fitness_history[-self._max_graph_points:]
            self._lifespan_history = self._lifespan_history[-self._max_graph_points:]

    def _update_graphs(self) -> None:
        if not self._pop_history:
            return

        for ax, data, color, title in [
            (self._ax_pop, self._pop_history, "#e94560", "Population"),
            (self._ax_fit, self._fitness_history, "#ffa502", "Fitness"),
            (self._ax_life, self._lifespan_history, "#2ed573", "Lifespan"),
        ]:
            ax.clear()
            if data:
                ticks, vals = zip(*data)
                ax.plot(ticks, vals, color=color, linewidth=1.0)
                ax.fill_between(ticks, vals, alpha=0.1, color=color)
            ax.set_title(title, color="#0fbcf9", fontsize=8, fontweight="bold")
            ax.set_facecolor("#080818")
            ax.tick_params(colors="#444", labelsize=6)
            ax.grid(True, alpha=0.1, color="#333")
            for spine in ax.spines.values():
                spine.set_color("#1a2040")

        self._fig.tight_layout(pad=1.5)
        self._graph_canvas.draw_idle()

    # ── Launch ────────────────────────────────────────────

    def run(self) -> None:
        self.root.after(self.config.gui_update_interval_ms, self._poll_simulation)
        self.root.after(self.config.graph_update_interval_ms, self._poll_graphs)
        self.root.mainloop()

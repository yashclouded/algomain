"""
Neural network brain for organisms.

A small feedforward neural network that takes sensory inputs and
produces action outputs. Weights are stored in the genome and evolved.

Architecture: 6 inputs → 6 hidden (tanh) → 4 outputs (tanh)
Total weights: 6×6 + 6 biases + 6×4 + 4 biases = 70

v3 — Biased initialization so organisms have a weak food-seeking instinct
     at birth. Evolution can override or refine this.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

# Architecture constants
N_INPUTS = 6
N_HIDDEN = 6
N_OUTPUTS = 4

# Weight counts
W1_SIZE = N_INPUTS * N_HIDDEN   # 36
B1_SIZE = N_HIDDEN              # 6
W2_SIZE = N_HIDDEN * N_OUTPUTS  # 24
B2_SIZE = N_OUTPUTS             # 4
TOTAL_WEIGHTS = W1_SIZE + B1_SIZE + W2_SIZE + B2_SIZE  # 70

# Output indices
OUT_MOVE_ANGLE = 0       # -1..1 → mapped to -π..π
OUT_SPEED_FACTOR = 1     # -1..1 → mapped to 0..1
OUT_AGGRESSION = 2       # > 0.3 = attack, < -0.3 = flee
OUT_MATE_DESIRE = 3      # > 0 = try to mate


@dataclass
class NeuralNet:
    """
    Small feedforward neural network with one hidden layer.
    
    Inputs (6):
        0: nearest food distance (0–1, normalised by vision radius)
        1: nearest food angle (-1..1, normalised from -π..π)
        2: nearest organism distance (0–1, normalised by vision)
        3: nearest organism angle (-1..1)
        4: nearest organism energy ratio (their_energy / my_energy, clamped)
        5: own energy ratio (energy / repro_threshold, clamped)
    
    Outputs (4):
        0: move angle (-1..1 → -π..π)
        1: speed factor (-1..1 → 0..1)
        2: aggression level (-1..1)
        3: mate desire (-1..1)
    """

    w1: np.ndarray  # (N_INPUTS, N_HIDDEN)
    b1: np.ndarray  # (N_HIDDEN,)
    w2: np.ndarray  # (N_HIDDEN, N_OUTPUTS)
    b2: np.ndarray  # (N_OUTPUTS,)

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """Forward pass. Returns values in [-1, 1]."""
        hidden = np.tanh(inputs @ self.w1 + self.b1)
        output = np.tanh(hidden @ self.w2 + self.b2)
        return output


def weights_to_nn(weights: np.ndarray) -> NeuralNet:
    """Unpack flat weight vector into NeuralNet."""
    i = 0
    w1 = weights[i:i + W1_SIZE].reshape(N_INPUTS, N_HIDDEN)
    i += W1_SIZE
    b1 = weights[i:i + B1_SIZE]
    i += B1_SIZE
    w2 = weights[i:i + W2_SIZE].reshape(N_HIDDEN, N_OUTPUTS)
    i += W2_SIZE
    b2 = weights[i:i + B2_SIZE]
    return NeuralNet(w1=w1, b1=b1, w2=w2, b2=b2)


def nn_to_weights(nn: NeuralNet) -> np.ndarray:
    """Pack NeuralNet into flat weight vector."""
    return np.concatenate([nn.w1.ravel(), nn.b1, nn.w2.ravel(), nn.b2])


def create_random_weights(rng: np.random.Generator) -> np.ndarray:
    """
    Create initial weights with FOOD-SEEKING BIAS.
    
    Instead of pure random Xavier init, we set up a baseline where:
    - Input[1] (food angle) strongly influences Output[0] (move angle)
    - Input[0] (food distance) influences Output[1] (speed — go faster when food is far)
    
    Then we add random noise so each organism is different.
    Evolution can completely override this starting bias.
    """
    weights = np.zeros(TOTAL_WEIGHTS, dtype=np.float64)
    i = 0

    # W1: Start with Xavier random
    scale1 = np.sqrt(2.0 / (N_INPUTS + N_HIDDEN))
    w1 = rng.normal(0, scale1 * 0.5, (N_INPUTS, N_HIDDEN))  # smaller random noise

    # Bias: input[1] (food angle) → hidden[0] and hidden[1] strongly
    w1[1, 0] += 1.2   # food angle -> hidden neuron 0
    w1[1, 1] += 0.8   # food angle -> hidden neuron 1
    
    # Bias: input[0] (food distance) → hidden[2] (for speed control)
    w1[0, 2] += 0.8   # food distance -> hidden neuron 2
    
    # Bias: input[5] (own energy ratio) → hidden[3] (for mate desire)
    w1[5, 3] += 0.6   # own energy -> hidden neuron 3

    weights[i:i + W1_SIZE] = w1.ravel()
    i += W1_SIZE

    # b1: small random
    weights[i:i + B1_SIZE] = rng.normal(0, 0.1, B1_SIZE)
    i += B1_SIZE

    # W2: Start with Xavier random
    scale2 = np.sqrt(2.0 / (N_HIDDEN + N_OUTPUTS))
    w2 = rng.normal(0, scale2 * 0.5, (N_HIDDEN, N_OUTPUTS))  # smaller random

    # Bias: hidden[0] → output[0] (move angle) — so food angle passes through
    w2[0, OUT_MOVE_ANGLE] += 1.0
    w2[1, OUT_MOVE_ANGLE] += 0.5
    
    # Bias: hidden[2] → output[1] (speed) — go faster when food is visible
    w2[2, OUT_SPEED_FACTOR] += 0.8
    
    # Bias: hidden[3] → output[3] (mate desire) — want to mate when energy high
    w2[3, OUT_MATE_DESIRE] += 0.5

    weights[i:i + W2_SIZE] = w2.ravel()
    i += W2_SIZE

    # b2: slight positive speed bias (always moving)
    b2 = np.zeros(B2_SIZE)
    b2[OUT_SPEED_FACTOR] = 0.3   # default: move at moderate speed
    weights[i:i + B2_SIZE] = b2

    return weights

# Network Model with Internal Complexity Bridging Artificial Intelligence and Neuroscience

## Overview

This project introduces a biologically-inspired network architecture that leverages **internal complexity** — the rich dynamical properties of individual neurons — rather than simply scaling up network size (external complexity). The core insight is that the internal dynamics of biological neurons, such as those described by the Hodgkin-Huxley (HH) model, provide representational power that can be captured efficiently in artificial spiking neural networks (SNNs).

## Motivation

Modern deep learning scales performance primarily through **external complexity**: adding more layers, widening networks, or increasing connections. However, biological neural systems achieve remarkable efficiency through the **internal complexity** of individual neurons — voltage-gated ion channels, multi-compartment dynamics, and rich membrane potential behaviors.

This work bridges the two approaches by:
- Formalizing the distinction between internal and external complexity
- Proposing a method to approximate complex biological neuron dynamics using simpler artificial units
- Demonstrating that internal complexity improves accuracy, robustness, and representational capacity without proportional compute cost

---

## Key Concepts

### External Complexity
The topological richness of a network:
- Enlarging width (more neurons per layer)
- Increasing depth (more layers)
- Adding multi-compartment structures

### Internal Complexity
The dynamical richness of individual neurons:
- Ion channel gating variables (Na⁺, K⁺ conductances)
- Membrane potential dynamics
- Spike generation and adaptation mechanisms

Higher internal complexity enables a neuron to encode more information per unit, achieving comparable representational capacity to much larger externally complex networks.

---

## Neuron Models

### Leaky Integrate-and-Fire (LIF)
The standard simplified neuron model used in most SNNs:

```
C · dV/dt = -(V - V_rest) / R + I
```

- **Pros**: Computationally cheap, easy to train
- **Cons**: Low internal complexity, limited dynamics

### Hodgkin-Huxley (HH)
The biologically realistic neuron model:

```
C · dV/dt = -g_Na · m³h(V - E_Na) - g_K · n⁴(V - E_K) - g_L(V - E_L) + I
```

With gating variables `m`, `h`, `n` governed by their own differential equations capturing Na⁺ and K⁺ channel dynamics.

- **Pros**: High biological realism, rich internal complexity
- **Cons**: Computationally expensive, harder to integrate into deep learning pipelines

---

## Proposed Architecture: LIF2HH Sub-Network

The central contribution is the **LIF2HH sub-network** — a structured group of interconnected LIF neurons that collectively **approximates the dynamics of a single HH neuron**.

### Core Idea

Rather than using one expensive HH neuron or one cheap LIF neuron, replace each neuron with a small LIF sub-network (`Iv LIF2HH`) whose collective behavior approximates the HH membrane potential and spike output.

### Approximation Theorem

**Theorem**: For any HH neuron with parameters within a bounded set, there exists an `Iv LIF2HH` sub-network that approximates the HH neuron's response with arbitrary precision. The approximation error can be made arbitrarily small by increasing the number of LIF units `v` in the sub-network.

The theoretical solution for the connection weights within the sub-network satisfies:

```
V_HH(t) ≈ Σ α_i · V_i(t)    (weighted sum of LIF membrane potentials)
Spike output via threshold crossing on the aggregated signal
```

### Simplified Variant: s-LIF2HH

A **simplified LIF2HH** (s-LIF2HH) variant reduces the sub-network size while retaining the key approximation properties. It uses:
- Fewer LIF units per sub-network
- Shared weight initialization based on the theoretical solution
- Learnable parameters fine-tuned via backpropagation through time (BPTT)

### Network Connection Types

| Connection Type | Description |
|---|---|
| HH connection | Direct HH-to-HH synaptic connections |
| Iv LIF2HH sub-network connection | Each HH neuron replaced by a LIF sub-network |
| s-LIF2HH sub-network connection | Simplified sub-network variant |

---

## Mathematical Framework

### LIF Sub-network Equations

For a sub-network with `v` LIF neurons approximating one HH neuron:

```
C_i · dV_i/dt = -(V_i - V_rest) / R_i + Σ_j w_ij · S_j(t) + I_ext

S_i(t) = 1  if V_i ≥ V_threshold
         0  otherwise
V_i ← V_reset  after spike
```

### HH Gating Variable Dynamics

```
dm/dt = α_m(V)(1 - m) - β_m(V) · m
dh/dt = α_h(V)(1 - h) - β_h(V) · h
dn/dt = α_n(V)(1 - n) - β_n(V) · n
```

Where `α_x(V)` and `β_x(V)` are the standard voltage-dependent rate functions.

### Mutual Information Metrics

Representational capacity is measured via mutual information:

- **I(X, Z)**: Mutual information between input `X` and latent representation `Z` — measures how much input information the network encodes (reflects network complexity)
- **I(Z, Y)**: Mutual information between representation `Z` and output `Y` — measures how much of the encoding is task-relevant (reflects representational capacity)

Higher `I(X, Z)` reflects greater network complexity; higher `I(Z, Y)` reflects better representational efficiency.

---

## Experiments

### 1. Image Classification (SNNs)

Architectures tested:
- Fully connected SNNs
- Convolutional SNNs

Models compared:
- Standard LIF networks
- HH networks
- 4× LIF networks (externally scaled to match HH complexity)
- s-LIF2HH networks

**Key Finding**: s-LIF2HH networks match or exceed HH network accuracy while using significantly fewer parameters and FLOPs than LIF networks scaled to equivalent external complexity.

### 2. Deep Reinforcement Learning

Tasks:
- **Inverted Pendulum**: Balance a pole on a cart (simpler control task)
- **Inverted Double Pendulum**: Balance a two-link pole system (harder control task)

Training used the SAC (Soft Actor-Critic) algorithm. Networks with HH and s-LIF2HH neurons served as both policy and Q-function approximators.

**Key Finding**: Networks with higher internal complexity (s-LIF2HH, HH) converge faster and achieve higher average rewards than LIF baselines. s-LIF2HH achieves near-HH performance at lower computational cost.

### 3. Robustness to Noise

Both **reward noise** and **state noise** were injected at varying Gaussian amplitudes during evaluation.

**Key Finding**: s-LIF2HH and HH networks are significantly more robust to input noise than LIF networks, maintaining higher accuracy and reward under perturbation. Internal complexity acts as a natural regularizer.

---

## Computational Efficiency

### Time Consumption

| Network | Inference | Inference + Backprop |
|---|---|---|
| LIF | Fastest | Fastest |
| HH | Slowest | Slowest |
| s-LIF2HH | Moderate | Moderate |

s-LIF2HH provides a practical middle ground — richer dynamics than LIF at significantly lower cost than full HH.

### FLOPs

s-LIF2HH networks require comparable FLOPs to HH networks but with fewer multiply operations due to binary spike encoding, making them hardware-friendly for neuromorphic deployment.

### Parameters

s-LIF2HH networks use **fewer trainable parameters** than equivalently performing LIF networks, because internal complexity reduces the need for wide or deep external topology.

---

## Summary of Results

| Metric | LIF | HH | s-LIF2HH |
|---|---|---|---|
| Classification Accuracy | Baseline | High | High (≈ HH) |
| RL Convergence Speed | Slow | Fast | Fast |
| Noise Robustness | Low | High | High |
| Inference Time | Fast | Slow | Moderate |
| Parameter Count | High | Medium | Low |
| FLOPs | Medium | High | Medium |
| I(X, Z) (complexity) | Low | High | High |
| I(Z, Y) (capacity) | Medium | Medium | Medium-High |

---

## Architecture Overview

```
Input Signal
    │
    ▼
┌──────────────────────────────────────────┐
│          s-LIF2HH SNN Layer              │
│                                          │
│   ┌──────┐   ┌──────┐   ┌──────┐        │
│   │ LIF  │   │ LIF  │   │ LIF  │  ...   │
│   │ sub- │   │ sub- │   │ sub- │        │
│   │ net  │   │ net  │   │ net  │        │
│   └──────┘   └──────┘   └──────┘        │
│   Each sub-net ≈ one HH neuron           │
└──────────────────────────────────────────┘
    │
    ▼
Output (class label / control action)
```

Each "neuron" in the network is a small sub-network of LIF units whose collective dynamics approximate a full Hodgkin-Huxley neuron, enabling the network to benefit from internal complexity while remaining trainable with standard gradient-based methods.

---

## Core Contributions

1. **Formalization** of internal vs. external complexity in neural networks, grounded in both neuroscience and information theory.

2. **LIF2HH approximation theorem**: rigorous proof that a LIF sub-network can approximate HH neuron dynamics to arbitrary precision.

3. **s-LIF2HH architecture**: a practical, trainable spiking neural network that captures biological internal complexity at moderate computational cost.

4. **Empirical validation** across image classification, reinforcement learning, and noise robustness benchmarks demonstrating that internal complexity is a viable and efficient axis for network improvement.

5. **Information-theoretic analysis** linking internal complexity to representational capacity via mutual information measures I(X, Z) and I(Z, Y).

---

## Methods

### Training Protocol
- **Surrogate gradient** method for backpropagation through spike discontinuities
- **Backpropagation Through Time (BPTT)** for temporal dynamics
- Standard Adam optimizer with learning rate scheduling
- 20 biological replicates per experiment; results reported as mean ± s.d.
- Statistical significance: two-sided t-test, P < 0.05

### Weight Initialization
- Sub-network weights initialized from the theoretical LIF2HH analytical solution
- Fine-tuned end-to-end during training

### Input Encoding
- Time-varying signals (square, sine, triangle, sawtooth) encoded as spike trains
- Spike-encoded inputs fed into LIF2HH sub-networks for equivalence validation

### Evaluation Tasks
- **Accuracy 1 / Accuracy 2**: Classification metrics across network types
- **Average reward**: RL performance over 1,000 time steps
- **Error rate**: Spike output approximation error vs. HH ground truth

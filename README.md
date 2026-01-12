# FMTL Framework for AUV Swarm Deep-Sea Exploration

## Overview

This repository contains the simulation code for the **Federated Multi-Task Learning (FMTL)** framework designed for Autonomous Underwater Vehicles (AUVs). The system simulates a deep-sea exploration mission where a swarm of AUVs collaboratively learns to map geological potentials (SMS deposits) using heterogeneous sensors under communication constraints.

## Key Features

* **Digital Twin Environment:** Simulates bathymetry, magnetic fields, and chemical plumes with realistic noise.
* **Federated Learning:** Implements `FederatedAUVClient` and `FederatedServer` for decentralized model training using `GeoSenseEncoder`.
* **Meta-Learning:** Includes a `MetaLearningModule` for rapid adaptation to new aquatic domains.
* **Explainable AI (FXAI):** Computes federated attribution maps to visualize feature importance across the swarm.
* **Adaptive Planning:** Uses `GeologicalPotentialMap` and information gain for path planning.

## Requirements

* Python 3.8+
* PyTorch
* NumPy, SciPy
* Scikit-learn
* Matplotlib, Seaborn

## Usage

Run the main simulation script:

```bash
python fmtl_auv_simulation.py
```

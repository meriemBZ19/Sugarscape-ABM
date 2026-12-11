# Sugarscape: Collective and Social Artificial Intelligence

**Module:** 6COM2012 – Social and Collective Artificial Intelligence  
**Programming Language:** Python  
**Project Type:** Agent-Based Modelling (ABM)

## Overview

This repository contains two Python implementations of the Sugarscape agent-based model, developed as part of the 6COM2012 Social and Collective Artificial Intelligence module.

The work explores how simple agent-level rules and interactions can produce complex collective behaviours and emergent patterns in a simulated environment.

The repository is organised into two separate sections to distinguish the assignment from the extended project.

## Repository Contents

### 1. Assignment – Breaking and Modifying the Sugarscape Model

The assignment implements the original Sugarscape model and investigates how changes to environmental conditions and agent behaviour affect the simulation.

Main components:

- **sugarscape.py:** Implementation of the original Sugarscape environment and agents.
- **experiments.py:** Baseline simulations and experiments involving different sugar regrowth rates, non-regrowing patches and agent vision.
- **extensions.py:** Additional mechanisms exploring lifespan, reproduction and economic trade.
- **csv/:** Simulation results and experimental data.
- **figures/:** Visualisations of the simulation results.

### 2. Project – Collective and Social Intelligence in Sugarscape

The project develops another Sugarscape implementation and investigates how additional social and economic mechanisms influence collective behaviour.

It contains five configurations:

| Configuration | Description |
|---|---|
| A – Base | Original model with starvation-based death |
| B – Reproduction and Death | Adds ageing and reproduction |
| C – Inheritance | Adds inheritance of wealth |
| D – Spice | Introduces a second resource without trading |
| E – Trade | Enables economic exchange between agents |

Main components:

- **sugarscape_model.py:** Core agent-based model.
- **run_simulations.py:** Executes the five experimental configurations.
- **analysis.py:** Analyses simulation results and generates figures.
- **data/:** CSV datasets and analysis results.
- **figures/:** Graphs and visualisations.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- SciPy

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/6COM2012-Sugarscape-ABM.git
cd 6COM2012-Sugarscape-ABM
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib scipy
```

## Running the Code

Each section should be run independently.

### Assignment

Navigate to the assignment folder:

```bash
cd assignment
```

Run the baseline and environmental experiments:

```bash
python experiments.py
```

Run the extended model experiments:

```bash
python extensions.py
```

### Project

Navigate to the project folder:

```bash
cd ../project
```

Run the simulations:

```bash
python run_simulations.py
```

Run the analysis after the simulations finish:

```bash
python analysis.py
```

To change the number of repeated simulation seeds:

```bash
python run_simulations.py --seeds 10
```

## Key Areas of Investigation

- Agent-based modelling and emergent behaviour.
- Resource distribution and population dynamics.
- Environmental constraints and agent vision.
- Reproduction, mortality and inheritance.
- Wealth inequality and economic trade.
- Statistical analysis and visualisation of simulation results.

## Learning Outcomes

These implementations demonstrate how individual agent decisions and interactions can influence larger social systems. They also provide practical experience in Python programming, simulation design, experimental testing, data analysis and interpreting emergent behaviour.

## Academic Context

Developed as coursework for the **6COM2012 – Social and Collective Artificial Intelligence** module.

**Author:** Meriem Boudebza   BSc Computer Science (AI), SEGi University / University of Hertfordshire



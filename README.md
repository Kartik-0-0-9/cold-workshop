# COLD'26 Workshop — Informative Path Planning with the GRG Planner

## Overview

Three robots survey a lake to map an algal bloom. Each robot has a limited
battery, every move costs one unit, every cell the robot enters is measured, and
every route must start and end at the dock.

The challenge is to decide **where to go** so that the robots learn as much as
possible about the whole lake within their budgets. This is the multi-robot
informative path planning problem.

The workshop combines Gaussian-process modelling, information theory and
recursive-greedy planning. Students will build the planner, test it against
baselines, run multi-robot experiments and present the results.

## Repository Guide

- `Docs/` contains the prerequisite reading material and workshop documents.
- `src/` will contain the workshop scripts and student code as tasks are
  released.
- `check_env.py` checks that all required Python packages are installed.

Run the package check from the repository root:

```bash
python check_env.py
```

## Workshop Structure

The workshop combines short theory sessions, hands-on implementation, daily
experiments and a final presentation. You will work through guided coding tasks
first, then explore open-ended questions by experimentation.

## Day 1

**Task 1 — Gaussian Process**
Implement GP regression on a random 2-D field.
- 1a `gp_posterior(X_train, y_train, X_test, …)` → posterior `mean` and `var` at the test points (build the RBF kernel, Cholesky-factor, solve).
- 1b `log_marginal_likelihood(...)` → the scalar `log p(y | X)`.
Plot shows **RMSE vs number of measured points** + the reconstructed field.

**Task 2 — Mutual Information**
- 2a `mutual_information(cov, idx_a, idx_b)` → `0.5 * (logdet AA + logdet BB − logdet AB)`.
- 2b `submodularity_experiment(cov, ...)` → a dict of diminishing-returns stats (`gains_A`, `gains_B`, `violations`, `max_violation`, `n_trials`, `tolerance`).
Plot shows the **MI-vs-size curve** and the **submodularity check**.

**Task 3 — Baselines (Lawnmower & Myopic)**
- 3a `lawnmower_plan(lake, budget, …)` → boustrophedon sweep, truncated to the move budget, returns a `Plan` (`route`, `selected`, `cost`, `info`, `feasible`).
- 3b `myopic_plan(lake, budget, start, end, …)` → adjacent-squares greedy (looks only at the 4 neighbours each step, picks highest MI), returns a `Plan`.
Plot compares **MI vs budget** and **runtime vs budget** for both.

## Team Allocation

| People | Task |
|---|---|
| Kartik Khurana  | 1  |
| Beniya F A  | 2  |
| Suwin Michael D Souza  | 2  |
| Ankita Sri S P  | 3  |
| Aditya Darshan G  |  3 |

If your task have sub-divisions you guys can choose which one you guys are doing among the pair. You can also help other guy's work and by which learn collectively.


## Prerequisite Reading Material

Before the workshop, read the
[COLD'26 prerequisite reading material](Docs/COLD%2026%20Informed%20path%20planning%20Prerequisite%20Reading%20Material.pdf).
It covers the background needed for the project. The reading material is also
available in the `Docs/` folder, and it includes textbook references if you want
to explore the topic further.

## Workshop Updates

This repository currently contains the tasks released for each day. New tasks
and instructions will be added as the workshop progresses.

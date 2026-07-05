# Agent Memory Index

This is the entry point for project memory.

Always read this file first when working in this project.

## Project

`bess-revenue-model-prototype`

Goal:
Build a lightweight Python prototype for BESS revenue modeling and dispatch optimization.

The prototype should help evaluate BESS revenue potential from historical prices and scenarios, especially for:

- standalone BESS
- co-location with PV/wind
- Day-Ahead market
- Intraday approximation or later extension
- basic operating constraints
- reproducible result visualizations

This is primarily a project evaluation / backtesting prototype, not a live trading bot.

## Core Files

- [hot.md](hot.md) — current working context, recent focus, immediate next steps
- [project_map.md](project_map.md) — project structure, module responsibilities, architecture boundaries
- [decisions.md](decisions.md) — important decisions, assumptions, simplifications, trade-offs, anti-patterns, open questions

## How to Use This Memory

Use this memory to answer:

- What is the project trying to do?
- Which model assumptions are currently active?
- Where should a change probably happen?
- What should not be duplicated?
- Which simplifications were deliberate?
- What is currently in progress?

Do not use this memory as a full substitute for reading source code.

Read source files before editing them.

## Task Routing

| If the task involves…                 | Read first                                                                                           |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| New/changed backtest or forecast mode | [knowledge/backtesting_modes.md](knowledge/backtesting_modes.md), [decisions.md](decisions.md)       |
| SMARD, MTU, price interpretation      | [knowledge/markets.md](knowledge/markets.md), [knowledge/data_sources.md](knowledge/data_sources.md) |
| New module, file layout, commands     | [project_map.md](project_map.md)                                                                     |
| Case YAML vs. run mode (oracle/naive) | [project_map.md](project_map.md) (`src/case_config.py`)                                              |
| Modeling assumption or simplification | [decisions.md](decisions.md)                                                                         |
| Current priorities / warnings         | [hot.md](hot.md)                                                                                     |

## Knowledge Pages

- [knowledge/markets.md](knowledge/markets.md) — Day-Ahead DE-LU, 15-min MTU ab 2025-10-01, sawtooth, data checks
- [knowledge/backtesting_modes.md](knowledge/backtesting_modes.md) — oracle, naive forecast, price-taker, roadmap
- [knowledge/data_sources.md](knowledge/data_sources.md) — SMARD download, CSV layout, what is not in git

Future (create when needed): `knowledge/bess_modeling.md`, `knowledge/solver_notes.md`

## Maintenance Rule

Keep this index short.

Update it only when new important memory pages or major project areas are added.

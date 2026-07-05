# AI Agent Setup — Kurzüberblick (für Menschen)

Dieses Repo nutzt **Cursor Rules** + **`agent_memory/`**, damit KI-Agenten das Projekt konsistent erweitern — ohne jedes Mal die ganze Codebase neu zu erkunden.

> Die Memory-Dateien sind primär **für Agenten** geschrieben (Englisch, knapp). Du musst sie nicht lesen, um das Modell zu nutzen — starte mit [README.md](README.md).

## Zwei Ebenen

```text
.cursor/rules/00-agent-os.mdc   →  Verhalten: Workflow, Qualität, wann Memory updaten
agent_memory/                  →  Wissen: Architektur, Entscheidungen, Domäne
src/, tests/                   →  Source of Truth (Code schlägt Memory)
```

## Was liegt wo?

| Pfad | Zweck |
|---|---|
| [agent_memory/index.md](agent_memory/index.md) | Einstieg für Agenten — Links zu allem Wichtigen |
| [agent_memory/hot.md](agent_memory/hot.md) | Aktueller Fokus, Status, Warnungen |
| [agent_memory/project_map.md](agent_memory/project_map.md) | Module, Ordner, Commands |
| [agent_memory/decisions.md](agent_memory/decisions.md) | Annahmen, Trade-offs, Anti-Patterns |
| [agent_memory/knowledge/](agent_memory/knowledge/) | Domänwissen (Markt, Backtest-Modi, Daten) |

## Typischer Agent-Workflow

1. `index.md` → `hot.md` lesen  
2. Je nach Task: `project_map.md`, `decisions.md`, oder `knowledge/*`  
3. Betroffene Source-Dateien lesen  
4. Änderung + `pytest`  
5. Memory nur updaten, wenn **Bedeutung** sich geändert hat (neuer Modus, neue Annahme, neues Modul)

## Warum das fürs Projekt Sinn macht

- **Explizite Modell-Annahmen** (Oracle vs. Naive, Price-Taker) bleiben dokumentiert  
- Agenten duplizieren weniger Logik und introduzieren seltener Lookahead-Bugs  
- Domänwissen (SMARD, 15-min MTU) liegt getrennt vom Code  

## Mensch vs. Agent

| | Sprache | Ort |
|---|---|---|
| Agent-Memory | Englisch | `agent_memory/` |
| Eigene Projektnotizen | Deutsch | `orienterung-init/` (optional im Repo) |
| Code & Tests | Englisch (Identifiers) | `src/`, `tests/` |

## Cursor Rule

Die Kernel-Rule liegt in [.cursor/rules/00-agent-os.mdc](.cursor/rules/00-agent-os.mdc) (`alwaysApply: true`).

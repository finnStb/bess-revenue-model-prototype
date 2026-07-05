# Markets — Day-Ahead DE-LU

Context for SMARD Day-Ahead prices and how to interpret them in this prototype.

See also: [decisions.md](../decisions.md) (DE-LU resolution switch 2025-10-01). Data loading: [data_sources.md](data_sources.md).

---

## Day-Ahead ≠ ein Preis pro Stunde (ab 01.10.2025)

Der Day-Ahead-Markt wird **einmal am Vortag** gecleart (SDAC/EPEX, ~12:00 CET).

Ab **Liefertag 01.10.2025** (Handelstag 30.09.2025) sind das nicht mehr nur 24 Stundenprodukte, sondern **96 einzelne 15-Minuten-Market-Time-Units** pro Tag.

```text
Eine Auktion am Vortag  ≠  ein Preis pro Stunde

Eine Auktion am Vortag  →  Preise für viele einzelne Lieferintervalle
```

Quellen: [EPEX SPOT — 15-minute products in SDAC](https://www.epexspot.com/en/15-minute-products-market-coupling), SMARD filter 4169 (quarterhour).

Vor 01.10.2025: Day-Ahead DE-LU faktisch **stündlich** (in SMARD quarterhour-CSV oft 4 identische QH-Slots pro Stunde).

---

## Sawtooth / Zahnsäge-Muster nach 01.10.2025

Innerhalb einer Stunde können Preise z. B. so aussehen:

```text
12:00 niedrig → 12:15 höher → 12:30 noch höher → 12:45 am höchsten
```

Das ist **nicht** „später nochmal gehandelt“, sondern der Clearing-Preis **je 15-min-Lieferperiode** aus einer Auktion.

Modo Energy beschreibt nach der ersten 15-min-Day-Ahead-Auktion in DE ein erhaltenes **„sawtooth“**-Muster — thermische Gebote ankern teils noch an Stundenlogik, während EE/Last/Bilanzierung echte Viertelstunden-Strukturen haben.

**Urteil für dieses Projekt:**

- Muster **schon in rohen SMARD-15-min-Werten** sichtbar → wahrscheinlich **echt**
- Muster **erst nach Resampling/Merging** → wahrscheinlich **Datenfehler**

```text
Observed quarter-hour sawtooth patterns after 2025-10-01 are treated as market data, not smoothed.
```

---

## BESS-Modell: 15-min-Preise unverändert nutzen

Ab 01.10.2025:

```text
price[t]     = Preis für diese Viertelstunde (EUR/MWh)
dt_hours     = 0.25
energy_mwh   = power_mw * 0.25
```

**Nicht glätten, nicht auf Stunden mitteln** — das würde kurze Arbitragefenster verstecken.

Sawtooth kann BESS-Erlöse **relevant** beeinflussen (zusätzliche kurze Spreads innerhalb der Stunde).

Implementiert via `timestep_hours: auto` + `apply_de_lu_day_ahead_resolution()`.

---

## Daten-Checks vor Vertrauen in Plots/Optimierung

Vor dem Rückschluss „Bug im Code“ prüfen:

1. Rohdaten plotten **bevor** resampled/merged wird
2. Keine Interpolation zwischen Stunden- und Viertelstundenpreisen
3. Keine falsche Sortierung nach Timestamp-String
4. UTC → `Europe/Berlin` sauber (`pd.to_datetime(..., utc=True).dt.tz_convert(...)`)
5. Zeitumstellungstage (März/Oktober) separat ansehen
6. Region konsistent **DE-LU** (Filter 4169), keine gemischten Gebiete
7. Stichproben-Tag im SMARD-Webinterface gegen eigenen Plot vergleichen

Kritisch:

```python
df["timestamp"] = pd.to_datetime(ms, unit="ms", utc=True)
df["timestamp"] = df["timestamp"].dt.tz_convert("Europe/Berlin")
```

Nicht naive Datetimes bauen und nachträglich raten.

---

## Referenzen

- EPEX: 15-min MTU in SDAC Day-Ahead — https://www.epexspot.com/en/15-minute-products-market-coupling
- Modo Energy: sawtooth after first 15-min DA auction in Germany — https://modoenergy.com/research/en/germany-day-ahead-sdac-15-min-quarter-hour-hourly-epex-update-sawtooth-intraday-trading-bess-batteries
- SMARD API: https://github.com/bundesAPI/smard-api

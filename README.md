# HomeHeatGuard

Physiology-informed IoT–edge early warning of occupant heat strain in dwellings during heatwave power outages.

This repository contains the simulation code, weather data, edge-emulator tables and scenario-level results for the paper:

> Nasralla, M.; Shatarat, N.K.; Barham, D. *HomeHeatGuard: Physiology-Informed IoT–Edge Early Warning of Occupant Heat Strain in Dwellings during Heatwave Power Outages.* Submitted to *Applied Sciences* (MDPI), 2026.

![Architecture](figures/Figure1.png)

## What the study does

* **Dwelling model** – ISO 13790 5R1C top-floor zone (100 m², 5-min step) for three archetypes: an uninsulated Riyadh villa, an Amman top-floor apartment and a Belfast masonry house, with six envelope measures and their combination.
* **Occupant model** – JOS-3 thermoregulation for a young (35 y) and an older (78 y) adult. Danger = core temperature ≥ 38 °C or net water loss ≥ 2 % of body mass.
* **Scenarios** – hottest five days of each summer 2019–2025 in each city (21 heatwaves), 12 outage start times, 48 h outages: 1764 outages × 2 occupants = 3528 cases.
* **Edge physiology emulator** – three 27 × 7 lookup tables per occupant (equilibrium core temperature, time constant, sweat rate) that reproduce JOS-3 core temperature within 0.02 K and water loss within about 2 % at roughly 1/3000 of the cost.
* **Warning policies** – HHG-Dual (emulated core + water loss with a short look-ahead), HHG-Dose (Miner-rule dose), Temp-31 (indoor air 31 °C) and HI-Danger (heat index 39.4 °C). Settings are chosen on 2019–2022 heatwaves and tested on 2023–2025.
* **Delivery model** – probability that home Wi-Fi, NB-IoT or a community LoRaWAN gateway is still powered when the alert is raised.

## Key results (held-out heatwaves 2023–2025)

| Policy | Actionable warnings (1–12 h before danger) | False alarms |
|---|---|---|
| HHG-Dual | 99.0 % (873/882) | 2.7 % (17/630) |
| HHG-Dose | 94.0 % | 3.7 % |
| HI-Danger | 28.6 % | 2.1 % |
| Temp-31 | 5.4 % | 21.3 % |

## Repository layout

```
hhg/                 Python package
  weather.py         Open-Meteo loading, heatwave selection, façade irradiance
  building.py        5R1C zone model, archetypes, envelope variants
  occupant.py        occupant profiles and JOS-3 trajectories
  physiology.py      danger criteria, JOS-3 lookup, heat-dose rates, edge emulator
  warning.py         online forecast, estimator states, alert policies, delivery model
scripts/
  01_simulate.py     all 1764 outages (writes results/trajectories.pkl, ~1 h on 4 cores)
  02_lookup.py       JOS-3 constant-exposure lookup and emulator tables (~4 min)
  03_evaluate.py     calibration on 2019–2022, test on 2023–2025, delivery
data/
  weather/           hourly Open-Meteo (ERA5-based) data, May–Sep 2019–2025
  heatwave_events.csv
results/
  scenario_results.csv   time to danger and alert times for all 3528 cases
  heldout_results.csv    calibration and test performance with Wilson 95 % CIs
  envelope_gains.csv     median gain in time to danger per measure (bootstrap CIs)
  sensitivity_heldout.csv
  emulator_tables.npz    edge-emulator lookup tables
  jos3_lookup.pkl        JOS-3 constant-exposure trajectories
figures/             figures of the paper
```

`results/scenario_results.csv` columns: `TTD` is the time to danger in hours from outage start (`inf` = no danger within 48 h); `a_<policy>` is the alert time in hours (`inf` = no alert); `core_first` marks cases in which the core limit was reached before the dehydration limit.

## Reproducing

```bash
pip install -r requirements.txt
python scripts/02_lookup.py      # lookup and emulator tables
python scripts/01_simulate.py    # all outage scenarios
python scripts/03_evaluate.py    # calibration, held-out test and delivery
```

The random seed of the sensor and forecast errors is fixed (7), but results can differ slightly from the paper with other library versions.

## Data licence

Weather data: [Open-Meteo](https://open-meteo.com) historical weather API (ERA5-based reanalysis), CC BY 4.0. Code and results: MIT licence.

## Funding

Research, Development and Innovation Authority (RDIA), Saudi Arabia, grant 13292-psu-2023-PSNU-R-3-1-EF-, and Prince Sultan University.

## Contact

Prof. Moustafa Nasralla, Smart Systems Engineering Laboratory, Prince Sultan University — mnasralla@psu.edu.sa

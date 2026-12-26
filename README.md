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

### Comparison with alternative warnings and robustness (`scripts/04_robustness.py`)

All methods use the same noisy sensor readings and are calibrated on 2019–2022 with the same rule.

| Method (held-out, physiology known) | Actionable | False alarms |
|---|---|---|
| HHG-Dual | 99.0 % | 2.7 % |
| Hydration channel only | 98.4 % | 2.2 % |
| Core temperature only (Ethos-like) | 29.1 % | 0.8 % |
| Forecast indoor temperature (Gustin-type, tuned) | 31.7 % | 1.9 % |
| Indoor air temperature (tuned) | 33.7 % | 1.1 % |
| Heat index (tuned) | 33.2 % | 3.3 % |
| Indoor WBGT (tuned) | 16.8 % | 2.9 % |

With individual variability in fluid replacement (±0.2), sweat rate (lognormal, SD 0.2) and core temperature (SD 0.2 K), HHG-Dual gave 47.7 % actionable warnings (23.2 % false alarms), against at most 35.9 % for the environmental warnings; with logged water intake it gave 69.1 % (5.4 % false alarms). The 99 % result is therefore an upper bound for a gateway that knows the occupant's physiology.

![Comparison](figures/Figure6.png)

### Adaptive comfort (`scripts/05_adaptive_comfort.py`)

Indoor operative temperature during each outage scored against the EN 16798-1 Category II adaptive limit (median hours and degree-hours above the limit over 48 h). Comfort and safety rank the envelope measures alike (Spearman −0.86 in Riyadh, −0.96 in Amman); roof insulation is the best single measure on both. In Riyadh the running mean outdoor temperature exceeds the standard's 30 °C bound, so those values are indicative.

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
  04_robustness.py   comparison with alternative warnings, mismatch and variability tests
  05_adaptive_comfort.py  EN 16798-1 adaptive comfort of the envelope variants (dwelling model only, ~1 min)
data/
  weather/           hourly Open-Meteo (ERA5-based) data, May–Sep 2019–2025
  heatwave_events.csv
results/
  scenario_results.csv   time to danger and alert times for all 3528 cases
  heldout_results.csv    calibration and test performance with Wilson 95 % CIs
  envelope_gains.csv     median gain in time to danger per measure (bootstrap CIs)
  sensitivity_heldout.csv
  comparison_heldout.csv   all warning methods on the held-out heatwaves (Table 6)
  mismatch.csv             wrong fluid-replacement assumption and wrong profile
  variability.csv          individual variability, with and without logged intake (Figure 6c,d)
  window_sensitivity.csv   actionable share for other warning windows
  bootstrap_heatwave.csv   heatwave-clustered bootstrap intervals of the differences
  adaptive_comfort.csv     hours and degree-hours above the EN 16798-1 limits for every outage
  adaptive_comfort_summary.csv  medians by city and envelope variant (Table 4)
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
python scripts/04_robustness.py  # comparison with alternative warnings and robustness tests
python scripts/05_adaptive_comfort.py  # adaptive comfort of the envelope variants
```

The random seed of the sensor and forecast errors is fixed (7), but results can differ slightly from the paper with other library versions.

## Data licence

Weather data: [Open-Meteo](https://open-meteo.com) historical weather API (ERA5-based reanalysis), CC BY 4.0. Code and results: MIT licence.

## Funding

Research, Development and Innovation Authority (RDIA), Saudi Arabia, grant 13292-psu-2023-PSNU-R-3-1-EF-, and Prince Sultan University.

## Contact

Prof. Moustafa Nasralla, Smart Systems Engineering Laboratory, Prince Sultan University — mnasralla@psu.edu.sa

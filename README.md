# Wrist-worn heat-strain and hydration monitoring: simulation and public-data test

Code and data for the paper "Wrist-Worn Heat-Strain and Hydration Monitoring: A Review, Proposed Design and Simulation Study"
(Jackson Daniel, S. Prasannaa Babu, A. Thanuja, S. S. Sarweshvaran; Department of Biomedical Engineering, KIT, Coimbatore).

**The simulated data are synthetic. No human or hardware data were collected for this study.**

## Contents
- `code/simulate_heat.py` - cohort simulator and main analysis (seed 2026)
- `code/extra_sims.py` - new weather, missing sensors, alert threshold, calibration
- `code/prospie_test.py` - test on the public PROSPIE dataset
- `data/simulated_shifts.csv.gz` - 80 virtual workers x 240 min = 19,200 records
- `results/` - numerical output of the three scripts

## Run
    pip install -r requirements.txt
    python code/simulate_heat.py results
    python code/extra_sims.py results
    python code/prospie_test.py "Prospie dataset_open access V3.xlsx"

## Main data columns
`worker`, `t` (min), `tc` (core temperature, degC), `hr` / `hr_true` (bpm), `tsk` (skin temperature),
`ta` (air temperature), `rh` (%), `act` (activity), `eda`, `sweat` / `sweat_true` (mL/min), `na` (sweat sodium, mmol/L),
`loss` (cumulative sweat loss, L), `deficit` (% body mass), `mass` (kg), `bsa` (m^2).

## PROSPIE data
Not redistributed here. Download it from https://doi.org/10.17028/rd.lboro.26076577 (CC BY-NC 4.0, Loughborough University).

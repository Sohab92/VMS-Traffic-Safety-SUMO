# VMS Strategies for Traffic Safety: SUMO Microsimulation

Python scripts for my M.Sc. research at Çankaya University (Civil Engineering, Roads and Transportation). The work uses SUMO and TraCI to test how variable message sign (VMS) strategies affect traffic safety and efficiency, with driver compliance, adverse weather and automated vehicles (AVs) as factors.

There are three studies:

| Folder | Study |
|---|---|
| `bridge_no_av/` | 15 Temmuz Şehitler Bridge, Istanbul: human-driven traffic |
| `bridge_av/` | The same bridge with AV penetration added as a factor |
| `highway_d200_av/` | D200 (Eskişehir Road), Ankara, westbound: mixed human and AV traffic |

## Study design

- **VMS strategies:** S0 no sign, S1 advisory speed, S2 headway advice, S3 lane-change restriction, S4 large-vehicle control (speed and right lane), S5 combined
- **Advisory speed:** 60, 70, 80, 90 km/h
- **Compliance:** 25, 50, 75, 100%, drawn once per vehicle
- **Weather:** dry, rain and fog
- **Demand:** 80, 100, 120% of the counted flow
- **Large-vehicle share:** 1×, 2×, 3× the observed level
- **AV penetration (AV studies):** 20–100% in steps of 20%; the bridge study without AVs is the 0% level
- **Safety measures:** TTC, MTTC, DRAC, PSD, PICUD, time headway and others, counted as conflict episodes per 100 veh-km

## Workflow

Scripts are run in this order inside each folder:

1. `check_network.py`: checks speed steps along the vehicle path in the network
2. `validate_strategies.py`: test run of each VMS strategy against the no-sign case
3. `Bridge_simulation.py` / `Highway_simulation.py`: runs one scenario (also used with SUMO-GUI)
4. `run_batch.py`: runs the full factor matrix in parallel and writes `results/batch_results.csv`
5. `traci_dynamic_interactions.py`: surrogate safety measure engine, called by the simulation script
6. `Plot_batch.py`, `Plot_result.py`: figures
7. `Stage3_prediction.py`: threshold-based risk labels and prediction models
8. `NSGA2_optimization.py`, `NSGA2_optimization_measured.py`: Pareto fronts from predicted and from measured results
9. `ModelB_intervention.py`: model that recommends a VMS setting for a given traffic condition
10. `tau_sensitivity.py`, `weather_sensitivity.py`: sensitivity tests on headway and weather parameters

Other scripts:

- `simple_models.py`: numpy-only versions of the models used
- `bridge_av/av_decel_check.py`: diagnostic run for the AV deceleration setting
- `highway_d200_av/merge_results.py`: joins two batch result files
- `highway_d200_av/*_3ind*.py`: versions of the prediction and optimisation steps with three indicators

### Notes

- In the highway study, gradual and instant speed adaptation at the sign use the same scripts. Set `VMS_MODE = 'gradual'` or `VMS_MODE = 'instant'` in `Highway_simulation.py`.
- `REPS` in `run_batch.py` sets the number of repetitions per combination. The studies used 10.
- The AV levels to run are set in `AV_LEVELS` (`bridge_av/run_batch.py`) and `AV_SHARES` (`highway_d200_av/Highway_simulation.py`).

## Requirements

- SUMO 1.27.1, with the `SUMO_HOME` environment variable set
- Python 3.14
- Python packages: see `requirements.txt`

```
pip install -r requirements.txt
```

The SUMO network, route and configuration files and the result files are not included in this repository. They are available from the author on reasonable request.

## Publication

Abed, S., Yıldırım, Z.B., & Almusawi, A. (2026). Compliance-Dependent Effects of Variable Message Sign Strategies on Bridge Traffic Safety and Efficiency: A Microsimulation Study of the 15 Temmuz Şehitler Bridge, Istanbul. *Systems*, 14(12), 1577. https://doi.org/10.3390/systems14121577

## Author

Sohaib Abed, M.Sc. student, Civil Engineering, Çankaya University, Ankara, Turkey
Supervisor: Dr. Ali Almusawi · Co-supervisor: Dr. Zeynel Baran Yıldırım

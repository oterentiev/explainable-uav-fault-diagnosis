# Explainable UAV Fault Diagnosis

**Software version:** 1.0.1  
**Author:** Volodymyr Lytvynenko  
**License:** MIT

The `uav_twin_diagnostic-v1.py` script performs multi-label fault diagnosis using recorded unmanned aerial vehicle (UAV) telemetry. It trains separate logistic regression models for the motor, inertial measurement unit (IMU), and communication link. For each component, the program computes instantaneous and exponentially smoothed scores, generates binary alarms, and reports the contribution of each input channel.

## 1. Requirements and installation

Python 3.12 is recommended. The required Python packages are listed in `requirements.txt` (NumPy, pandas, and scikit-learn).

Download or clone the repository and open a terminal in its root directory. Create a virtual environment and install the dependencies.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\uav_twin_diagnostic-v1.py --help
```

**Linux and macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python uav_twin_diagnostic-v1.py --help
```

## 2. CSV data format

The examples below assume that the labeled training dataset is located at `data/uav_scdbn_synthetic_200x4.csv` and the telemetry file to be diagnosed is located at `data/telemetry.csv`. Replace these paths with the actual locations of your files.

**The CSV datasets are not included in this repository.** The reference training dataset, `uav_scdbn_synthetic_200x4.csv`, can be requested directly from the software author, Volodymyr Lytvynenko, by email at [immun56@gmail.com](mailto:immun56@gmail.com). Researchers should contact the author to request access to this dataset. You may also supply your own data files that follow the column requirements below.

| Purpose | Required columns |
| --- | --- |
| Observation identifiers | `scenario`, `run_id`, `t` |
| Motor telemetry | `thrust2`, `current2`, `rpm2`, `roll_accel`, `load` |
| IMU telemetry | `gyro_bias_obs` |
| Communication telemetry | `rssi`, `ber`, `telemetry_delay` |
| Training labels only | `motor_deg`, `imu_deg`, `comm_deg` |

Each row represents one observation. The key `(scenario, run_id, t)` must be unique. The identifier columns must not contain missing values; time, telemetry measurements, and required training labels must contain finite numeric values. A label of `0` represents a normal state, while a positive value represents degradation. Negative labels are not allowed. For prediction, only the observation identifiers and telemetry feature columns are required; training labels are not needed.

## 3. Training and evaluation

Run the following command from the repository root:

```powershell
.\.venv\Scripts\python.exe .\uav_twin_diagnostic-v1.py train --csv "data/uav_scdbn_synthetic_200x4.csv" --output "results_uav" --seed 42
```

The program splits the **unique `run_id` values** into approximately 60/20/20 proportions for training, validation, and testing. All observations associated with a given `run_id` are assigned to the same subset. Each component must have examples of both classes in the training and validation subsets. Alarm thresholds are selected on the validation subset by maximizing balanced accuracy; final metrics are calculated on the test subset. The default value of `--seed` is `42`.

If `train --data-dir "data"` is supplied without `--csv`, the script searches the specified directory for `uav_scdbn_synthetic_200x4.csv`. If that file is not present, it searches for a single file matching `uav_scdbn_synthetic_200x4(*).csv`. If `--output` is omitted, results are saved in `results_uav` inside `--data-dir`. If `--data-dir` is not specified, the directory containing the script is used.

## 4. Diagnosing new telemetry

```powershell
.\.venv\Scripts\python.exe .\uav_twin_diagnostic-v1.py predict --csv "data/telemetry.csv" --model "results_uav/model.json" --output "results_uav/diagnoses.csv"
```

The `predict` command requires `--csv`. By default, the model and output paths are `results_uav/model.json` and `results_uav/diagnoses.csv` inside `--data-dir`. Explicitly specified relative paths are resolved from the terminal's current working directory.

## 5. Output files

| File | Contents |
| --- | --- |
| `model.json` | Input features, standardization parameters, logistic regression weights and intercepts, the smoothing coefficient, and alarm thresholds. |
| `metrics.json` | Split identifiers, multi-label exact-match rates, false-alarm rates on normal observations, and component-level F1 scores and balanced accuracy. The `s4_dual_exact_match` metric reports exact-match performance for observations in scenario `S4` where both the motor and IMU degradation labels are positive. A metric is `null` when the corresponding subset or class is absent. |
| `test_diagnoses.csv` | Diagnoses and the true binary target labels (`motor_target`, `imu_target`, and `comm_target`) for the test subset. |
| `diagnoses.csv` | Diagnoses generated for a new telemetry CSV file. |

In the diagnosis tables, `*_logit` is the score on the logit (log-odds) scale, `*_threshold` is the alarm threshold, and `*_alarm` is the binary decision (`0` or `1`). The `*_contrib_*` columns contain the contribution of individual input channels, while `*_top_channel` identifies the channel with the largest absolute contribution. The `instant` and `smooth` suffixes distinguish instantaneous and smoothed scores, respectively. Exponential smoothing is applied separately to each `(scenario, run_id)` group in ascending order of `t`.

## 6. Citation

If you use this software in research, please cite the software record associated with the release. The citation metadata are provided in `CITATION.cff` and can be imported by citation managers that support Citation File Format.

## 7. License

This project is distributed under the MIT License. See the `LICENSE` file for the complete license text.

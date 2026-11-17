# Measured results

Stage resets start at source frame 200 with both hinges already partly opened. They do not demonstrate the full folding-to-open task.

| Experiment | Source frames | RMSE lower/upper deg | Goal hold s | Max base drift mm | Max overlap mm | Local goal + safety |
|---|---|---|---|---|---|---|
| v2_upper_nominal | [200, 324] | 9.23/38.04 | 0.00 | 0.0 | 1.74 | False |
| v2_upper_no_contact | [200, 324] | 8.27/38.60 | 0.00 | 0.0 | 0.00 | False |
| v2_fixed_upper_s7 | [200, 324] | 2.13/3.29 | 1.03 | 0.0 | 0.96 | True |
| v2_fixed_upper_s11 | [200, 324] | 1.60/3.27 | 1.20 | 0.0 | 1.04 | True |
| v2_fixed_upper_s19 | [200, 324] | 2.30/4.04 | 1.00 | 0.0 | 1.04 | True |
| v2_free_upper | [200, 324] | 4.52/11.63 | 0.00 | 51.3 | 1.44 | False |
| v2_free_upper_right_only | [200, 324] | 7.59/44.67 | 0.00 | 46.8 | 0.96 | False |
| v2_free_preload | [200, 324] | 2.28/12.22 | 0.00 | 52.2 | 1.66 | False |
| v2_fixed_full | [80, 324] | 67.17/37.54 | 0.00 | 0.0 | 0.76 | False |
| v2_fixed_hybrid | [80, 324] | 3.40/6.79 | 2.17 | 0.0 | 1.40 | False |
| v2_fixed_hybrid_slow | [80, 324] | 3.93/6.89 | 4.47 | 0.0 | 1.91 | True |
| v2_fixed_hybrid_slow_s11 | [80, 324] | 4.15/6.57 | 4.33 | 0.0 | 1.19 | True |
| v2_free_hybrid_slow | [80, 324] | 61.83/33.47 | 0.00 | 79.4 | 5.71 | False |
| v2_control_replay_on | [80, 324] | 3.93/6.89 | 4.47 | 0.0 | 1.91 | True |
| v2_control_replay_off | [80, 324] | 67.17/37.62 | 0.00 | 0.0 | 0.00 | False |

All listed runs use passive object hinges; only bounded robot actuators are controlled. See each report for effective model, assumptions and initialization.
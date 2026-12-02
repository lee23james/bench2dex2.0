# Wuji v4 open-loop review

E2 seed 97 environment 33, physical rank 1. Offline joint and fixture checks passed.

The package stores right-hand measured and commanded angles with mount poses in world and stand coordinates. The 30 Hz half-speed variant uses cubic Hermite position interpolation and quaternion SLERP. Arm IK and calibration must be checked on the selected installation before playback.

[Safety data](openloop_safety_audit.json) · [Original](trajectory_30hz.npz) · [Half-speed](trajectory_half_speed_30hz.npz) · [Replay](top1_replay.mp4)

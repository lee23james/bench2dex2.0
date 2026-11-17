#!/usr/bin/env bash
set -euo pipefail
# Isolated real SAM3D/Fast-SAM3D and AdaDex HOI experiment.
# Requires the recorded model weights, original inputs and separate environments.
exec bash /home/guagua/adadex-hoi/scripts/v2/reproduce.sh "$@"

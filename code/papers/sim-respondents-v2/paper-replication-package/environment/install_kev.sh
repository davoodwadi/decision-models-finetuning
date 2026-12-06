#!/usr/bin/env bash
# Install the bundled copy of the kev library (environment/kev, see environment/kev/NOTICE.md).
#
# Run from the package root, inside the Python environment that already has requirements.txt installed:
#     bash environment/install_kev.sh
#
# The copy is upstream commit 2074cc4 with the two edits in environment/kev-2074cc4.patch.
# It is installed with --no-deps because requirements.txt already fixes every dependency version.
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KEV_DIR="$PACKAGE_DIR/environment/kev"

python -m pip install --no-deps -e "$KEV_DIR"

python - <<'PYEOF'
import inspect
import kev.model

init_parameters = inspect.signature(kev.model.DecisionModel.__init__).parameters
if "lora_alpha" not in init_parameters:
    raise RuntimeError("kev installed without the paper's edits: DecisionModel.__init__ has no lora_alpha argument")
print("kev (upstream 2074cc4 with the paper's edits) installed from environment/kev")
PYEOF

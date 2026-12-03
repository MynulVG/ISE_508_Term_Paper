#!/bin/bash
# One-time setup for notebook 08 (foundation models). Run on the LOGIN node (it has internet):
#   bash hpc/setup_foundation_models.sh
# 1) installs PyTorch (CUDA 12.8 build, works with the cluster's CUDA 12.9 driver) and the three model
#    packages into your JupyterLab environment, 2) downloads the model weights into your project space,
#    so the GPU nodes (no internet) can load them offline.
set -euo pipefail
ENV=${ENV:-/project/$USER/envs/lab}
export HF_HOME=${HF_HOME:-/project/$USER/hf_cache}
mkdir -p "$HF_HOME"
PY="$ENV/bin/python"
echo "Python: $($PY --version)  |  env: $ENV  |  weights: $HF_HOME"

# PyTorch with CUDA 12.8 (the default PyPI wheel may need a newer driver than the cluster has)
"$PY" -m pip install --upgrade-strategy only-if-needed torch --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install --upgrade-strategy only-if-needed "chronos-forecasting>=2.3" "tirex-ts>=1.4" "timesfm>=3.0" huggingface_hub

# download weights (about 1.5 GB in total)
"$PY" - <<'EOF'
from huggingface_hub import snapshot_download
for repo in ["amazon/chronos-2", "google/timesfm-2.5-200m-pytorch", "NX-AI/TiRex"]:
    p = snapshot_download(repo)
    print("downloaded", repo, "->", p)
EOF

# check that the numerical stack used by notebooks 00-07 still imports
"$PY" -c "import numpy, pandas, numba, statsforecast, torch, chronos, tirex, timesfm; print('numpy', numpy.__version__, '| numba', numba.__version__, '| torch', torch.__version__, '| CUDA build', torch.version.cuda)"
echo "Setup done. Weights are in $HF_HOME"

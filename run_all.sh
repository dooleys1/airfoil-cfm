#!/usr/bin/env bash
# Reproduce every number, table and figure in the report (a few minutes on a laptop CPU).
set -euo pipefail
cd "$(dirname "$0")"

python scripts/01_build_dataset.py          # data/dataset.npz + go/no-go report
python scripts/02_toy_2d.py                 # 2D sanity check
for seed in 0 1 2; do
  python scripts/train.py --config configs/cfm.yaml --seed "$seed"
  python scripts/train.py --config configs/regression.yaml --seed "$seed"
done
python scripts/evaluate.py --seeds 0 1 2    # results/eval/*.csv
python scripts/make_figures.py              # figures/ and report/tables/
# Optional: build XFOIL and re-score every test candidate with it (~20 min)
if [ "${WITH_XFOIL:-1}" = 1 ]; then
  [ -x third_party/Xfoil/bin/xfoil ] || ./scripts/install_xfoil.sh
  PYTHONPATH=scripts python scripts/xfoil_check.py --seeds 0 1 2
fi
pytest -q tests

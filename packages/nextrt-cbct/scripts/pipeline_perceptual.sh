#!/usr/bin/env bash
# Perceptual-sweep -> recipe lock -> full-run pipeline.
# Run on the 5090 (latim5090) as:  bash scripts/pipeline_perceptual.sh
# (the caller launches it with nohup so it survives ssh disconnect).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
R=/home/vincent/DATA/nextrt_runs
LOG="$R/pipeline.log"
exec > >(tee -a "$LOG") 2>&1

echo "==== pipeline start $(date -Is) ===="
echo "venv: $($PY -c 'import torch;print(torch.__version__)')"

best_marker="$R/BEST_LAMBDA.txt"
declare -A MAE
MAE[10]=104              # previous fixed-AE result (bounded norm), rounded

# ---------- 1. perceptual-lambda sweep (5, 20) on the AB-8 cache ----------
for L in 5 20; do
  cfg="configs/probe_sweep_l${L}.yaml"
  sed -e "s/^  lambda_perceptual: .*/  lambda_perceptual: ${L}.0/" \
      -e "s/^  experiment: .*/  experiment: probe_sw_l${L}/" \
      configs/probe_5090_perceptual.yaml > "$cfg"
  echo "--- sweep lambda=$L ---"
  "$PY" -m nextrt.cbct.cli train -c "$cfg" --workers 4 2>&1 | tail -3
  m=$("$PY" -c "
import json
rows=[json.loads(l) for l in open('$R/probe_sw_l${L}/log.jsonl') if json.loads(l).get('kind')=='train']
v=[r['val_mae_hu'] for r in rows if 'val_mae_hu' in r]
print(int(round(min(v))) if v else 9999)")
  MAE[$L]=$m
  echo "lambda=$L -> best val MAE-HU = $m"
done

echo "--- sweep table ---"
for L in 5 10 20; do echo "  lambda=$L : ${MAE[$L]:-?} HU"; done

# pick min (tie -> keep the lower lambda)
best=5
for L in 10 20; do
  a=${MAE[$best]:-9999}; b=${MAE[$L]:-9999}
  if [ "$b" -lt "$a" ] 2>/dev/null; then best=$L; fi
done
echo "BEST lambda = $best (val MAE-HU ${MAE[$best]})"
echo "$best ${MAE[$best]}" > "$best_marker"

# ---------- 2. build a full-run config (full dataset, best lambda) ----------
FULLCFG=configs/rrdb2d_perceptual_5090.yaml
"$PY" - <<PY
from nextrt.cbct.config import Config
c = Config.from_yaml("configs/probe_5090_perceptual.yaml")
# full data set
c.data.max_subjects_per_anatomy = 0
c.data.cache_dir = "/home/vincent/DATA/nextrt_cache"
# enhance: all anatomies, 100 epochs, larger batch, compile for the full run
c.data.anatomies = ("AB","TH","HN")
c.train.experiment = "rrdb2d_perceptual_abthhn_lam$best"
c.train.epochs = 100
c.train.batch_size = 32
c.train.num_workers = 8
c.train.compile = True
c.train.compile_mode = "reduce-overhead"
c.train.out_dir = "/home/vincent/DATA/nextrt_runs"
c.train.warmup_epochs = 2
c.train.warmup_lambda_l1 = 100.0
c.loss.lambda_perceptual = float($best)
c.loss.perceptual_ae = "$R/ae_ct.pt"
c.save_yaml("configs/rrdb2d_perceptual_5090.yaml")
print("wrote", "configs/rrdb2d_perceptual_5090.yaml")
print("  lambda_perceptual =", c.loss.lambda_perceptual)
print("  cache_dir =", c.data.cache_dir)
print("  anatomies =", c.data.anatomies, " epoch =", c.train.epochs, " batch =", c.train.batch_size)
PY

# ---------- 3. build the full cache if needed ----------
if [ ! -f /home/vincent/DATA/nextrt_cache/index.json ]; then
  echo "--- building full cache (955 subjects) ---"
  "$PY" -m nextrt.cbct.cli prepare -c "$FULLCFG" --workers 12 2>&1 | tail -4
else
  echo "full cache already present"
fi

# ---------- 4. launch the full run detached ----------
echo "--- launching full run ---"
nohup "$PY" -m nextrt.cbct.cli train -c "$FULLCFG" --workers 8 \
  > "$R/fullrun.log" 2>&1 &
echo $! > "$R/FULL_RUN_PID"
echo "full run PID: $!  (log: $R/fullrun.log, cfg: $FULLCFG)"
echo "==== pipeline done $(date -Is): full run executing in background ===="
echo "best lambda=$best (MAE ${MAE[$best]}) ; full config: $FULLCFG"

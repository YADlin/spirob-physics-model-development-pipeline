#!/usr/bin/env bash
# Reproduce every result and figure of the Wang & Freris (RoboSoft 2024) replication study.
# About 40 CPU-minutes; two streams run in parallel. Results go to results/, figures to ../../docs/media/.
set -e
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
$PY -c "from robot import SpiralRobot; open('wang_freris_spirob.xml','w').write(SpiralRobot().mjcf()); open('wang_freris_constant_section.xml','w').write(SpiralRobot().constant_section().mjcf())"
( $PY exp_single.py && $PY exp_fig7.py spiral_mu0 spiral_mu028 && $PY exp_rate.py spiral 0.28 && $PY exp_training.py dt cost ) &
( $PY exp_fig7.py const_mu0 const_mu028 && $PY exp_rate.py const 0.28 && $PY exp_training.py random mu ) &
wait
$PY figures.py
MUJOCO_GL=${MUJOCO_GL:-egl} $PY animate.py

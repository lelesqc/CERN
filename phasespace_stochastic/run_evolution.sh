#!/bin/bash

MACHINE="FCC"    # FCC, ALS
INIT_COND="pencil"   # gaussian, circle, grid, grid_big, pencil
PARTICLES=10000
CONFIG="z"    # z, ww, zh, tt, als
MODE="evolution"    # phasespace, evolution

MODULATION="yes"    
THERMAL_BATH="yes"

if [ "$MACHINE" == "FCC" ]; then
    DATA_SUFFIX="fcc"
    PARAMS_MODULE="params_fcc_${CONFIG}"
    if [ "$CONFIG" == "z" ]; then 
        GRID_LIM=0.2
        PENCIL_X=0.15
        PENCIL_Y=0
    elif [ "$CONFIG" == "ww" ]; then
        GRID_LIM=0.3
        PENCIL_X=0.2440
        PENCIL_Y=0
    elif [ "$CONFIG" == "zh" ]; then
        GRID_LIM=0.45
        PENCIL_X=0.3410
        PENCIL_Y=0
    elif [ "$CONFIG" == "tt" ]; then
        GRID_LIM=0.65
        PENCIL_X=0.4
        PENCIL_Y=0
    fi

elif [ "$MACHINE" == "ALS" ]; then
    DATA_SUFFIX="als"
    PARAMS_MODULE="params_als"
    CONFIG="als"
    GRID_LIM=0.3
    PENCIL_X=0.2
    PENCIL_Y=0
fi

SEED="${SEED:-12345}"
export SEED

export PENCIL_X PENCIL_Y
export MACHINE
export PARAMS_MODULE
export MODULATION
export THERMAL_BATH
export CONFIG


set -e

# Numero di particelle per lo spazio delle fasi
PS_PARTICLES=75
PS_INIT_COND="grid"

# Identifica il file dello spazio delle fasi corrispondente
PS_FILE=$(python - <<'PY'
import os
import importlib

module = importlib.import_module(os.environ["PARAMS_MODULE"])
par = module.Params()

machine = os.environ["MACHINE"].lower()
config = os.environ["CONFIG"]

print(
    f"action_angle/phasespace_75_"
    f"a{par.a:.7f}_"
    f"nu{par.omega_m/par.omega_s:.5f}_"
    f"{machine}_{config}.npz"
)
PY
)

# Se richiesto evolution, verifica prima lo spazio delle fasi
if [ "$MODE" == "evolution" ]; then

    if [ -f "$PS_FILE" ]; then
        echo "Phase space already exists:"
        echo "$PS_FILE"

    else
        echo "Phase space not found. Generating it..."

        # Hamiltonian phase space
        THERMAL_BATH="no"
        export THERMAL_BATH

        python generate_init_conditions.py \
            "$PS_INIT_COND" "$GRID_LIM" "$PS_PARTICLES"

        python integrator.py \
            "$PS_INIT_COND" "phasespace" "$PS_PARTICLES"

        python action_angle.py \
            "phasespace" "$PS_PARTICLES" "$CONFIG"

        echo "Phase space generated."
    fi

    # Restore the thermal bath for evolution
    THERMAL_BATH="yes"
    export THERMAL_BATH
fi

# Main requested simulation
echo "Running $MODE..."

python generate_init_conditions.py \
    "$INIT_COND" "$GRID_LIM" "$PARTICLES"

python integrator.py \
    "$INIT_COND" "$MODE" "$PARTICLES"

python action_angle.py \
    "$MODE" "$PARTICLES" "$CONFIG"

python plotter.py \
    "$MODE" "$PARTICLES" "$CONFIG"

echo "Completed."

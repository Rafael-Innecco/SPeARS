#!/bin/bash
# Runs batches for each controller-type
# Does not use batch_parallel to avoid redundant runs for dummy and always

CONFIGS=(
    "brasil-nove-julho cluster_1550389888_1550389890_28800609_28800741"
    "santo-amaro avenue_ped"
)

WORKERS="4"

# SEEDS="649 128 907 109 879 574 551 849 108 541 185 32 302 714 413"
SEEDS="649 128 907 109 879 574 551 849 108 541" # 185 32 302 714 413"
CLASSIFICATION_ERROR_RATES="0.05 0.1 0.15 0.2" # 0.25"
TTLS="5"

FRR_AT_FAR_01="0.2403"
FAR_AT_FAR_01="0.1"

FRR_AT_FRR_01="0.1"
FAR_AT_FRR_01="0.203"

CLASS_FRR="0.1047"
CLASS_FAR="0.0991"

DROB_PROB_PERSON="0.05"
DETECT_MOBILITY_AID_PROB_PERSON="0.12"
DROB_PROB_MOBILITY_AID="0.03"
DETECT_MOBILITY_AID_PROB_MOBILITY_AID="0.77"

for cfg in "${CONFIGS[@]}"; do
    read -r FOLDER TLS_ID <<< "$cfg"

    mkdir -p results/${FOLDER}/manha
    mkdir -p results/${FOLDER}/tarde

    for t in "manha" "tarde"; do
        # python batch_parallel.py --workers $WORKERS \
        #     --controller-types increase_next next_and_current \
        #     --classification-far $CLASS_FAR \
        #     --classification-frr  $CLASS_FRR \
        #     --detection-drop-person $DROB_PROB_PERSON \
        #     --detection-mobility-aid-person $DETECT_MOBILITY_AID_PROB_PERSON \
        #     --detection-drop-mobility-aid $DROB_PROB_MOBILITY_AID \
        #     --detection-mobility-aid-mobility-aid $DETECT_MOBILITY_AID_PROB_MOBILITY_AID \
        #     --seeds $SEEDS \
        #     --ttls $TTLS \
        #     --folder $FOLDER \
        #     --tls-id $TLS_ID \
        #     --tod $t \
        #     --scenario $FOLDER \
        #     --output results/${FOLDER}/$t/parallel_simulation_result_spears.csv
        #
        # python batch_parallel.py --workers $WORKERS \
        #     --controller-types increase_next next_and_current \
        #     --classification-far 0.0 \
        #     --classification-frr  0.0 \
        #     --detection-drop-person 0.0 \
        #     --detection-mobility-aid-person 0.0 \
        #     --detection-drop-mobility-aid 0.0 \
        #     --detection-mobility-aid-mobility-aid 1.0 \
        #     --seeds $SEEDS \
        #     --ttls $TTLS \
        #     --folder $FOLDER \
        #     --tls-id $TLS_ID \
        #     --tod $t \
        #     --scenario $FOLDER \
        #     --output results/${FOLDER}/$t/parallel_simulation_result_spears_perfect.csv

        python batch_parallel.py --workers $WORKERS \
            --controller-types dummy always \
            --seeds $SEEDS \
            --folder $FOLDER \
            --tls-id $TLS_ID \
            --tod $t \
            --scenario $FOLDER \
            --output results/${FOLDER}/$t/parallel_simulation_result_fixed.csv
    done
done


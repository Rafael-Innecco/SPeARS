# Runs batches for each controller-type
# Does not use batch_parallel to avoid redundant runs for dummy and always

# SEEDS="649 128 907 109 879 574 551 849 108 541 185 32 302 714 413"
SEEDS="649 128 907 109 879 574 551 849 108 541" # 185 32 302 714 413"
CLASSIFICATION_ERROR_RATES="0.05 0.1 0.15 0.2" # 0.25"
TTLS="5"

FRR_AT_FAR_01="0.2403"
FAR_AT_FAR_01="0.1"

FRR_AT_FRR_01="0.1"
FAR_AT_FRR_01="0.203"

DROB_PROB_PERSON="0.06"
DETECT_MOBILITY_AID_PROB_PERSON="0.09"
DROB_PROB_MOBILITY_AID="0.04"
DETECT_MOBILITY_AID_PROB_MOBILITY_AID="0.75"

python batch_parallel.py --workers 4 \
    --controller-types increase_next \
    --classification-far $FAR_AT_FAR_01 \
    --classification-frr  $FRR_AT_FAR_01 \
    --detection-drop-person $DROB_PROB_PERSON \
    --detection-mobility-aid-person $DETECT_MOBILITY_AID_PROB_PERSON \
    --detection-drop-mobility-aid $DROB_PROB_MOBILITY_AID \
    --detection-mobility-aid-mobility-aid $DETECT_MOBILITY_AID_PROB_MOBILITY_AID \
    --seeds $SEEDS \
    --ttls $TTLS \
    --output parallel_simulation_result_increase_next_far01_v2.csv

python batch_parallel.py --workers 4 \
    --controller-types increase_next \
    --classification-far $FAR_AT_FRR_01 \
    --classification-frr  $FRR_AT_FRR_01 \
    --detection-drop-person $DROB_PROB_PERSON \
    --detection-mobility-aid-person $DETECT_MOBILITY_AID_PROB_PERSON \
    --detection-drop-mobility-aid $DROB_PROB_MOBILITY_AID \
    --detection-mobility-aid-mobility-aid $DETECT_MOBILITY_AID_PROB_MOBILITY_AID \
    --seeds $SEEDS \
    --ttls $TTLS \
    --output parallel_simulation_result_increase_next_frr01_v2.csv

python batch_parallel.py --workers 4 \
    --controller-types dummy always \
    --seeds $SEEDS \
    --output parallel_simulation_result_fixed_v2.csv


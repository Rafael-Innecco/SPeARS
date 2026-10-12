# Runs batches for each controller-type
# Does not use batch_parallel to avoi redundant runs for dummy and always

# SEEDS="649 128 907 109 879 574 551 849 108 541 185 32 302 714 413"
SEEDS="649 128 907 109 879 574 551 849 108 541" # 185 32 302 714 413"
CLASSIFICATION_ERROR_RATES="0.05 0.1 0.15 0.2" # 0.25"
TTLS="0 3 5"

DROB_PROB_PERSON="0.06"
DETECT_MOBILITY_AID_PROB_PERSON="0.09"
DROB_PROB_MOBILITY_AID="0.04"
DETECT_MOBILITY_AID_PROB_MOBILITY_AID="0.75"

python batch_parallel.py --workers 8 \
    --controller-types increase_next \
    --classification-far $CLASSIFICATION_ERROR_RATES \
    --classification-frr  $CLASSIFICATION_ERROR_RATES \
    --detection-drop-person $DROB_PROB_PERSON \
    --detection-mobility-aid-person $DETECT_MOBILITY_AID_PROB_PERSON \
    --detection-drop-mobility-aid $DROB_PROB_MOBILITY_AID \
    --detection-mobility-aid-mobility-aid $DETECT_MOBILITY_AID_PROB_MOBILITY_AID \
    --seeds $SEEDS \
    --ttls $TTLS \
    --output parallel_simulation_result_increase_next_v1.csv

python batch_parallel.py --workers 8 \
    --controller-types dummy always \
    --seeds $SEEDS \
    --output parallel_simulation_result_fixed_v1.csv


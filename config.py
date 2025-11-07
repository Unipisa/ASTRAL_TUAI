#################################################################################
# Configuration for the data preprocessing (Script A_preprocessing)
features_to_be_removed = []  # Example: ['20TT_425 [°C]']

COLUMNS_TO_KEEP_FOR_BLACKLIST = [
    "20TT_418 [°C]",
    "20TT_448 [°C]",
    "20PT_434 [BarG]",
    "IM9 [MW]",
    "20TT_425 [°C]",
    "20TT_427 [°C]",
    "20SV_401/2 [rpm]"
]

#################################################################################
# Configuration for the model training and validation (Script B_train)
N_CORE = -1                 # Use -1 to use all available cores
TARGET = '20TT_425 [°C]'    # or TARGET = '20TT_425 [°C]'  # 427 or 425

# Optional training window (leave as None to use full range)
TRAINING_START = "2021-11-30"
TRAINING_END = "2022-11-30" # TRAINING_END = "2024-12-31"
 
# Optional validation window (leave as None to use full range)
VALIDATION_START = None      #"2025-01-01"
VALIDATION_END = None        #"2025-03-07"

#################################################################################
# Configuration for the model in inference (Script C_deploy)
threshold = 5
model_name = "RF_20211231_20221130_20TT_425_"   # Example: "RF_20240108_20240307_20TT_427_" (.sav is added automatically)
MIN_ANOMALY_LENGTH = 8                          # minimum number of consecutive out-of-threshold samples

INFERENCE_START = "2022-12-01"
INFERENCE_END = "2025-03-07"

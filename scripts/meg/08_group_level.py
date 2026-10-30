import sys
sys.path.append("..") # Adds the scripts/ directory to the path

from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
from pathlib import Path
import pickle as pkl
import numpy as np
import pandas as pd
import matplotlib as mpl
from params import fnames, BALANCE_METHOD, DATES

if __name__ == "__main__":
    parser = setup_argparser(
        description= """Group level statistics""",
        decoding_space=True)
    
    args = parser.parse_args()
    decoding_space = args.decoding_space

    # ------------------------------------------------------------------
    # SETUP PATHS
    # ------------------------------------------------------------------
    report_path = fnames.stats_report(decoding_space=decoding_space)
    report = setup_report(report_path, title=f"Group Level Statistics")
    data_paths = []
    for subject in DATES.keys():
        data_paths.append(fnames.decoding_results_csv(subject=subject, decoding_method=decoding_space, balance_method=BALANCE_METHOD))
    results_path = fnames.stats_results(decoding_space=decoding_space)

    # Ensure directory exists
    Path(results_path).parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # LOAD DATA
    # ------------------------------------------------------------------
    print("[08_group_level]: Loading individual subject dfs and combining them...")
    individual_dfs = []
    for subject, path in zip(DATES.keys(), data_paths):
        df_temp = pd.read_csv(path)
        df_temp["subject"] = subject # so we can keep track
        
        # Select only relevant source types
        df_temp = df_temp[
            ((df_temp["feature_source"] == "frontal") | (df_temp["feature_source"] == "occipital_temporal"))
            & 
            ((df_temp["time_window"] == "VAN_full") | (df_temp["time_window"] == "LP_full"))
            &
            ((df_temp["pas_comparison"] != "PAS 1 vs 4"))
        ]

        df_temp = df_temp[["subject", "pas_comparison", "feature_source", "time_window", "n_trials", "mean_accuracy", "std_accuracy"]]

        individual_dfs.append(df_temp)

    data = pd.concat(individual_dfs, ignore_index=True)



    
    # Show all columns, rows, and the full content within cells
    #pd.set_option('display.max_columns', None)
    #pd.set_option('display.max_rows', None)
    #pd.set_option('display.max_colwidth', None)
    #pd.set_option('display.width', None)
    #print(data)
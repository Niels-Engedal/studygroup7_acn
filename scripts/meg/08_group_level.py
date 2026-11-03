import sys
sys.path.append("..") # Adds the scripts/ directory to the path

from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
from pathlib import Path
from scipy.stats import binom, monte_carlo_test, permutation_test
from statsmodels.stats.multitest import multipletests
import pickle as pkl
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from params import fnames, BALANCE_METHOD, DATES, RANDOM_STATE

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

    # -------------------------------------------------------------------------
    # Statistical Tests
    # -------------------------------------------------------------------------

    # Select only relevant conditions: Occipital temporal VAN vs frontal VAN
    data = data[
        (
            (data["feature_source"] == "occipital_temporal")
            & (data["time_window"] == "VAN_full")
        )
        |
        (
            (data["feature_source"] == "frontal")
            & (data["time_window"] == "LP_full")
        )
    ]
    
    # Monte Carlo test with simulated chance-level baseline using binomial distributions
    # Inspired by https://www.sciencedirect.com/science/article/pii/S0165027015000114?via%3Dihub courtesy of Laura

    rng = np.random.default_rng(RANDOM_STATE)

    # Condition greater than simulated chance baseline

    baseline_comparison_results = {}
    for condition, group in data.groupby(
        ["pas_comparison", "feature_source", "time_window"] 
    ):
        n_trials = group["n_trials"].to_numpy()
        observed_accuracies = group["mean_accuracy"].to_numpy()

        def random_accuracies(size):
            correct = binom.rvs(
                n=n_trials,
                p=0.5,
                size=size,
                random_state=rng
            )
            return correct / n_trials

        result = monte_carlo_test(
            data=observed_accuracies,
            rvs=random_accuracies,
            statistic=np.mean,
            vectorized=True,
            n_resamples=1000000,
            alternative="greater"
        )

        baseline_comparison_results[condition] = result
        print(condition, "vs chance baseline, p-value:", result.pvalue)


    # Permutation test, occipital-temporal VAN greater than frontal LP

    comparison_results = {}

    for pas_comparison, group in data.groupby("pas_comparison"):

        paired = group.pivot(index="subject",columns="time_window",values="mean_accuracy")

        differences = (paired["VAN_full"] - paired["LP_full"]).to_numpy()

        result = permutation_test(
            data=(differences,),
            statistic=np.mean,
            permutation_type="samples",
            vectorized=True,
            alternative="greater"
        )

        comparison_results[pas_comparison] = result

        print(pas_comparison,", VAN - LP:", result.statistic,"p-value:", result.pvalue)

    # -------------------------------------------------------------------------
    # Multiple Comparisons Correction
    # -------------------------------------------------------------------------

    # Holm multiple comparisons correction
    alpha = 0.05
    all_tests = list(baseline_comparison_results.values()) + list(comparison_results.values())
    pvalues = np.array([test.pvalue for test in all_tests])
    m = len(all_tests)

    p_holm = multipletests(pvalues, alpha=alpha, method="holm")[1]

    holm = {}

    for i in range(m):
        test = all_tests[i]

        other_pvalues = list(pvalues)
        other_pvalues.pop(i)

        other_pvalues.sort()

        tests_remaining = m
        cutoff = alpha / tests_remaining

        for other_p in other_pvalues:

            if other_p > cutoff:
                break

            tests_remaining = tests_remaining - 1
            cutoff = alpha / tests_remaining

        adjusted_pvalue = p_holm[i]
        holm[id(test)] = (adjusted_pvalue, cutoff)

        print(p_holm[i])

    

    # -------------------------------------------------------------------------
    # Plotting of Statistical Results
    # -------------------------------------------------------------------------

    # Create 3 x 3 permutation plots
    fig, axes = plt.subplots(3, 3, figsize=(11, 8))

    for row, pas_comparison in enumerate(comparison_results):
        tests = [
            (
                "VAN vs chance",
                baseline_comparison_results[(pas_comparison, "occipital_temporal", "VAN_full")]
            ),
            (
                "LP vs chance",
                baseline_comparison_results[(pas_comparison, "frontal", "LP_full")]
            ),
            (
                "VAN vs LP",
                comparison_results[pas_comparison]
            )
        ]

        for col, (title, result) in enumerate(tests):
            ax = axes[row, col]

            ax.hist(
                result.null_distribution,
                bins=50,
                color="gray",
                edgecolor="white"
            )
            ax.axvline(
                result.statistic,
                color="red",
                linestyle="--",
                label=f"Observed = {result.statistic:.3f}"
            )

            ax.set_title(
                f"{pas_comparison}: {title}\np = {result.pvalue:.4g}"
            )
            ax.set_xlabel("Mean VAN - LP" if col == 2 else "Mean accuracy")
            ax.set_ylabel("Frequency")
            ax.legend(fontsize=8)

            corrected_p, cutoff = holm[id(result)]

            critical_value = np.quantile(
                result.null_distribution,
                1 - cutoff,
                method="higher"
            )

            ax.axvline(
                critical_value,
                color="purple",
                linestyle=":",
                label=f"Holm cutoff = {critical_value:.3f}"
            )

            ax.set_title(
                f"{pas_comparison}: {title}\n"
                f"Holm p = {corrected_p:.3g}"
            )
            ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(
        Path(results_path).with_suffix(".png"),
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
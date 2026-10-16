# Mikkel and I agree that it can be done in two separate ways:
# 1. After 05_epochs.py (if in sensor space)
# 2. After both 05 and 06 if we want it in source space (which we probably do)

# TODOS:
# TODO: Make it actually work in source space instead
# TODO: Gridsearch? 
# TODO: Testing all the different confounders Lau reports
# TODO: Should we do 1 vs 1 binary classification as Lau does instead of this multinomial classification we do now?
# TODO: Figure out convergence issues / performance
# TODO: Figure out how we want to save it, right now we do joblib, so it should be readable again easily.
# TODO: Figure out how to do the group-level analysis on the classifiers accuracy as Lau does. (Probably separate script)

import sys
sys.path.append("..") # Adds the scripts/ directory to the path

import mne

from params import fnames, EPOCHS_TMIN, EPOCHS_TMAX, BASELINE, DOWNSAMPLE_RATE, N_CV, CLASSIFIERS, TIME_WINDOWS, FEATURE_REPRESENTATIONS, CV_SCORING_METHOD, DECODING_N_JOBS, DECODING_VERBOSE, PAS_COMPARISONS, BALANCE_METHOD
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
from utils.regress_out_contrast import RegressOutContrast

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from tqdm import tqdm
from joblib import dump # to save model results
from pathlib import Path
import pickle as pkl

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone # to allow balancing or not on classifiers depending on BALANCE_METHOD from params
from sklearn.metrics import ConfusionMatrixDisplay, classification_report



if __name__ == "__main__":
    parser = setup_argparser(
        description="Regressing the effect of contrast out of the signal",
        subject=True,
        decoding_space=True
        )
    args = parser.parse_args()
    subject = args.subject
    decoding_space = args.decoding_space

    # ------------------------------------------------------------------
    # Open contrast report - we might eventually want it in a decoding report or preproc report idk
    # ------------------------------------------------------------------
    report_path = fnames.decoding_report(subject=subject)
    report = setup_report(report_path, title=f"MEG Decoding Report| Subject {subject} ")

    # =======================================
    # LOAD AND PREPARE DATA (CAN BE EITHER EPOCHS OR STCS)
    # =======================================
    epochs_path = fnames.epochs(subject=subject, EPOCHS_TMIN=EPOCHS_TMIN, EPOCHS_TMAX=EPOCHS_TMAX, BASELINE=BASELINE, DOWNSAMPLE_RATE=DOWNSAMPLE_RATE) 
    epochs = mne.read_epochs(epochs_path)
    
    # drop the bads
    epochs = epochs.drop_channels(epochs.info["bads"])

    # only use the meg channels not the EOG and ECG etc. 
    epochs.pick("meg")

    # we could combine pas 1, 2, 3, 4, but I think we should try to have each class there?
    #epochs.metadata["subjective_combined"] = np.where(
    #    epochs.metadata["subjective_response"].isin([1, 2]),
    #    0,
    #    1
    #)


    # we're only really interested in the epochs where a target was presented
    # LAU only includes epochs were the subject answered correctly, so I guess we do that as well?
    mask = (
        (epochs.metadata["epoch_type"] == "target") &
        (epochs.metadata["correct"] == True)
    )

    # apply that mask to the epochs
    epochs_subset = epochs[np.flatnonzero(mask.to_numpy())]

    # store the MEG_data from that without all the fuzz of the epochs object
    MEG_data = epochs_subset.get_data()

    # pick out the contrast fro mthe epochs_subset
    contrast = epochs_subset.metadata[
        "target_contrast"
    ].to_numpy(dtype=float)

    # pick out what the PAS-rating was for each
    pas_score = epochs_subset.metadata[
        "subjective_response"
    ].to_numpy()

    # Debug prints for shape
    print("MEG data shape:", MEG_data.shape)
    print("Contrast shape:", contrast.shape)

    # =======================================
    # SETUP SCIKIT-LEARN STUFF
    # =======================================
    kfold = StratifiedKFold(
        N_CV,
        shuffle=True,
        random_state=99
        )

    # =======================================
    # PREPARE TIME WINDOWS
    # =======================================
    # empty dictionary to hold the data in the window e.g. VAN or P3a
    window_data = {}

    # find data that belongs to each time window
    for window_name, (t_start, t_end) in TIME_WINDOWS.items():

        # find start end end indexes of the given time window
        start_idx, end_idx = epochs_subset.time_as_index(
            [t_start, t_end],
            use_rounding=True
        )

        # then "clip" the data to only contain that
        X_window = MEG_data[:, :, start_idx:end_idx + 1]


        # Empty dict to store the ways we want to represent data e.g. all timepoints or mean for each sensor over the window
        representations = {}

        # Add the representation to the empty dictionary
        if FEATURE_REPRESENTATIONS["full"]:
            representations["full"] = X_window.reshape(X_window.shape[0], -1)

        if FEATURE_REPRESENTATIONS["mean"]:
            representations["mean"] = X_window.mean(axis=2) # for each sensor, take the mean of all timepoints

        # Create empty window name dictionary to allow nested dictionaries with the features in 
        window_data[window_name] = {}

        for feature_name, X in representations.items():
            # Append contrast as the last column for the custom transformer Laura made:
            X_with_contrast = np.column_stack([
                X,
                contrast
            ])

            # add as nested dictionary
            window_data[window_name][feature_name] = X_with_contrast

            print(f"[07_decoding]: {subject}: Finished preparing {window_name} with feature {feature_name} with shape: {X_with_contrast.shape}")

    # =======================================
    # CLASSIFICATION
    # =======================================
    n_configs = (
        len(CLASSIFIERS)
        * len(TIME_WINDOWS)
        * sum(FEATURE_REPRESENTATIONS.values())
    )

    results_path = fnames.decoding_results(subject=subject)

    # Ensure directory exists
    Path(results_path).parent.mkdir(parents=True, exist_ok=True)

    scores = {}
    predictions = {}
    classification_reports = {}
    targets = {}

    # Run the actual classifiers training and testing (CV)
    with tqdm(
        total=n_configs,
        desc=f"Decoding {subject}",
        unit="configuration"
    ) as pbar:

        # LOOP OVER PAS COMPARISONS E.G PAS 1 vs PAS 2 binary classification, PAS 2 vs PAS 3, PAS 3 vs PAS 4 etc. 
        for comparison_name, pas_levels in PAS_COMPARISONS.items():
            
            # Select trials for specific comparison
            selected_idx = np.flatnonzero(np.isin(pas_score, pas_levels))
            if BALANCE_METHOD == "downsampling" # Lau's method
                rng = np.random.default_rng(RANDOM_STATE)

                # Get the trial indices for each PAS class
                class_indices = [selected_idx[pas_score[selected_idx] == pas] for pas in pas_levels]

                # Find the number of trials in the smallest class
                n = min(len(idx) for idx in class_indices)

                # Randomly sample n trials from each class
                selected_idx = np.sort(np.concatenate([rng.choice(idx, size=n, replace=False) for idx in class_indices]))

            # Protection against wrong inputs
            elif BALANCE_METHOD != "class_weighting":
                raise ValueError(f"Unknown balance method provided: {BALANCE_METHOD}")


            y = pas_score[selected_idx] # pick out the subset

            # verify that we have enough counts for the comparison (we need minimum 1 in each CV-fold (although 1 is too little))
            classes, counts = np.unique(y, return_counts = True)

            if set(classes) != set(pas_levels) or counts.min(). < N_CV:
                raise ValueError(
                    f"{comparison_name}: Not enough trials for {N_CV}-fold CV"
                    f"Class counts: {dict(zip(classes, counts))}"
                )

            # Store true labels
            targets[comparison_name] = y

            # nested sub-dictionary for the specific comparison
            scores[comparison_name] = {}

            for clf_name, clf in CLASSIFIERS.items():

                # go into the nested sub-dictionary of the PAS comparison for the classifier
                scores[comparison_name][clf_name] = {}

                for window_name, representations in window_data.items():

                    scores[comparison_name][clf_name][window_name] = {}

                    for feature_name, X_all in representations.items():
                        
                        # Select only the appropriate trials from the total MEG 'X' data
                        X = X_all[selected_idx]

                        # Show which configuration is running
                        pbar.set_postfix_str(
                            f"{comparison_name} | {clf_name}"
                            f"{window_name} | {feature_name}"
                        )

                        # Number of neural features (excluding contrast)
                        n_features = X.shape[1] - 1

                        # Depending on which balancing method we chose, disable class_weight in classifier
                        clf_current = clone(clf)

                        if BALANCE_METHOD == "downsampling":
                            clf_current.set_params(class_weight=None)

                        pipeline = Pipeline([
                            ("regress_out_contrast",
                            RegressOutContrast(n_sensors=n_features)),
                            ("scaler", StandardScaler()),
                            ("clf", clf_current)
                        ])

                        cv_results = cross_validate(
                            pipeline,
                            X,
                            y,
                            cv=kfold,
                            scoring=CV_SCORING_METHOD,
                            return_estimator=True,
                            return_indices=True,
                            n_jobs=DECODING_N_JOBS,  # Parallel CV
                            verbose=DECODING_VERBOSE, # If we need output inside the CV
                            error_score="raise"
                        )

                        # Scores for each CV fold
                        scores_cv = cv_results["test_score"]

                        # One out-of-fold prediction per trial
                        y_pred = np.empty_like(pas_score)

                        for model, test_idx in zip(cv_results["estimator"], cv_results["indices"]["test"]):
                            y_pred[test_idx] = model.predict(X[test_idx])

                        # Save results in dictionaries
                        scores[comparison_name][clf_name][window_name][feature_name] = scores_cv

                        key = (comparison_name, clf_name, window_name, feature_name)
                        predictions[key] = y_pred

                        # Generate classification report
                        clf_report = classification_report(
                            y,
                            y_pred,
                            labels=list(pas_levels),
                            digits=3,
                            zero_division=0
                        )

                        # Save classification report in dictionary
                        classification_reports[key] = clf_report

                        # Print results and classification report
                        tqdm.write(
                            f"\n[07_decoding.py] {subject}: "
                            f"{comparison_name} | {clf_name} | "
                            f"{window_name} | {feature_name}\n"
                            f"  {CV_SCORING_METHOD}: {scores_cv.mean():.3f}\n"
                            f"  Std: +/- {scores_cv.std():.3f}\n"
                            f"  Mean fit time: {cv_results['fit_time'].mean():.1f}s\n"
                            f"  Max fit time: {cv_results['fit_time'].max():.1f}s\n"
                            f"\n{clf_report}"
                        )


                        # Save checkpoint to disk
                        dump(
                            {
                                "scores": scores,
                                "predictions": predictions,
                                "classification_reports": classification_reports,
                                "targets": targets,
                                "pas_score": pas_score,
                                "pas_comparisons": PAS_COMPARISONS,
                                "cv_scoring_method": CV_SCORING_METHOD,
                                "balance_method": BALANCE_METHOD,
                                "n_cv": N_CV,
                            },
                            results_path
                        )

                        del cv_results

                        pbar.update(1)

    # =======================================
    # EVALUATION
    # =======================================

    # ---------------------------------------
    # 1. CONFUSION MATRICES AND CLASSIFICATION REPORTS
    # ---------------------------------------

    for key, y_pred in predictions.items():

        # Deconstruct the key :)
        comparison_name, clf_name, window_name, feature_name = key
        
        # Save for plotting
        title = f"{comparison_name} | {clf_name} | {window_name} | {feature_name}"

        # Retrieve correct true labels that were saved eariler
        y = targets[comparison_name]

        pas_levels = PAS_COMPARISONS[comparison_name]

        # CONFUSION MATRIX
        fig, ax = plt.subplots(figsize=(6, 5))

        ConfusionMatrixDisplay.from_predictions(
            y,
            y_pred,
            labels=list(pas_levels),
            normalize="true",
            cmap="Blues",
            ax=ax
        )

        ax.set_title(title)
        plt.tight_layout()

        report.add_figure(
            fig,
            title=f"Confusion matrix | {title}"
        )

        plt.close(fig)

        # CLASSIFICATION REPORT
        clf_report = classification_reports[key]

        # Get cross-validation scores
        scores_cv = scores[comparison_name][clf_name][window_name][feature_name]

        # Add classification report to MNE report (it needs to be with the add_html functionality)
        report.add_html(
            html=f"""
            <h3>{title}</h3>
            <p>
                Mean CV {CV_SCORING_METHOD}:
                {scores_cv.mean():.3f} ± {scores_cv.std():.3f}
            </p>
            <pre>{clf_report}</pre>
            """,
            title=f"Classification report | {title}"
        )


    # ---------------------------------------
    # 2. DECODING ACCURACY COMPARISON
    # ---------------------------------------
    for comparison_name, pas_levels in PAS_COMPARISONS.items():
        # All window / feature combinations
        configurations = [
            (window_name, feature_name)
            for window_name, representations in window_data.items()
            for feature_name in representations
        ]

        classifier_names = list(CLASSIFIERS.keys())

        x = np.arange(len(configurations))
        bar_width = 0.8 / len(classifier_names)

        fig, ax = plt.subplots(figsize=(11, 6), dpi=300)

        for i, clf_name in enumerate(classifier_names):

            means = [
                scores[comparison_name][clf_name][window][feature].mean() * 100
                for window, feature in configurations
            ]

            stds = [
                scores[comparison_name][clf_name][window][feature].std() * 100
                for window, feature in configurations
            ]

            positions = (
                x + (i - (len(classifier_names) - 1) / 2) * bar_width
            )

            ax.bar(
                positions,
                means,
                width=bar_width,
                yerr=stds,
                capsize=3,
                label=clf_name
            )

        # Chance reference for balanced accuracy
        if CV_SCORING_METHOD == "balanced_accuracy":
            ax.axhline(
                100 / len(pas_levels),
                color="grey",
                linestyle="--",
                label="Chance level"
            )

        ax.set_xticks(x)
        ax.set_xticklabels([
            f"{window}\n{feature}"
            for window, feature in configurations
        ])

        ax.set_ylabel(f"{CV_SCORING_METHOD.replace('_', ' ').title()} (%)")
        ax.set_xlabel("Time window and feature representation")
        ax.set_title(f"Decoding accuracy | {comparison_name} | Subject {subject}")
        ax.set_ylim(0, 100)

        ax.legend(frameon=False)

        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

        plt.tight_layout()

        report.add_figure(
            fig,
            title=f"Decoding accuracy | {comparison_name}"
        )

        plt.close(fig)


    # ---------------------------------------
    # 3. SAVE REPORT
    # ---------------------------------------
    save_report(report, report_path)
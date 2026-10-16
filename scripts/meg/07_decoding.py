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

from params import (fnames, EPOCHS_TMIN, EPOCHS_TMAX, BASELINE, DOWNSAMPLE_RATE, N_CV, CLASSIFIERS,
TIME_WINDOWS, FEATURE_REPRESENTATIONS, CV_SCORING_METHOD, DECODING_N_JOBS, DECODING_VERBOSE, PAS_COMPARISONS, BALANCE_METHOD,
FEATURE_SOURCES, APARC_LOBES, SUBJECT_TO, RANDOM_STATE)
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
    # SETUP PATHS
    # ------------------------------------------------------------------
    report_path = fnames.decoding_report(subject=subject, decoding_method=decoding_space, balance_method=BALANCE_METHOD)
    report = setup_report(report_path, title=f"MEG Decoding Report {decoding_space} | Subject {subject} ")

    results_path = fnames.decoding_results(subject=subject, decoding_method=decoding_space, balance_method=BALANCE_METHOD)
    # Ensure directory exists
    Path(results_path).parent.mkdir(parents=True, exist_ok=True)

    # =======================================
    # LOAD AND PREPARE DATA (CAN BE EITHER EPOCHS OR STCS)
    # =======================================
    if decoding_space == "source":
        stcs_path = fnames.stcs(subject=subject)

        # open the pickle file
        with open(stcs_path, "rb") as f:
            source_data = pkl.load(f)

        # pick out the different data in it
        stcs = source_data["stcs"]
        metadata = source_data["metadata"].reset_index(drop=True)
        times = stcs[0].times

        # Make sure the neural and metadata correspond
        if len(stcs) == 0 or len(stcs) != len(metadata):
            raise ValueError("Mismatch between STCs and metadata rows")

    else:
        epochs_path = fnames.epochs(subject=subject, EPOCHS_TMIN=EPOCHS_TMIN, EPOCHS_TMAX=EPOCHS_TMAX, BASELINE=BASELINE, DOWNSAMPLE_RATE=DOWNSAMPLE_RATE) 
        epochs = mne.read_epochs(epochs_path)
        
        # drop the bads
        epochs = epochs.drop_channels(epochs.info["bads"])

        # only use the meg channels not the EOG and ECG etc. 
        epochs.pick("meg")

        metadata = epochs.metadata.reset_index(drop=True)
        times = epochs.times

    # =======================================
    # SELECT CORRECT TARGET TRIALS
    # =======================================

    # we're only really interested in the epochs where a target was presented
    # LAU only includes epochs were the subject answered correctly, so I guess we do that as well?
    mask = (
        (metadata["epoch_type"] == "target") &
        (metadata["correct"] == True)
    )

    selected_idx = np.flatnonzero(mask.to_numpy())

    metadata_subset = metadata.iloc[selected_idx].reset_index(drop=True)

    if decoding_space == "source":
        stcs_subset = [stcs[i] for i in selected_idx]
        del stcs, source_data # clean up memory consumption

        first_stc = stcs_subset[0]

        for stc in stcs_subset[1:]:
            if (
                not np.array_equal(stc.vertices[0], first_stc.vertices[0])
                or not np.array_equal(stc.vertices[1], first_stc.vertices[1])
                or not np.allclose(stc.times, times)
            ):
                raise ValueError("STCs have inconsistent vertices or times")

    else:

        epochs_subset = epochs[selected_idx]
        MEG_data = epochs_subset.get_data()

    # =======================================
    # EXTRACT BEHAVIORAL VARIABLES
    # =======================================
    contrast = metadata_subset[
        "target_contrast"
    ].to_numpy(dtype=float)

    pas_score = metadata_subset[
        "subjective_response"
    ].to_numpy()

    print(f"Decoding space: {decoding_space}")
    print(f"Selected trials: {len(pas_score)}")
    print(f"Contrast shape: {contrast.shape}")

    # =======================================
    # SETUP SCIKIT-LEARN STUFF
    # =======================================
    kfold = StratifiedKFold(
        N_CV,
        shuffle=True,
        random_state=RANDOM_STATE
        )


    # =======================================
    # SETUP FEATURE SOURCES
    # =======================================

    if decoding_space == "source":

        # Find which source regions we want to classify
        active_sources = [
            region
            for region, enabled in FEATURE_SOURCES.items()
            if enabled
        ]

        # Load FreeSurfer anatomical labels
        labels = mne.read_labels_from_annot(
            subject=SUBJECT_TO,
            subjects_dir=fnames.freesurfer,
            parc="aparc",
            hemi="both"
        )

    else:

        # Sensor space doesn't use anatomical labels
        active_sources = ["sensors"]


    if not active_sources:
        raise ValueError("No feature sources enabled")


    # =======================================
    # CLASSIFICATION
    # =======================================
    n_configs = (
        len(active_sources)
        * len(PAS_COMPARISONS)
        * len(CLASSIFIERS)
        * len(TIME_WINDOWS)
        * sum(FEATURE_REPRESENTATIONS.values())
    )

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
        for feature_source in active_sources:
            if decoding_space == "source":

                if feature_source != "all":

                    # Find the anatomical labels belonging to this lobe
                    selected_labels = []

                    for label in labels:
                        parcel_name = label.name.rsplit("-", 1)[0]

                        if parcel_name in APARC_LOBES[feature_source]:
                            selected_labels.append(label)

                    # Verify the expected labels were found
                    expected = 2 * len(APARC_LOBES[feature_source])

                    if len(selected_labels) != expected:
                        raise ValueError(
                            f"{feature_source}: Expected {expected} labels, "
                            f"found {len(selected_labels)}"
                        )

                    # Combine labels into one bilateral anatomical region
                    combined_label = selected_labels[0]

                    for label in selected_labels[1:]:
                        combined_label = combined_label + label

            # =======================================
            # PREPARE TIME WINDOWS
            # =======================================

            window_data = {}

            for window_name, (t_start, t_end) in TIME_WINDOWS.items():

                if t_start < times[0] or t_end > times[-1] or t_start >= t_end:
                    raise ValueError(f"Invalid time window: {window_name}")

                # Find the indices using the common time axis
                start_idx = np.argmin(np.abs(times - t_start))
                end_idx = np.argmin(np.abs(times - t_end))

                # =======================================
                # GET THE NEURAL DATA
                # =======================================

                if decoding_space == "source":

                    if feature_source == "all":
                        X_window = np.stack([stc.data[:, start_idx:end_idx + 1] for stc in stcs_subset])

                    else:
                        X_window = np.stack([stc.in_label(combined_label).data[:, start_idx:end_idx + 1] for stc in stcs_subset])

                else:

                    # Original sensor-space behavior
                    X_window = MEG_data[:, :, start_idx:end_idx + 1]

                # =======================================
                # FEATURE REPRESENTATIONS
                # =======================================

                representations = {}

                if FEATURE_REPRESENTATIONS["full"]:
                    representations["full"] = X_window.reshape(X_window.shape[0], -1)

                if FEATURE_REPRESENTATIONS["mean"]:
                    representations["mean"] = X_window.mean(axis=2)

                window_data[window_name] = {}

                for feature_name, X in representations.items():
                    X_with_contrast = np.column_stack([
                        X,
                        contrast
                    ])

                    window_data[window_name][feature_name] = X_with_contrast

                    print(
                        f"[07_decoding] {subject}: "
                        f"{feature_source} | {window_name} | {feature_name}: "
                        f"{X_with_contrast.shape}"
                    )

            # =======================================
            # RUN CLASSIFIERS
            # =======================================

            scores[feature_source] = {}
            
            # LOOP OVER PAS COMPARISONS E.G PAS 1 vs PAS 2 binary classification, PAS 2 vs PAS 3, PAS 3 vs PAS 4 etc. 
            for comparison_name, pas_levels in PAS_COMPARISONS.items():
                
                # Select trials for specific comparison
                selected_idx = np.flatnonzero(np.isin(pas_score, pas_levels))

                if BALANCE_METHOD == "downsampling": # Lau's method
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

                if set(classes) != set(pas_levels) or counts.min() < N_CV:
                    raise ValueError(
                        f"{comparison_name}: Not enough trials for {N_CV}-fold CV"
                        f"Class counts: {dict(zip(classes, counts))}"
                    )

                # Store true labels
                targets[comparison_name] = y

                # nested sub-dictionary for the specific comparison
                scores[feature_source][comparison_name] = {}

                for clf_name, clf in CLASSIFIERS.items():

                    # go into the nested sub-dictionary of the PAS comparison for the classifier
                    scores[feature_source][comparison_name][clf_name] = {}

                    for window_name, representations in window_data.items():

                        scores[feature_source][comparison_name][clf_name][window_name] = {}

                        for feature_name, X_all in representations.items():
                            
                            # Select only the appropriate trials from the total MEG 'X' data
                            X = X_all[selected_idx]

                            # Show which configuration is running
                            pbar.set_postfix_str(
                                f"{feature_source} | {comparison_name} | {clf_name}"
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
                            y_pred = np.empty_like(y)

                            for model, test_idx in zip(cv_results["estimator"], cv_results["indices"]["test"]):
                                y_pred[test_idx] = model.predict(X[test_idx])

                            # Save results in dictionaries
                            scores[feature_source][comparison_name][clf_name][window_name][feature_name] = scores_cv

                            key = (feature_source, comparison_name, clf_name, window_name, feature_name)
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
                                f"\n[07_decoding.py] {subject}: \n"
                                f"{feature_source} | {comparison_name} | {clf_name} | "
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

                                        # Analysis configuration
                                        "decoding_space": decoding_space,
                                        "feature_sources": active_sources,
                                        "pas_comparisons": PAS_COMPARISONS,
                                        "balance_method": BALANCE_METHOD,
                                        "time_windows": TIME_WINDOWS,
                                        "feature_representations": FEATURE_REPRESENTATIONS,
                                        "cv_scoring_method": CV_SCORING_METHOD,
                                        "n_cv": N_CV,
                                    },
                                    results_path
                                )

                            del cv_results

                            pbar.update(1)
            
            del window_data


    # =======================================
    # EVALUATION
    # =======================================

    # ---------------------------------------
    # 1. CONFUSION MATRICES AND CLASSIFICATION REPORTS
    # ---------------------------------------

    for key, y_pred in predictions.items():

        # Deconstruct the key :)
        feature_source, comparison_name, clf_name, window_name, feature_name = key
        
        # Save for plotting
        title = f"{feature_source} | {comparison_name} | {clf_name} | {window_name} | {feature_name}"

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
        scores_cv = scores[feature_source][comparison_name][clf_name][window_name][feature_name]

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
    configurations = [
        (window_name, feature_name)
        for window_name in TIME_WINDOWS
        for feature_name, enabled in FEATURE_REPRESENTATIONS.items()
        if enabled
    ]
    for feature_source in active_sources:
        for comparison_name, pas_levels in PAS_COMPARISONS.items():

            classifier_names = list(CLASSIFIERS.keys())

            x = np.arange(len(configurations))
            bar_width = 0.8 / len(classifier_names)

            fig, ax = plt.subplots(figsize=(11, 6), dpi=300)

            for i, clf_name in enumerate(classifier_names):

                means = [
                    scores[feature_source][comparison_name][clf_name][window][feature].mean() * 100
                    for window, feature in configurations
                ]

                stds = [
                    scores[feature_source][comparison_name][clf_name][window][feature].std() * 100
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
            ax.set_title(f"Decoding accuracy | {feature_source} | {comparison_name} | Subject {subject}")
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
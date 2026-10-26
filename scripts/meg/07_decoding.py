# Mikkel and I agree that it can be done in two separate ways:
# 1. After 05_epochs.py (if in sensor space)
# 2. After both 05 and 06 if we want it in source space (which we probably do)

# TODOS:
# TODO: Testing all the different confounders Lau reports
# TODO: Figure out convergence issues / performance
# TODO: Figure out how to do the group-level analysis on the classifiers accuracy as Lau does. (Probably separate script)

import sys
sys.path.append("..") # Adds the scripts/ directory to the path

import gc
import argparse
import mne

from params import (fnames, EPOCHS_TMIN, EPOCHS_TMAX, BASELINE, DOWNSAMPLE_RATE, N_CV, CLASSIFIERS,
TIME_WINDOWS, FEATURE_REPRESENTATIONS, CV_SCORING_METHOD, DECODING_N_JOBS, DECODING_VERBOSE, PAS_COMPARISONS, BALANCE_METHOD,
FEATURE_SOURCES, APARC_LOBES, SUBJECT_TO, RANDOM_STATE, N_INNER_CV, DECODING_PCA_N_COMPONENTS, MODEL_VARIANTS,C_GRID, DECODING_N_JOBS_INNER)
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
from utils.regress_out_contrast import RegressOutContrast

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from joblib import dump # to save model results
from pathlib import Path
import pickle as pkl

from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone # to allow balancing or not on classifiers depending on BALANCE_METHOD from params
from sklearn.metrics import ConfusionMatrixDisplay, classification_report



if __name__ == "__main__":
    parser = setup_argparser(
        description= """\
Single subject decoding of binary PAS comparisons by:
- different choosen comparisons
- classifier, logistic regression vs linear SVC
- decoding time window, VAN vs P3a
- feature representation, all timepoints or
  average across all timepoints
- Fixed regularization hyperparameter vs optimized 
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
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
        metadata = source_data.pop("metadata").reset_index(drop=True)
        del source_data
        gc.collect()

        
        # Make sure the neural and metadata correspond
        if len(stcs) == 0 or len(stcs) != len(metadata):
            raise ValueError("Mismatch between STCs and metadata rows")

        times = stcs[0].times

    else:
        epochs_path = fnames.epochs(subject=subject, EPOCHS_TMIN=EPOCHS_TMIN, EPOCHS_TMAX=EPOCHS_TMAX, BASELINE=BASELINE, DOWNSAMPLE_RATE=DOWNSAMPLE_RATE) 
        epochs = mne.read_epochs(epochs_path, preload=False)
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
    del metadata

    if decoding_space == "source":
        if len(selected_idx) == len(stcs):
            # All trials were selected
            stcs_subset = stcs
        else:
            # Keep only the correct target trials
            stcs_subset = [stcs[i] for i in selected_idx]

        del stcs
        gc.collect()

        first_stc = stcs_subset[0]

        for stc in stcs_subset[1:]:
            if (
                not np.array_equal(stc.vertices[0], first_stc.vertices[0])
                or not np.array_equal(stc.vertices[1], first_stc.vertices[1])
                or not np.allclose(stc.times, times)
            ):
                raise ValueError("STCs have inconsistent vertices or times")           
    else:
        # Select only the correct target trials
        epochs_subset = epochs[selected_idx]

        # Drop bad channels and keep only MEG channels
        epochs_subset.drop_channels(epochs_subset.info["bads"])
        epochs_subset.pick("meg")

        # Extract neural data from the selected trials
        MEG_data = epochs_subset.get_data(copy=True)

        # Verify alignment with behavioral metadata
        if MEG_data.shape[0] != len(metadata_subset):
            raise ValueError("Mismatch between MEG trials and metadata rows")

        del epochs, epochs_subset
        gc.collect()

    # =======================================
    # EXTRACT BEHAVIORAL VARIABLES
    # =======================================
    contrast = metadata_subset[
        "target_contrast"
    ].to_numpy(dtype=float)

    pas_score = metadata_subset[
        "subjective_response"
    ].to_numpy()

    del metadata_subset
    gc.collect()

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

    inner_cv = StratifiedKFold(
        n_splits=N_INNER_CV,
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
    c_grid = C_GRID
    
    n_configs = (
        len(active_sources)
        * len(PAS_COMPARISONS)
        * len(MODEL_VARIANTS)
        * len(TIME_WINDOWS)
        * sum(FEATURE_REPRESENTATIONS.values())
    )

    scores = {}
    predictions = {}
    classification_reports = {}
    targets = {}
    selected_trials = {}
    cv_test_indices = {}
    selected_models = {}
    summary_rows = []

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
                selected_trials[comparison_name] = selected_idx.copy()

                # nested sub-dictionary for the specific comparison
                scores[feature_source][comparison_name] = {}

                for clf_name in MODEL_VARIANTS:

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

                            # Number of features
                            n_features = X.shape[1] - 1
                            
                            # Select classifier architecture
                            is_optimized = clf_name.startswith("Optimized")
                            model_name = ("Linear SVC" if clf_name == "Optimized Linear SVC" else "Logistic Regression")
                            
                            if clf_name == "Optimized Logistic Regression":
                                lr = CLASSIFIERS["Logistic Regression"]
                                clf_current = LogisticRegressionCV(
                                    cv=inner_cv,
                                    Cs=c_grid,
                                    scoring=CV_SCORING_METHOD,
                                    solver=lr.solver,
                                    penalty=lr.penalty,
                                    l1_ratios=(0,),
                                    max_iter=lr.max_iter,
                                    class_weight=None if BALANCE_METHOD == "downsampling" else lr.class_weight,
                                    n_jobs = DECODING_N_JOBS_INNER,
                                    random_state=RANDOM_STATE,
                                    refit=True,
                                    use_legacy_attributes=False # toggled off to match forward compatiable code later, 
                                                                # that caused a cluttering warning before
                                )
                            else:
                                clf_current = clone(CLASSIFIERS[model_name])
                                if BALANCE_METHOD == "downsampling":
                                    clf_current.set_params(class_weight=None)

                            # Depending on which balancing method we chose, disable class_weight in classifier
                            if BALANCE_METHOD == "downsampling":
                                clf_current.set_params(class_weight=None)

                            # establish baseline fixed model across all subjects and regions.
                            pipeline = Pipeline([
                                ("regress_out_contrast",
                                RegressOutContrast(n_sensors=n_features)),
                                ("scaler", StandardScaler()),
                                ("pca", "passthrough"), # so do not include
                                ("clf", clf_current)
                            ])

                            if is_optimized:
                                # We do nested cv due to guidance from sklearn:
                                # https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html 
                                estimator = GridSearchCV(
                                    estimator=pipeline,
                                    param_grid={
                                        "clf__C": c_grid,
                                        #"pca": [
                                        #    "passthrough", # no PCA
                                        #    # vs with PCA:
                                        #    PCA(
                                        #        n_components=DECODING_PCA_N_COMPONENTS,
                                        #        svd_solver="full"
                                        #    )
                                        #]
                                    },
                                    scoring=CV_SCORING_METHOD,
                                    cv=inner_cv,
                                    n_jobs=DECODING_N_JOBS_INNER, # allowing parallelization
                                    refit=True,
                                    error_score="raise"
                                )
                            else:
                                estimator = pipeline

                            cv_results = cross_validate(
                                estimator,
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

                            cv_test_indices[key] = [
                                idx.copy() for idx in cv_results["indices"]["test"]
                            ]

                            selected_models[key] = []

                            for fitted in cv_results["estimator"]:

                                best = (
                                    fitted.best_estimator_
                                    if isinstance(fitted, GridSearchCV)
                                    else fitted
                                )

                                best_clf = best.named_steps["clf"]
                                best_pca = best.named_steps["pca"]

                                if isinstance(best_clf, LogisticRegressionCV): #asks whether best_clf is of type LogisticRegressionCV
                                    best_c = float(np.atleast_1d(best_clf.C_)[0])
                                    c_idx = int(np.argmin(np.abs(best_clf.Cs_ - best_c)))
                                    inner_score = float(best_clf.scores_[..., c_idx].mean()) 
                                elif isinstance(fitted, GridSearchCV):
                                    best_c = float(best_clf.C)
                                    inner_score = float(fitted.best_score_)
                                else:
                                    best_c = float(best_clf.C)
                                    inner_score = None

                                selected_models[key].append({
                                    "classifier": type(best_clf).__name__,
                                    "C": best_c,
                                    "pca": "off" if best_pca == "passthrough" else "95%",
                                    "n_components": (
                                        None if best_pca == "passthrough"
                                        else int(best_pca.n_components_)
                                    ),
                                    "inner_cv_score": inner_score
                                })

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
                                f"  Classifier uses {n_features}\n"
                                f"  c_grid: {c_grid}\n"
                                f"  best_c: {best_c}\n"
                                f"\n{clf_report}"
                            )

                            summary_rows.append({
                                "subject": subject,
                                "pas_comparison": comparison_name,
                                "feature_source": feature_source,
                                "time_window": window_name,
                                "representation": feature_name,
                                "model_variant": clf_name,
                                "n_trials": len(y),
                                "mean_accuracy": float(scores_cv.mean()),
                                "std_accuracy": float(scores_cv.std())
                            })


                            # Save checkpoint to disk
                            dump(
                                    {
                                        "subject": subject,
                                        "selected_trials": selected_trials,
                                        "cv_test_indices": cv_test_indices,
                                        "selected_models": selected_models,
                                        "summary_rows": summary_rows,
                                        "model_variants": MODEL_VARIANTS,
                                        "c_grid": c_grid,
                                        "inner_n_cv": inner_cv.n_splits,
                                        "random_state": RANDOM_STATE,
                                        "completed_configs": len(summary_rows),
                                        "expected_configs": n_configs,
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
    
    # save summary data to csv
    pd.DataFrame(summary_rows).to_csv(
        Path(results_path).with_suffix(".csv"),
        index=False
    )

    # =======================================
    # EVALUATION: SUMMARY HEATMAPS
    # =======================================

    for comparison_name in PAS_COMPARISONS:

        for feature_name, enabled in FEATURE_REPRESENTATIONS.items():

            if not enabled:
                continue

            matrices = {}

            for variant in MODEL_VARIANTS:
                matrices[variant] = np.array([
                    [
                        scores[source][comparison_name][variant][window][feature_name].mean() * 100
                        for window in TIME_WINDOWS
                    ]
                    for source in active_sources
                ])

            #baseline = matrices["Fixed Logistic Regression"]
            optimized_lr = matrices["Optimized Logistic Regression"]
            #optimized_svc = matrices["Optimized Linear SVC"]

            fig, axes = plt.subplots(
                1, len(MODEL_VARIANTS),
                figsize=(
                    5 * len(MODEL_VARIANTS),
                    max(4, len(active_sources) * 0.7 + 2)
                ),
                layout="constrained"
            )

            axes = np.atleast_1d(axes)

            panels = [
                #(baseline, "Fixed Logistic Regression", "Blues", 0, 100),
                (optimized_lr, "Optimized Logistic Regression", "Blues", 0, 100),
                #(optimized_svc, "Optimized Linear SVC", "Blues", 0, 100)
            ]

            for ax, (data, title, cmap, vmin, vmax) in zip(axes, panels):

                image = ax.imshow(
                    data,
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    aspect="auto"
                )

                ax.set_xticks(range(len(TIME_WINDOWS)))
                ax.set_xticklabels(list(TIME_WINDOWS))

                ax.set_yticks(range(len(active_sources)))
                ax.set_yticklabels(active_sources)

                ax.set_title(title)

                for (i, j), value in np.ndenumerate(data):
                    ax.text(
                        j, i, f"{value:.1f}",
                        ha="center",
                        va="center",
                        fontsize=9
                    )

                fig.colorbar(image, ax=ax, shrink=0.75)

            fig.suptitle(
                f"{comparison_name} | {feature_name} | Subject {subject}"
            )

            report.add_figure(
                fig,
                title=f"Summary | {comparison_name} | {feature_name}"
            )

            plt.close(fig)

    # ---------------------------------------
    # 3. SAVE REPORT
    # ---------------------------------------
    save_report(report, report_path)
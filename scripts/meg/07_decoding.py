# Mikkel and I agree that it can be done in two separate ways:
# 1. After 05_epochs.py (if in sensor space)
# 2. After both 05 and 06 if we want it in source space (which we probably do)

import sys
sys.path.append("..") # Adds the scripts/ directory to the path

import mne

from params import fnames, EPOCHS_TMIN, EPOCHS_TMAX, BASELINE, DOWNSAMPLE_RATE, N_CV, CLASSIFIERS, TIME_WINDOWS, FEATURE_REPRESENTATIONS, CV_SCORING_METHOD
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
from utils.regress_out_contrast import RegressOutContrast

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from tqdm import tqdm
import pickle as pkl

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


if __name__ == "__main__":
    parser = setup_argparser(description="Regressing the effect of contrast out of the signal", subject=True)
    args = parser.parse_args()
    subject = args.subject

    # ------------------------------------------------------------------
    # Open contrast report - we might eventually want it in a decoding report or preproc report idk
    # ------------------------------------------------------------------
    report_path = fnames.regress_contrast_report(subject=subject)
    report = setup_report(report_path, title=f"Regressing Contrast Out of Signal Report | {subject} ")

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

    # make sure every class has enough trials to have at least one in each crossval-fold
    classes, counts = np.unique(pas_score, return_counts=True)

    if counts.min() < N_CV:
        raise ValueError(
            f"Not enough trials for {N_CV}-fold CV."
            f"Class counts: {dict(zip(classes, counts))}"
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

    # empty dict to hold all the scores from each classifier for each kfold
    scores = {}

    # loop through all classifiers we want to test
    for clf_name, clf in CLASSIFIERS.items():

        # make a nested dictionary in the scores dictionary
        scores[clf_name] = {}

        # Lopp through each time window and all the ways we want to represent the data as features
        for window_name, representations in window_data.items():

            scores[clf_name][window_name] = {}

            for feature_name, X in representations.items():

                # we don't have contrast as an actual feature, so the number of features is lower
                n_features = X.shape[1] - 1

                # establish the pipeline
                pipeline = Pipeline(
                    [
                        ("regress_out_contrast",
                         RegressOutContrast(n_sensors = n_features)
                        ),
                        ("scaler", StandardScaler()),
                        ("clf", clf)
                    ]
                )

                # For the individual combination what are the scores?:
                scores_cv = cross_val_score(
                    pipeline,
                    X,
                    pas_score,
                    cv=kfold,
                    scoring=CV_SCORING_METHOD
                )

                # add that to the main dictionary for later comparison
                scores[clf_name][window_name][feature_name] = scores_cv

                print(
                f"[07_decoding.py] {subject}: "
                f"{clf_name} | {window_name} | {feature_name}: "
                f"{scores_cv.mean():.3f} "
                f"+/- {scores_cv.std():.3f}"
                )

    # =======================================
    # EVALUATION
    # =======================================
    # Accessing all stuff we need is pretty much here then:
        # All CV fold scores for logistic regression on VAN mean
        # scores["Logistic Regression"]["VAN"]["mean"]

        # Mean decoding accuracy for RBF SVM on P3a full
        # scores["RBF SVM"]["P3a"]["full"].mean()

    
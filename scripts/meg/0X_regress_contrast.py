# Idk when we'll do this, but I figured it might be smart to do early as well?
import sys
sys.path.append("..") # Adds the scripts/ directory to the path

import mne

from params import fnames EPOCHS_TMIN, EPOCHS_TMAX, DOWNSAMPLE_RATE
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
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
    # LOAD AND PREPARE EPOCHS DATA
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

    # we're only really interested in the epochs where a target was presented if I understand correctly?
    idx = np.where(
        epochs.metadata["epoch_type"] == "target"
    )[0]

    metadata = epochs.metadata.iloc[idx]
    counts = metadata["subjective_combined"].value_counts()
    print(counts)

    # This balances them or what?
    # Randomly select n trials from each response
    n = counts.min()
    metadata = metadata.groupby("subjective_combined").sample(
        n=n,
        random_state=99
    )

    # Get the original epoch indices so we can make a subset
    idx = metadata.index.to_numpy()

    epochs_subset = epochs[idx]
    MEG_data = epochs_subset.get_data()
    contrast = epochs_subset.metadata["target_contrast"].to_numpy()
    pas_score = epochs_subset.metadata["subjective_combined"]

    print("MEG data shape:", MEG_data.shape)
    print("Contrast shape:", contrast.shape)

    # =======================================
    # SETUP SCIKIT-LEARN STUFF
    # =======================================
    ncv=10
    scaler = StandardScaler()
    kfold = StratifiedKFold(ncv, shuffle=True)
    clf = LogisticRegression(
        random_state = 99,
        C=1.0,
        max_iter=1000,
        l1_ratio=1 # use 'L1' as that was what Lau did
    )

    # =================================================
    # APPLY LAURA's SMART CLASS AND DO CROSS-VALIDATION
    # =================================================

    scores = np.empty((ncv, MEG_data.shape[-1]))

    pipeline_regress_out_no_print = Pipeline([
        ("regress_out_contrast", RegressOutContrast(n_sensors=n_sensors)),
        ("scaler", scaler),
        ("clf", clf)
    ])

    for t in tqdm(range(MEG_data.shape[-1])): # loop over time points
        X_t = MEG_data[:, :, t]
        
        X_with_contrast = np.column_stack([
            X_t,
            contrast
        ])
        scores_t = cross_val_score(
            pipeline_regress_out_no_print, 
            X_with_contrast, 
            pas_score, 
            cv=kfold
            )
            
        scores[:, t] = scores_t

    # =================================================
    # PLOT IT
    # =================================================
    fig, ax = plt.subplots(1, 1, figsize=(10, 6), dpi=300)
    # Plot accuracy of each cross-validation fold
    for score_cv in scores:
        ax.plot(
            epochs.times,
            score_cv*100,
            alpha=0.05,
            linewidth=1,
            color="darkgreen"
        )

    # Plot the average across cross-validation folds
    average_score = scores.mean(axis=0)

    ax.plot(
        epochs.times,
        average_score*100,
        linewidth=2,
        color="darkgreen",
        label="Decoding accuracy\nacross CV folds"
    )

    # Aesthetics
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Time (s)")
    ax.axvline(0, color = "grey", linestyle = "--", label="Stimulus presentation")


    # remove top and right spines
    for spine_label in ["top", "right"]:
        ax.spines[spine_label].set_visible(False)

    # add legend
    ax.legend(frameon=False)

    plt.tight_layout()

    report.add_figure(
        plt,
        title="Decoding accuracy for PAS after contrast regressed out"
    )

import sys 
sys.path.append("..")

import gc
import mne
from pathlib import Path
import pickle
import numpy as np

from params import EPOCHS_TMIN, EPOCHS_TMAX, BASELINE, DOWNSAMPLE_RATE, MINIMUM_NORM_METHOD, src_info, fnames, LAMBDA2_SNR, SUBJECT_TO
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report

if __name__ == "__main__":
    parser = setup_argparser(description="Compute source time courses from epochs", subject=True)
    args = parser.parse_args()
    subject = args.subject

    # ------------------------------------------------------------------
    # Prepare paths
    # ------------------------------------------------------------------
    fwd_path = fnames.forward_model(subject=subject, src_info=src_info["surface"])
    morph_path = fnames.morph(subject=subject, src_info=src_info["surface"], subject_to=SUBJECT_TO)
    epochs_path = fnames.epochs(subject=subject, EPOCHS_TMIN=EPOCHS_TMIN, EPOCHS_TMAX=EPOCHS_TMAX, BASELINE=BASELINE, DOWNSAMPLE_RATE=DOWNSAMPLE_RATE) 
    
    # ------------------------------------------------------------------
    # Load metadata, filter and load filtered epochs
    # ------------------------------------------------------------------
    epochs = mne.read_epochs(epochs_path, preload=False) # preloade "False" to only 
                                                         # load metadata for filtering
    
    # Select only the subset of epochs that are "correct" and "targets" e.g. stimulus_0 and stimulus_1
    epochs = epochs["epoch_type == 'target' and correct == True"]
    epochs.load_data() # load epochs data now, after filtering to reduce RAM usage

    # ------------------------------------------------------------------
    # Open a report
    # ------------------------------------------------------------------
    report_path = fnames.stcs_report(subject=subject)
    report = setup_report(report_path, title=f"Source Time Course | {subject}")

    # ------------------------------------------------------------------
    # Compute noise covariance and save to report
    # ------------------------------------------------------------------    
    noise_cov = mne.compute_covariance(inst=epochs, tmin=None, tmax=0, method='auto')
    # noise_cov.plot(epochs.info) commented out to reduce RAM usage, no background plotting
    # see figure in the report instead, the noise covariance matrix is added below
    report.add_covariance(
        cov=noise_cov, info=epochs_path, title="Noise Covariance", tags=("covariance",)
    )
    save_report(report, report_path)

    # memory handling
    del report
    gc.collect()

    # ------------------------------------------------------------------
    # Prepare and precompute inverse operator
    # ------------------------------------------------------------------    
    fwd = mne.read_forward_solution(fwd_path)
    inverse_operator = mne.minimum_norm.make_inverse_operator(
        epochs.info, 
        fwd,
        noise_cov
    )

    inv_prepared = mne.minimum_norm.prepare_inverse_operator(
        inverse_operator,
        nave=1, # single trial epochs, means number of averages
        lambda2 = 1 / LAMBDA2_SNR**2,
        method=MINIMUM_NORM_METHOD 
    )

    # more memory handling
    del fwd, noise_cov, inverse_operator
    gc.collect()

    # ------------------------------------------------------------------
    # Get source time courses
    # ------------------------------------------------------------------ 
    stcs = mne.minimum_norm.apply_inverse_epochs(
        epochs, inv_prepared,
        method=MINIMUM_NORM_METHOD,
        lambda2=1/LAMBDA2_SNR**2, 
        pick_ori='normal',      # perpendicular to cortex
        prepared=True,          # uses the precomputed operator
        return_generator=True 
    )

    # ------------------------------------------------------------------
    # Morph to fsaverage for group level analysis
    # ------------------------------------------------------------------ 
    morph = mne.read_source_morph(morph_path)
    stcs_morphed = [morph.apply(stc) for stc in stcs]

    # just more memory handling
    metadata_copy = epochs.metadata.copy()
    events_copy = epochs.events.copy()
    del epochs, inv_prepared, morph
    gc.collect()
    
    # ------------------------------------------------------------------
    # Save morphed source time courses
    # ------------------------------------------------------------------ 
    stcs_path = fnames.stcs(subject=subject)

    # We save the source time courses alongside the metadata for later use e.g. decoding
    with open(stcs_path, "wb") as f:
        pickle.dump(
            {
            "stcs": stcs_morphed,
            "metadata": metadata_copy,
            "events": events_copy
            },
            f,
            protocol = pickle.HIGHEST_PROTOCOL # saves to disk without copying (saves lots of RAM, like prevents doubling)
                                               # protocol made for big scientific arrays
        ),
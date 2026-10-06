import mne
from pathlib import Path
import pickle

import sys 
sys.path.append("..")

from params import SRC_SPACING, VOL_SPACING, EPOCHS_TMIN, EPOCHS_TMAX, BASELINE, DOWNSAMPLE_RATE, L_FREQ, H_FREQ, FILT_METHOD, SUBJECT_TO, MINIMUM_NORM_METHOD, fnames
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report


if __name__ == "__main__":
    parser = setup_argparser(description="Compute source time courses from epochs", subject=True)
    args = parser.parse_args()
    subject = args.subject


    # ------------------------------------------------------------------
    # Prepare to load all the needed elements
    # ------------------------------------------------------------------

    src_path = fnames.src_combined(subject=subject, surf_spacing=SRC_SPACING, vol_spacing=VOL_SPACING)
    fwd_path = fnames.forward_model(subject=subject, src_info=src_info)
    morph_path = fnames.morph(subject=subject, src_info=src_info, subject_to=SUBJECT_TO)
    epochs_path = fnames.epochs(subject=subject, EPOCHS_TMIN=EPOCHS_TMIN, EPOCHS_TMAX=EPOCHS_TMAX, BASELINE=BASELINE, DOWNSAMPLE_RATE=DOWNSAMPLE_RATE) 
    
    # ------------------------------------------------------------------
    # Load epochs, and choose a subset of them (all targets for example as you may run into memory problems otherwise)
    # ------------------------------------------------------------------
    epochs = mne.read_epochs(epochs_path)
    epochs = epochs["stimulus_0"]

    # ------------------------------------------------------------------
    # Open a report
    # ------------------------------------------------------------------
    report_path = fnames.stcs_report(subject=subject)
    report = setup_report(report_path, title=f"Source Time Course | {subject}")

    # ------------------------------------------------------------------
    # Compute covariance between sensors for whitening and add to report
    # ------------------------------------------------------------------    
    noise_cov = mne.compute_covariance(inst=epochs, tmin=None, tmax=0)
    noise_cov.plot(epochs.info)
    report.add_covariance(
        cov=noise_cov, info=info, title="Noise Covariance", tags=("covariance",)
    )

    # ------------------------------------------------------------------
    # Inverse
    # ------------------------------------------------------------------    
    fwd = mne.read_forward_solution(fwd_path)
    inverse_operator = mne.minimum_norm.make_inverse_operator(
        epochs.info, 
        fwd,
        noise_cov
    )

    # ------------------------------------------------------------------
    # Get source time courses
    # ------------------------------------------------------------------ 
    stcs = mne.minimum_norm.apply_inverse_epochs(
        epochs, inv,
        method=MINIMUM_NORM_METHOD,
        lambda2=1.0 / 9.0
    )

    # ------------------------------------------------------------------
    # Morph to fsaverage to we can analyse at group level
    # ------------------------------------------------------------------ 
    morph = mne.read_source_morph(morph_path)
    stcs_morphed = [morph.apply(stc) for stc in stcs]

    # ------------------------------------------------------------------
    # Save morphed source time courses
    # ------------------------------------------------------------------ 
    stcs_path = fnames.stcs(subject=subject)

    with open(stcs_path, "wb") as f:
        pickle.dump(stcs_morphed, f)

    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------ 
    save_report(report, report_path)
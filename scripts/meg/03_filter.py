import sys
sys.path.append("..") # Adds the scripts/ directory to the path

import mne
import pandas as pd

from params import fnames, L_FREQ, H_FREQ, ICA_L_FREQ, FILT_METHOD, BAD_CHANNELS, DATES
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report


if __name__ == "__main__":
    parser = setup_argparser(
        description="Apply filter to raw data",
        subject=True,
        plot_bad_channels=True, # we explicitly set plot_bad_channels to True for this one "opt in"
        )
    args = parser.parse_args()
    subject = args.subject
    plot_bad_channels = args.plot_bad_channels

    # ------------------------------------------------------------------
    # Get subject-specific information
    # ------------------------------------------------------------------
    bad_chs_sub = BAD_CHANNELS.get(subject, [])
    date = DATES.get(subject, None)
    
    if bad_chs_sub == []:
        print(f"No bad channels defined for {subject}")

    if date is None:
        raise ValueError(f"No recording date defined for {subject}. Make sure to add it to the DATES dictionary in the params.py file")

    # ------------------------------------------------------------------
    # Load raw data
    # ------------------------------------------------------------------
    raw_path = fnames.sub_raw(subject=subject, date=date)

    # read in the data
    raw = mne.io.read_raw_fif(raw_path, preload=True)

    # add the bad channels to the raw info
    raw.info["bads"] = bad_chs_sub

    # get subject info
    subject_info_path = fnames.subject_info(subject = subject)
    subject_info = pd.DataFrame.from_dict(raw.info["subject_info"], orient="index")
    subject_info_csv = subject_info.to_csv(subject_info_path)

    # ------------------------------------------------------------------
    # Create preprocessing report
    # ------------------------------------------------------------------

    report_path = fnames.preproc_report(subject=subject)
    report = setup_report(report_path, title=f"Preprocessing Report | {subject} ")

    # add raw data to the report with out any preprocessing
    report.add_raw(
        raw, 
        title="Raw data", 
        psd=plot_bad_channels,  # PSD useful for identifying noisy/bad channels
        butterfly=20, # show 20 segments 
        replace=True
    )
    
    # ------------------------------------------------------------------
    # Pick channels to filter
    # ------------------------------------------------------------------
    picks_to_filter = mne.pick_types(
        raw.info, meg=True, eeg=False, eog=True, ecg=True, exclude=[]
    )

    # ------------------------------------------------------------------
    # Apply standard bandpass filter
    # ------------------------------------------------------------------
    print(f"[03_filter.py]: Creating filtered data for standard bandpass filter\n")
    raw_filtered = raw.copy()
    raw_filtered.filter(L_FREQ, H_FREQ, method=FILT_METHOD, picks=picks_to_filter, phase="zero", n_jobs=-1)

    # save the filtered data
    filtered_path = fnames.sub_filtered(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)
    filtered_path.parent.mkdir(parents=True, exist_ok=True)
    raw_filtered.save(filtered_path, overwrite=True)

    report.add_raw(
        raw_filtered, 
        title=f"Filtered data ({L_FREQ}-{H_FREQ} Hz)", 
        psd=plot_bad_channels, 
        butterfly=20, 
        replace=True
    )
    
    del raw_filtered

    # ------------------------------------------------------------------
    # Filter for ICA (higher high-pass cutoff, to remove slow drifts that can interfere with ICA
    # ------------------------------------------------------------------
    print(f"[03_filter.py]: Creating filtered data for ICA\n")
    raw_ica = raw.copy()
    
    # filter the data between ICA_L_FREQ and H_FREQ
    raw_ica.filter(ICA_L_FREQ, H_FREQ, method=FILT_METHOD, picks=picks_to_filter, n_jobs=-1)

    # create a filepath 
    # TODO: # We can improve the code by using an appropriate _STR version for floats to avoid violating mne naming conventions
            # We don't do that now though as it is bothersome...
    filtered_path = fnames.sub_filtered(subject=subject, l_freq=ICA_L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)
    filtered_path.parent.mkdir(parents=True, exist_ok=True)

    # save the filtered ica data
    raw_ica.save(filtered_path, overwrite=True)

    # add to the report!
    report.add_raw(
        raw_ica, 
        title=f"ICA prepared filtered data ({ICA_L_FREQ}-{H_FREQ} Hz)", 
        psd=plot_bad_channels, 
        butterfly=20, 
        replace=True
    )
    
    del raw_ica

    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------
    save_report(report, report_path)
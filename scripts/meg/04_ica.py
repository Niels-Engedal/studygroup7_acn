import mne
from mne.preprocessing import ICA, create_ecg_epochs, create_eog_epochs

import sys 
sys.path.append("..")

from params import fnames, L_FREQ, H_FREQ, ICA_L_FREQ, FILT_METHOD, N_ICA_COMPONENTS, ICA_METHOD, RANDOM_STATE, ICA_DECIM, MAX_ICA_ITER
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report


if __name__ == "__main__":
    parser = setup_argparser(description="Run ICA decomposition of the data and identify artefact components", subject=True)
    args = parser.parse_args()
    subject = args.subject

    # ------------------------------------------------------------------
    # Open preprocessing report
    # ------------------------------------------------------------------
    report_path = fnames.preproc_report(subject=subject)
    report = setup_report(report_path, title=f"Preprocessing Report | {subject} ")

    # ------------------------------------------------------------------
    # Load filtered data with higher high-pass cutoff, to remove slow drifts that can interfere with ICA
    # ------------------------------------------------------------------
    
    raw_filtered_ica_path = fnames.sub_filtered(subject=subject, l_freq=ICA_L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)
    
    # Loading in filtered data
    raw_ica = mne.io.read_raw(raw_filtered_ica_path)

    # ------------------------------------------------------------------
    # Fit ICA to the data
    # ------------------------------------------------------------------

    # TODO: we have no clear warning in the code or in the report whether it converged or not. 
        # It didn't for subject 0180 with default settings on 08/10/2026 ~13:30
    ica = mne.preprocessing.ICA(n_components=N_ICA_COMPONENTS, random_state=RANDOM_STATE, method=ICA_METHOD)
    ica.fit(raw_ica, decim=ICA_DECIM)

    # ------------------------------------------------------------------
    # Find onsets of heart beats and blinks. Create epochs around them
    # ------------------------------------------------------------------
    ecg_epochs = create_ecg_epochs(raw_ica, tmin=-0.3, tmax=0.3, preload=False)
    eog_epochs = create_eog_epochs(raw_ica, tmin=-0.5, tmax=0.5, preload=False)
    
    
    # ------------------------------------------------------------------
    # Find ICA components that correlate with heart beats.
    # ------------------------------------------------------------------
    ecg_epochs.decimate(5)
    ecg_epochs.load_data()
    ecg_epochs.apply_baseline((None, None))
    ecg_inds, ecg_scores = ica.find_bads_ecg(ecg_epochs, method="ctps")
    print("    Found %d ECG indices" % (len(ecg_inds),))


    # ------------------------------------------------------------------
    # Find ICA components that correlate with eye movement
    # ------------------------------------------------------------------
    
    eog_epochs.decimate(5)
    eog_epochs.load_data()
    eog_epochs.apply_baseline((None, None))
    eog_inds, eog_scores = ica.find_bads_eog(eog_epochs)
    print("    Found %d EOG indices" % (len(eog_inds),))

    # ------------------------------------------------------------------
    # mark the components to be excluded
    # ------------------------------------------------------------------
    ica.exclude = ecg_inds + eog_inds

    # ------------------------------------------------------------------
    # save ica!
    # ------------------------------------------------------------------
    ica_path = fnames.sub_ica(subject=subject, l_freq=ICA_L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)
    ica.save(ica_path, overwrite=True)

    del raw_ica

    # ------------------------------------------------------------------
    # Load the data with a LESS high high-pass cutoff
    # ------------------------------------------------------------------
    # Specify the path for the subject and the correct parameters used to generate the filtered data
    raw_filtered_path = fnames.sub_filtered(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)

    # load the data
    raw_filtered = mne.io.read_raw(raw_filtered_path, preload=True)

    # ------------------------------------------------------------------
    # add the ICA components to the report and save it
    # ------------------------------------------------------------------
    # this part adds lots and lots and lots of components for some subjects, idk if we really want to inspect all of those? 
    # therefore we split into two:

    # Overview of all components
    report.add_ica(
        ica,
        title="ICA component overview",
        inst=None,
        picks=None,
        replace=True
    )

    # Detailed view of the excluded ICA components
    report.add_ica(
        ica, title="Rejected ICA components", inst=raw_filtered, 
        picks=ica.exclude, # only see the ones we exclude
        ecg_evoked=ecg_epochs.average(), ecg_scores=ecg_scores, 
        eog_evoked=eog_epochs.average(), eog_scores=eog_scores,
        replace=True
    )
    
    # ------------------------------------------------------------------
    # Apply ICA and save 
    # ------------------------------------------------------------------
    raw_filtered_ica_path = fnames.sub_filtered_ica(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)

    raw_filtered_ica = ica.apply(raw_filtered)
    raw_filtered_ica.save(raw_filtered_ica_path, overwrite=True)


    # ------------------------------------------------------------------
    # Add the ICA cleaned raw data to the report
    # ------------------------------------------------------------------
    # adding it to the report
    report.add_raw(
        raw_filtered_ica, 
        title=f"Filtered data ({L_FREQ}-{H_FREQ} Hz) after ICA cleaning", 
        psd=True, 
        butterfly=20, 
        replace=True
    )

    # ------------------------------------------------------------------
    # Save the report
    # ------------------------------------------------------------------
    save_report(report, report_path)   
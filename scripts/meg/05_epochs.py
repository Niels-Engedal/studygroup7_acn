import sys
sys.path.append("..") # Adds the scripts/ directory to the path

import mne

from params import fnames, L_FREQ, H_FREQ, FILT_METHOD, EPOCHS_TMIN, EPOCHS_TMAX, DOWNSAMPLE_RATE, BASELINE, EVENT_IDS, EVENTS_MIN_DURATION
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
from utils.preprocessing import update_event_id
from utils.photodiode import rising_edges
import numpy as np



if __name__ == "__main__":
    parser = setup_argparser(description="Epoch the data", subject=True)
    args = parser.parse_args()
    subject = args.subject
    do_photodiode = args.do_photodiode

    # ------------------------------------------------------------------
    # Open preprocessing report
    # ------------------------------------------------------------------
    report_path = fnames.preproc_report(subject=subject)
    report = setup_report(report_path, title=f"Preprocessing Report | {subject} ")

    # ------------------------------------------------------------------
    # Load the ICA preprocessed data
    # ------------------------------------------------------------------
    # Define path
    # TODO: SHOULD BE
    raw_ica_path = fnames.sub_filtered_ica(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)
    
    # Load the data
    raw_ica = mne.io.read_raw(raw_ica_path)

    # ------------------------------------------------------------------
    # Now you've had some practise working this way! 
    # Try to create headings yourself and add relevant code!
    # What steps need to be done? 
    # Which things can we visualise on the way to make sure everything looks good? 
    # hint hint hints: 
    #   https://mne.tools/stable/generated/mne.Report.html#mne.Report.add_events
    #   https://mne.tools/stable/generated/mne.Report.html#mne.Report.add_epochs
    # maybe also take a look at the photodiode notebook?
    # ------------------------------------------------------------------

    # Find events
    print("[05_epochs.py] - Finding events")
    events = mne.find_events(raw_ica, stim_channel="STI101", min_duration=EVENTS_MIN_DURATION)

    sfreq = raw_ica.info["sfreq"]

    report.add_events(
        events=events,
        sfreq=sfreq,
        title="Events before anything"
    )

    # Create new list of actual event_id's in the data:
    print("[05_epochs.py] - Updating events")
    event_id = update_event_id(events, EVENT_IDS)    

    report.add_events(
        events,
        #event_id,
        title="Events after update_event_id",
        sfreq=sfreq
        #first_samp=raw_ica.first_samp,
    )

    # Plot events
    print("[05_epochs.py] - Adding event plot to report")
    report.add_figure(
        mne.viz.plot_events(events, event_id=event_id, first_samp=raw_ica.first_samp),
        title="Events after update_event_id"
    )

    print("[05_epochs.py] - Create epochs")
    epochs = mne.Epochs(
        raw_ica, 
        events = events, 
        event_id = event_id, 
        tmin = EPOCHS_TMIN, 
        tmax = EPOCHS_TMAX,  
        baseline = BASELINE, 
        reject = None, # important for adding metadata
        preload = True
    )

    report.add_epochs(
        epochs, 
        title=f"Epochs for {subject} before resampling", 
        psd=True,
        replace=True
    )

    # ------------------------------------------------------------------
    #                             PHOTODIODE
    # ------------------------------------------------------------------
    if do_photodiode:
        print("[05_epochs.py] - Doing Photodiode Latency Correction")
        photodiode_data = raw_ica.get_data(picks="MISC002").squeeze()
        photodiode_trigs = rising_edges(photodiode_data, raw_ica.info["sfreq"])
        photodiode_trigs = photodiode_trigs + raw_ica.first_samp

        photodiode_events = np.array([photodiode_trigs, [0]*len(photodiode_trigs), [1]*len(photodiode_trigs)]).T
        
        #TODO: plot if we want it or figure out how to save plot and add it to report
        print("[05_epochs.py] - Plotting photodiode events before correction")
        plot_before_correction = raw_ica.plot(picks="MISC002", events=photodiode_events, start=230, duration=10);
        report.add_figure(plot_before_correction, title="Plot before photodiode correction")

        # find the trigger values for the events with photodiode (the gabor patches)
        stim_trigs = [1, 3]
        events_stim = np.array([event for event in events if event[-1] in stim_trigs])

        # compare event timing from photodiode and triggers
        diff = []

        for event in events_stim:
            samp = event[0] # find the sample of the event e.g. at sample 2000 so 2 seconds into recording at 1000 hz

            # find the nearest matching photodiode event
            difference = np.abs(photodiode_trigs - samp)
            idx = difference.argmin()
            diff.append(photodiode_trigs[idx]-samp)

        # count each of the occurences 
        np.unique(diff, return_counts=True)

        events[:, 0] = events[:, 0] + 36 # adding 36 as it is the mode

        # TODO: plot if we want it and figure out how to save it and add to report
        print("[05_epochs.py] - Plotting photodiode events after correction")
        plot_after_correction = raw_ica.plot(picks="MISC002", events=events, start=230, duration=5, event_id=event_id);
        report.add_figure(plot_after_correction, title="Plot after photodiode correction")


    # Resample - we first do this after we've potentially done photodiode as it is 
    print(f"[05_epochs.py] - Resampling to {DOWNSAMPLE_RATE}")
    epochs.resample(DOWNSAMPLE_RATE)

    # Add to report
    report.add_epochs(
        epochs, 
        title=f"Epochs for {subject} after resampling {DOWNSAMPLE_RATE}", 
        psd=True,
        replace=True
    )


    # ------------------------------------------------------------------
    # Save epochs. Remember to include relevant parameters in file name
    # ------------------------------------------------------------------
    print("[05_epochs.py] - Saving epochs")
    epoch_path = fnames.epochs(subject = subject, EPOCHS_TMIN = EPOCHS_TMIN, EPOCHS_TMAX = EPOCHS_TMAX, BASELINE = BASELINE, DOWNSAMPLE_RATE = DOWNSAMPLE_RATE)

    epoch_path.parent.mkdir(parents=True, exist_ok=True)

    epochs.save(epoch_path, overwrite=True)


    # ------------------------------------------------------------------
    # Add behavioral metadata to the epochs
    # ------------------------------------------------------------------
    print("[05_epochs.py] - Behavioral meta data NOT YET IMPLEMENTED")


    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------
    save_report(report, report_path)
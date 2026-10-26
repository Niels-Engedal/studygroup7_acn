import sys
sys.path.append("..") # Adds the scripts/ directory to the path

import mne

from params import fnames, L_FREQ, H_FREQ, FILT_METHOD, EPOCHS_TMIN, EPOCHS_TMAX, DOWNSAMPLE_RATE, BASELINE, EVENT_IDS, EVENTS_MIN_DURATION
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
from utils.preprocessing import update_event_id
from utils.photodiode import rising_edges
import numpy as np
import pandas as pd



if __name__ == "__main__":
    parser = setup_argparser(
        description="Epoch the data",
        subject=True,
        do_photodiode=True, # explicitly opt into this one
        )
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
    raw_ica_path = fnames.sub_filtered_ica(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)
    
    # Load the data
    raw_ica = mne.io.read_raw(raw_ica_path, preload=True)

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
        title="Events before anything",
        replace=True
    )

    # Create new list of actual event_id's in the data:
    print("[05_epochs.py] - Updating events")
    event_id = update_event_id(events, EVENT_IDS)    

    report.add_events(
        events,
        #event_id,
        title="Events after update_event_id",
        sfreq=sfreq,
        #first_samp=raw_ica.first_samp,
        replace=True
    )

    # Plot events
    print("[05_epochs.py] - Adding event plot to report")
    report.add_figure(
        mne.viz.plot_events(events, event_id=event_id, first_samp=raw_ica.first_samp),
        title="Events after update_event_id (samples)",
        replace=True
    )

    # ------------------------------------------------------------------
    #                             PHOTODIODE
    # ------------------------------------------------------------------
    # Make a copy that we'll use from now on.
    adjusted_events = events.copy()
    if do_photodiode:
        from utils.photodiode import adjust_timing_of_events_photodiode, estimate_stimulus_durations, add_stimulus_duration_to_report
        print("[05_epochs.py] - Doing Photodiode Latency Correction")
        


        # Subject 0188 had photodiode fall off, so we're using Laura's predetermined fix for this subject
        if subject == "0188":
            adjusted_events[:, 0] = adjusted_events[:, 0] + 36

        else:
            # for the rest of the subjects we work through like this:
            adjusted_events = adjust_timing_of_events_photodiode(
                raw = raw_ica,
                events = events, 
                event_id = event_id,
                report = report
            )

            stimulus_lengths, stim_begin, stim_end = estimate_stimulus_durations(
                raw = raw_ica,
                events = adjusted_events
            )

            # add stimulus duration to report
            add_stimulus_duration_to_report(
                report = report,
                stimulus_lengths = stimulus_lengths,
                title=f"Stimulus durations for {subject}"
            )

        # ================== Old code ====================
        # photodiode_data = raw_ica.get_data(picks="MISC002").squeeze()
        # photodiode_trigs = rising_edges(photodiode_data, raw_ica.info["sfreq"])
        # photodiode_trigs = photodiode_trigs + raw_ica.first_samp

        # photodiode_events = np.array([photodiode_trigs, [0]*len(photodiode_trigs), [1]*len(photodiode_trigs)]).T
        
        # print("[05_epochs.py] - Plotting photodiode events before correction")
        # plot_before_correction = raw_ica.plot(picks="MISC002", events=photodiode_events, start=230, duration=10);
        # report.add_figure(plot_before_correction, title="Plot before photodiode correction", replace=True)

        # # find the trigger values for the events with photodiode (the gabor patches)
        # stim_trigs = [1, 3]
        # events_stim = np.array([event for event in events if event[-1] in stim_trigs])

        # # compare event timing from photodiode and triggers
        # diff = []

        # for event in events_stim:
        #     samp = event[0] # find the sample of the event e.g. at sample 2000 so 2 seconds into recording at 1000 hz

        #     # find the nearest matching photodiode event
        #     difference = np.abs(photodiode_trigs - samp)
        #     idx = difference.argmin()
        #     diff.append(photodiode_trigs[idx]-samp)

        # # count each of the occurences 
        # np.unique(diff, return_counts=True)

        # events[:, 0] = events[:, 0] + 36 # adding 36 as it is the mode

        
        # print("[05_epochs.py] - Plotting photodiode events after correction")
        # plot_after_correction = raw_ica.plot(picks="MISC002", events=events, start=230, duration=5, event_id=event_id);
        # report.add_figure(plot_after_correction, title="Plot after photodiode correction", replace=True)


    print("[05_epochs.py] - Create epochs")
    epochs = mne.Epochs(
        raw_ica, 
        events = adjusted_events, 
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
    #                             RESAMPLE
    # ------------------------------------------------------------------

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
    # Add behavioral metadata to the epochs
    # ------------------------------------------------------------------
    print("[05_epochs.py] - Adding behavioral metadata")

    # Load behavioral data
    behav_path = fnames.sub_behav(subject=subject)
    behav_data = pd.read_csv(behav_path)

    # We create a copy of the same behav row for each trigger (gabor, mask, response and PAS)
    behav_data_expanded = behav_data.loc[
        behav_data.index.repeat(4)
    ].reset_index(drop=True)

    # To make it easy for us later we add which type it is (gabor = target)
    behav_data_expanded["epoch_type"] = [
        epoch_type
        for _ in range(len(behav_data))
        for epoch_type in ["target", "mask", "response", "PAS_rating"]
    ]

    # add correct
    behav_data_expanded["correct"] = [
        target == response
        for target, response in zip(
            behav_data["target_type"],
            behav_data["objective_response"]
        )
        for _ in range(4)
    ]

    # We check if they now are actually the same length:
    assert len(epochs) == len(behav_data_expanded), f"Length of epochs ({len(epochs)}) does not match length of behavioral data ({len(behav_data_expanded)})"

    # If they are, we add the metadata to the epochs
    epochs.metadata = behav_data_expanded

    # Replicating Laura's check that we can now filter to only targets for example:
    temp_stim_zero = epochs["stimulus_0"]
    assert len(temp_stim_zero.metadata["epoch_type"].unique()) == 1, f"Number of epoch_types for only 'stimulus_0' was not one, it was {temp_stim_zero.metadata["epoch_type"].unique()}. Adding metadata seems to have failed."

    # ------------------------------------------------------------------
    # DROP BAD EPOCHS
    # ------------------------------------------------------------------
    epochs.drop_bad() # hopefully this is correct?

    # If the above assertions pass, we will save the epochs
    # ------------------------------------------------------------------
    # Save epochs.
    # ------------------------------------------------------------------
    print("[05_epochs.py] - Saving epochs")
    epoch_path = fnames.epochs(subject = subject, EPOCHS_TMIN = EPOCHS_TMIN, EPOCHS_TMAX = EPOCHS_TMAX, BASELINE = BASELINE, DOWNSAMPLE_RATE = DOWNSAMPLE_RATE)

    epoch_path.parent.mkdir(parents=True, exist_ok=True)

    epochs.save(epoch_path, overwrite=True)

    # ------------------------------------------------------------------
    # Rough inspection of evoked response to add to report
    # ------------------------------------------------------------------
    # Pick the epochs that fit with each PAS rating
    target_pas1 = temp_stim_zero[temp_stim_zero.metadata["subjective_response"]==1]
    target_pas2 = temp_stim_zero[temp_stim_zero.metadata["subjective_response"]==2]
    target_pas3 = temp_stim_zero[temp_stim_zero.metadata["subjective_response"]==3]
    target_pas4 = temp_stim_zero[temp_stim_zero.metadata["subjective_response"]==4]

    channel_types = ["mag", "grad"]

    for ch in channel_types:
        # Let MNE pick types to avoid ones that don't make sense to use
        mag_picks = mne.pick_types(
            epochs.info,
            meg=ch, # choosing just True doesn't let
            stim=False,
            eog=False,
            ecg=False,
            exclude="bads"
        )

        # Pick a single channel out of those mne has chosen
        single_ch = epochs.ch_names[mag_picks[0]]
        print(f"[05 - Epochs]: Using single MEG of type {ch} channel: {single_ch}")

        # Make the average of that single channel for each PAS rating
        target_pas1_evo_single = target_pas1.average(picks=[single_ch])
        target_pas2_evo_single = target_pas2.average(picks=[single_ch])
        target_pas3_evo_single = target_pas3.average(picks=[single_ch])
        target_pas4_evo_single = target_pas4.average(picks=[single_ch])

        # Plot it
        single_channel_plot = mne.viz.plot_compare_evokeds(
            {
                f"PAS 1 (n={len(target_pas1)})": target_pas1_evo_single,
                f"PAS 2 (n={len(target_pas2)})": target_pas2_evo_single,
                f"PAS 3 (n={len(target_pas3)})": target_pas3_evo_single,
                f"PAS 4 (n={len(target_pas4)})": target_pas4_evo_single,
            },
            picks=[single_ch],
            show=False
        )

        # Add them to the report
        report.add_figure(
            single_channel_plot,
            title=f"{subject}: Single channel ({single_ch}) Evoked Response",
            replace=True,
        )

    # Now we try with all occipital sensors:

    # Find the precise channels for our MEGIN occipital channels 
    occipital_picks = mne.channels.read_vectorview_selection("occipital", info=epochs.info)

    print(f"[05 - Epochs]: Occipital channels picked to plot evokeds: {occipital_picks}")

    # Average across only the sensors we've selected for each PAS rating
    target_pas1_evo = target_pas1.average(picks=occipital_picks)
    target_pas2_evo = target_pas2.average(picks=occipital_picks)
    target_pas3_evo = target_pas3.average(picks=occipital_picks)
    target_pas4_evo = target_pas4.average(picks=occipital_picks)

    # Make the plots
    comparison_evokeds_plot = mne.viz.plot_compare_evokeds(
        {
            f"PAS 1 (n={len(target_pas1)})": target_pas1_evo,
            f"PAS 2 (n={len(target_pas2)})": target_pas2_evo,
            f"PAS 3 (n={len(target_pas3)})": target_pas3_evo,
            f"PAS 4 (n={len(target_pas4)})": target_pas4_evo,
        },
        picks=occipital_picks,
        combine="mean",
        show=False
    )

    print(
        f"[05_epochs.py] - plot_compare_evokeds created "
        f"{len(comparison_evokeds_plot)} figures"
    )

    # Add them to the report
    report.add_figure(
        comparison_evokeds_plot,
        title=f"{subject}: Occipital Evoked Responses",
        caption=[
            "Occipital magnetometers - mean across selected sensors",
            "Occipital gradiometers - mean across selected sensors",
        ],
        replace=True,
    )

    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------
    save_report(report, report_path)
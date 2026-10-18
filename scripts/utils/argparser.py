
import argparse as ap
from params import PIPELINE_STEPS, DATES 

def setup_argparser(description: str,
formatter_class=ap.HelpFormatter,
 subject:bool = True, # we only by default want other scripts to get subjects unless they explicitly opt into it
 subjects:bool = False,
 plot_bad_channels:bool = False,
 do_photodiode:bool = False,
 pipeline_steps: bool = False,
 decoding_space: bool = False):
 #or what do we do to do multiple subjects?
 # The current version I've added the idea is that we can either provide a list of multiple subject id's
 # or it can lookup all subjects in the raw folder with "all"?
    parser = ap.ArgumentParser(
        description=description,
        formatter_class=formatter_class
    )
    if subject:
        parser.add_argument("--subject", "-s", default="001", help="Subject ID (e.g., 001)")

    # Idk if this is quite what we want, ideally we should let this one look up what "all" means,
    # so that when we do 'subjects = args.subjects' it would just return the list of all subjects?
    if subjects:
        parser.add_argument("--subjects",
                            nargs="+", # must take one or more values
                            default=list(DATES), # DATES has all subject numbers as the key, so we can use the --subjects to default to those
                            choices=list(DATES), # validate to only allow user to input subjects that exist in params.py
                            help="Multiple subjects. Default: all listed in DATES object in params.py")

    if plot_bad_channels:
        parser.add_argument("--plot_bad_channels", default=True, help="If enabled saves plots of all channels as power spectral densities for identifying bad channels in mne report")

    if do_photodiode:
        parser.add_argument("--do_photodiode", default=True, help="If enabled determines delay between trigger and actual stimulus presentation on gabor patches.")

    if pipeline_steps:
        min_step = min(PIPELINE_STEPS)
        max_step = max(PIPELINE_STEPS)

        parser.add_argument("--start_with_step",
                            type=int,
                            default=min_step,
                            help=f"First pipeline step to run. Default: {min_step}")
        
        parser.add_argument("--stop_after_step",
                            type=int,
                            default=max_step,
                            help=f"Last pipeline step to run. Default: {max_step}")

    if decoding_space:
        parser.add_argument("--decoding_space", 
                            choices=["source", "sensor"],
                            default="source",
                            help="Decoding space, the source space is the default, otherwise input 'sensor'.")

    return parser
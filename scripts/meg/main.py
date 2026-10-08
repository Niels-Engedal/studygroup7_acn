# This script is our orchestration script where everything should theoretically be able to be run from
import sys
sys.path.append("..") # Adds the scripts/ directory to the path

# subprocess used for allowing main.py to run each script
import subprocess

# timer for how long it took each step to run
import time

from params import PIPELINE_STEPS

from utils.argparser import setup_argparser

def main():
    parser = setup_argparser(
        description="Main orchestration layer",
        subject = False, # we don't want a single subject here, those would be passed like this: python main.py --subjects 0190
        subjects = True, # we only pass "--subjects" but you can just do --subjects 0190 for only one or --subjects 0188 0189 0190 for just those three or don't include it and it takes them all
        pipeline_steps=True
        )
    args = parser.parse_args(
    )
    subjects = args.subjects


        # thus if stop_after_step == 3 it runs 01, 02 and 03, but not 04
    start_with_step = args.start_with_step
    stop_after_step = args.stop_after_step

    if start_with_step > stop_after_step:
        parser.error(
            "--start_with_step cannot be greater than --stop_after_step"
        )

    
    for subject in subjects:
        for step in range(start_with_step, stop_after_step+1):
            start_time = time.time()
            print()  # new line
            print("=========================================================================")
            print(f"[main.py]: ({subject}) - Running step: {step} - {PIPELINE_STEPS[step]}\n")
            print("=========================================================================")
            print() # new line

            # subprocess
            # since it's run from the same dir it is literally just the name of the file.
            # we might want to have some different handling if we ever run scripts outside the "scripts/MEG/" directory

            subprocess.run(
                [sys.executable, # makes it run with the same python interpreter as main is running = good for virtual envs
                f"{PIPELINE_STEPS[step]}",
                "--subject", # split into two as that's how argument parsing works with subprocess
                f"{subject}"], # #2 here + we only think about the --subject argument as all the others will be defaults from params.py
                check=True) # makes the subprocess stop if something fails instead of just ignoring it
            
            # when finished get the end time
            end_time = time.time()
            duration = end_time - start_time

            # converting to easily readable timeformat
            hours, rest = divmod(duration, 3600)
            minutes, seconds = divmod(rest, 60)

            print() # new line
            print("=========================================================================")
            print(f"[main.py]: ({subject}) - Finished running step: {step} - {PIPELINE_STEPS[step]}")
            print(f"[main.py]: in {(hours)} Hours, {minutes} Minutes and {seconds:.2f} Seconds.")
            print("=========================================================================")
            print()  # new line
    return

if __name__ == "__main__":
    main()

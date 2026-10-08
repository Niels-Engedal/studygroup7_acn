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
        description="Epoch the data",
        subject=True,
        # subjects = True, # enable this when we get to multi subjects
        pipeline_steps=True
        )
    args = parser.parse_args(
    )
    subject = args.subject
    #subjects = args.subjects

    # Then I think we should make argparser have a "start_with_step" parameter, which main will use to call the shots?
        # like: 
        # if start_with_step == 1 it runs 01_anatomy
        # and then it should stop at 'stopAfterStep'
        # thus if stop_after_step == 3 it runs 01, 02 and 03, but not 04
    start_with_step = args.start_with_step
    stop_after_step = args.stop_after_step # is by default 0, so how do we make it run all steps?

    if start_with_step > stop_after_step:
        parser.error(
            "--start_with_step cannot be greater than --stop_after_step"
        )

    for step in range(start_with_step, stop_after_step+1):
        start_time = time.time()
        print(f"[main.py]: Running step: {step} - {PIPELINE_STEPS[step]}\n")
        

        # subprocess
            # since it's run from the same dir it is literally just the name of the file right?
        subprocess.run(["python", f"{PIPELINE_STEPS[step]}"])
        end_time = time.time()
        duration = end_time - start_time
        # converting to easily readable timeformat
        hours, rest = divmod(duration, 3600)
        minutes, seconds = divmod(rest, 60)
        print(f"[main.py]: Finished running step: {step} - {PIPELINE_STEPS[step]}")
        print(f"[main.py]: in {(hours)} Hours, {minutes} Minutes and {seconds:.2f} Seconds.")

    return

if __name__ == "__main__":
    main()

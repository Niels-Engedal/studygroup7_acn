# This script is our orchestration script where everything should theoretically be able to be run from
import sys
sys.path.append("..") # Adds the scripts/ directory to the path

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
        print(f"Step is {step}: {PIPELINE_STEPS[step]}")


    return

if __name__ == "__main__":
    main()

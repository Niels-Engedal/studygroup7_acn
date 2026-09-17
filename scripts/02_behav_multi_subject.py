from params import fnames, DATES
from utils.fnames import FileNames
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
from pathlib import Path


if __name__ == "__main__":
    #TODO: We have to look into "utils/argparser.py" and see how we want to do multiple subject CLI-arguments
    parser = setup_argparser(description="Apply cleaning to multiple subject behavioral data", subject=True)
    args = parser.parse_args()
    subject = args.subject
    print("[STEP 02] - Running Behavioral Analysis of Multiple Subjects")
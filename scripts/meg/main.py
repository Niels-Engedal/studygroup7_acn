# This script is our orchestration script where everything should theoretically be able to be run from
import sys
sys.path.append("..") # Adds the scripts/ directory to the path

from utils.argparser import setup_argparser

def main():
    parser = setup_argparser(description="Epoch the data", subject=True)
    args = parser.parse_args()
    subject = args.subject

    

    return

if __name__ == "__main__":
    main()

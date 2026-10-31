
import sys
sys.path.append("..")  # Adds the scripts/ directory to the path

import argparse
import logging
from pathlib import Path

import mne
import pandas as pd

from params import fnames, EPOCHS_TMIN, EPOCHS_TMAX, BASELINE, DOWNSAMPLE_RATE
from utils.fnames import FileNames

logger = logging.getLogger(__name__)

# Loading metadata from epochs
def load_sensor_metadata(subject: str) -> pd.DataFrame:
    epochs_path = Path(
        fnames.epochs(
            subject=subject,
            EPOCHS_TMIN=EPOCHS_TMIN,
            EPOCHS_TMAX=EPOCHS_TMAX,
            BASELINE=BASELINE,
            DOWNSAMPLE_RATE=DOWNSAMPLE_RATE,
        )
    )

    # Load epochs
    epochs = mne.read_epochs(epochs_path, preload=False, verbose=False)

    # Load metadata
    metadata = epochs.metadata.reset_index(drop=True).copy()
    metadata["epoch_idx"] = range(len(metadata))
    metadata["subject"] = str(subject)
    return metadata


def main(subjects: list[str], out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)

    array = []
    for subject in subjects:
        try:
            metadata = load_sensor_metadata(subject)
        except (FileNotFoundError, ValueError) as err:
            logger.warning("Skipping subject %s: %s", subject, err)
            continue

        behav_directory = Path(fnames.behav_results_per_subject(subject=subject))
        behav_directory.mkdir(parents=True, exist_ok=True)
        metadata.to_csv(behav_directory / f"metadata_{subject}.csv", index=False)
        array.append(metadata)


    all_metadata = pd.concat(array, ignore_index=True)
    all_metadata.to_csv(out_dir / "metadata_all.csv", index=False)
    logger.info("Saved combined metadata: %d trials, %d subjects",
                len(all_metadata), all_metadata["subject"].nunique())
    return all_metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+", required=True,
                        help="Subject IDs, e.g. 01 02 03")
    parser.add_argument("--out-dir", type=Path, default=Path(fnames.behav_results),
                        help="Where to write the metadata CSVs")
    args = parser.parse_args()

    main(args.subjects, args.out_dir)
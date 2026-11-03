import sys
sys.path.append("..")  # Same import layout as 05/06/07.

import argparse
import gc
import pickle as pkl
from pathlib import Path

import mne
import numpy as np

from params import (
    fnames,
    SUBJECT_TO,
    TIME_WINDOWS,
    PAS_COMPARISONS,
    SOURCE_PLOT_COMPARISON,
    SOURCE_PLOT_WINDOWS,
    SOURCE_PLOT_SURFACE,
    SOURCE_PLOT_HEMI,
    SOURCE_PLOT_VIEWS,
    SOURCE_PLOT_SIZE,
)
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report


def load_source_trials(subject):
    """Load morph-aligned single-trial surface STCs and PAS metadata."""
    stcs_path = fnames.stcs(subject=subject)
    with open(stcs_path, "rb") as f:
        source_data = pkl.load(f)

    stcs = source_data["stcs"]
    metadata = source_data["metadata"].reset_index(drop=True)
    del source_data

    if not stcs or len(stcs) != len(metadata):
        raise ValueError("Empty STCs or STC / metadata row-count mismatch")

    first = stcs[0]
    if not isinstance(first, mne.SourceEstimate):
        raise TypeError("Expected surface SourceEstimate objects from 06_stcs.py")
    if first.subject is not None and first.subject != SUBJECT_TO:
        raise ValueError(
            f"STCs belong to {first.subject!r}, not SUBJECT_TO={SUBJECT_TO!r}; "
            "verify the morph destination"
        )

    # Surface plot assumes the same cortex and time coordinates on every trial.
    for i, stc in enumerate(stcs[1:], start=1):
        if (
            not isinstance(stc, mne.SourceEstimate)
            or not np.array_equal(stc.vertices[0], first.vertices[0])
            or not np.array_equal(stc.vertices[1], first.vertices[1])
            or not np.allclose(stc.times, first.times)
        ):
            raise ValueError(f"STC {i} has different type, vertices, or times")

    # 06_stcs.py already applies this filter, but we keep it here as a safeguard.
    mask = (
        metadata["epoch_type"].eq("target")
        & metadata["correct"].eq(True)
    ).to_numpy()
    indices = np.flatnonzero(mask)
    if not indices.size:
        raise ValueError("No correctly answered target trials found")

    pas = metadata["subjective_response"].to_numpy()
    return stcs, pas, indices


def mean_source_estimate(stcs, indices):
    """Mean *signed* single-trial source amplitudes for given trials."""
    if not len(indices):
        raise ValueError("Cannot average an empty PAS condition")
    average = stcs[int(indices[0])].copy()
    average.data[:] = 0.0
    for idx in indices:
        average.data[:] += stcs[int(idx)].data
    average.data[:] /= len(indices)
    return average


def window_average(stc, start, stop):
    """Mean across the samples within one predefined analysis window."""
    if start < stc.times[0] or stop > stc.times[-1] or start >= stop:
        raise ValueError(
            f"Window ({start}, {stop}) outside STC times "
            f"({stc.times[0]}, {stc.times[-1]})"
        )
    return stc.copy().crop(tmin=start, tmax=stop).mean()


def signed_clim(stcs):
    """Symmetric, common visualization limits for signed source estimates."""
    peak = max(float(np.max(np.abs(stc.data))) for stc in stcs)
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Source data are nonfinite or all zero")
    return {"kind": "value", "pos_lims": [0.25 * peak, 0.60 * peak, peak]}


def plot_surface(stc, title, destination, clim):
    """Render a static surface plot and save a PNG for the MNE report."""
    brain = stc.plot(
        subject=SUBJECT_TO,
        subjects_dir=fnames.freesurfer,
        surface=SOURCE_PLOT_SURFACE,
        hemi="lh",
        views="lat",
        backend="matplotlib", # have to use on UCloud apparently and call it like this: MPLBACKEND=Agg python 09_plots.py --subject 0190
        time_viewer=False,
        clim=clim,
        title=title,
    )
    try:
        if hasattr(brain, "save_image"):
            # PyVista-backed MNE Brain (preferred for cortical screenshots).
            brain.save_image(str(destination))
        else:
            # MNE's Matplotlib fallback returns a Figure instead of a Brain.
            brain.savefig(destination, dpi=180, bbox_inches="tight")
    finally:
        if hasattr(brain, "close"):
            brain.close()
        else:
            import matplotlib.pyplot as plt
            plt.close(brain)


def main():
    parser = setup_argparser(
        description="Plot cortical source activity from already-morphed STCs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        subject=True,
    )
    parser.add_argument(
        "--comparison", choices=list(PAS_COMPARISONS),
        default=SOURCE_PLOT_COMPARISON,
        help="PAS comparison to plot (default from params.py)",
    )
    parser.add_argument(
        "--windows", nargs="+", choices=list(TIME_WINDOWS),
        default=None,
        help="Time windows (default SOURCE_PLOT_WINDOWS in params.py)",
    )
    args = parser.parse_args()

    windows = args.windows if args.windows is not None else SOURCE_PLOT_WINDOWS
    if not windows:
        raise ValueError("Select at least one plotting window")
    pas_low, pas_high = PAS_COMPARISONS[args.comparison]
    if len((pas_low, pas_high)) != 2:
        raise ValueError("Plotting requires a binary PAS comparison")

    output_dir = Path(fnames.source_plots_dir(subject=args.subject))
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = fnames.source_plots_report(subject=args.subject)
    report = setup_report(
        report_path,
        title=f"Source Activity | Subject {args.subject} | {args.comparison}",
    )

    stcs, pas_scores, selected = load_source_trials(args.subject)
    idx_low = selected[pas_scores[selected] == pas_low]
    idx_high = selected[pas_scores[selected] == pas_high]
    if not len(idx_low) or not len(idx_high):
        raise ValueError(
            f"Not enough trials for {args.comparison}: "
            f"PAS {pas_low} n={len(idx_low)}, PAS {pas_high} n={len(idx_high)}"
        )

    # Use all available trials rather than downsampling evoked response maps.
    # Balancing belongs to CV decoding; these are descriptive condition means.
    print(f"Subject {args.subject}: PAS {pas_low} n={len(idx_low)}; "
          f"PAS {pas_high} n={len(idx_high)}")
    mean_low = mean_source_estimate(stcs, idx_low)
    mean_high = mean_source_estimate(stcs, idx_high)
    del stcs
    gc.collect()

    slug = args.comparison.lower().replace(" ", "_")
    for window_name in windows:
        start, stop = TIME_WINDOWS[window_name]
        low = window_average(mean_low, start, stop)
        high = window_average(mean_high, start, stop)
        difference = high - low

        # Comparable PAS activation maps; difference separately scaled to its
        # own peak because it is typically much weaker than either condition.
        pas_clim = signed_clim([low, high])
        diff_clim = signed_clim([difference])

        maps = [
            (f"PAS {pas_low} (n={len(idx_low)})", low, pas_clim, f"pas{pas_low}"),
            (f"PAS {pas_high} (n={len(idx_high)})", high, pas_clim, f"pas{pas_high}"),
            (f"PAS {pas_high} minus PAS {pas_low}", difference, diff_clim, "difference"),
        ]

        for label, stc, clim, suffix in maps:
            title = f"{args.subject} | {label} | {window_name} ({start:.3f}-{stop:.3f} s)"
            png_path = output_dir / f"{args.subject}_{slug}_{window_name}_{suffix}.png"
            plot_surface(stc, title, png_path, clim)
            report.add_image(
                png_path,
                title=title,
                caption=(
                    "Signed trial-averaged surface source estimate, averaged "
                    "over the stated time window. Descriptive visualization "
                    "only; not a statistical significance map."
                ),
                tags=("source", "surface", window_name.lower()),
                replace=True,
            )
            print(f"Saved {png_path}")

    save_report(report, report_path)
    print(f"Saved MNE report: {report_path}")


if __name__ == "__main__":
    main()

import mne
from pathlib import Path

import sys 
sys.path.append("..")

from params import SRC_SPACING, VOL_SPACING, SUBJECT_TO, fnames, SINGLE_LAYER_BEM, USE_VOLUME_SOURCES
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report

if __name__ == "__main__":
    parser = setup_argparser(description="Set up BEM and source spaces for a given subject", subject=True)
    args = parser.parse_args()
    subject = args.subject

    # ------------------------------------------------------------------
    # Make directories
    # ------------------------------------------------------------------
    meg_results_per_subject_path = fnames.meg_results_per_subject(subject=subject)
    meg_results_per_subject_path.mkdir(parents = True, exist_ok=True)

    # ------------------------------------------------------------------
    # Create anatomy report
    # ------------------------------------------------------------------
    report_path = fnames.anatomy_report(subject=subject)
    report = setup_report(report_path, title=f"Anatomy Report | {subject}")
    
    # ------------------------------------------------------------------
    # Setup boundary element model (BEM)
    # ------------------------------------------------------------------
    bem_file = fnames.bem_model(subject=subject)
    bem_sol_file = fnames.bem_sol(subject=subject)
    
    if SINGLE_LAYER_BEM == True:
        model = mne.make_bem_model(subject, subjects_dir=fnames.freesurfer, conductivity=(0.3,))
    elif SINGLE_LAYER_BEM == False:
        try:
            model = mne.make_bem_model(subject, subjects_dir=fnames.freesurfer)
        except(RuntimeError):
            model = mne.make_bem_model(subject, subjects_dir=fnames.freesurfer, conductivity=(0.3,))
    else:
        print("SINGLE_LAYER_BEM is not imported from or specified properly in params.py")

    bem_file.parent.mkdir(parents=True, exist_ok=True)

    mne.write_bem_surfaces(bem_file, model, overwrite=True)

    bem_sol = mne.make_bem_solution(model, verbose=None)
    mne.write_bem_solution(bem_sol_file, bem_sol, overwrite=True, verbose=None)

    report.add_bem(subject=subject, title="BEM surfaces", subjects_dir=fnames.freesurfer, replace=True)

    # ------------------------------------------------------------------
    # Set up source space
    # ------------------------------------------------------------------
    
    # surface
    src_surf_path = fnames.src_surface(subject=subject, surf_spacing=SRC_SPACING)
    src_surf = mne.setup_source_space(subject, spacing=SRC_SPACING, subjects_dir=fnames.freesurfer, n_jobs=-1)
    mne.write_source_spaces(src_surf_path, src_surf, overwrite=True)

    if USE_VOLUME_SOURCES == True:
        # volume source space
        src_vol_path = fnames.src_volume(subject=subject, vol_spacing=VOL_SPACING)
        src_vol = mne.setup_volume_source_space(subject, subjects_dir=fnames.freesurfer, pos=VOL_SPACING, bem=bem_sol)
        mne.write_source_spaces(src_vol_path, src_vol, overwrite=True)

        # combined surface and volume source space 
        src_combined_path = fnames.src_combined(subject=subject, surf_spacing=SRC_SPACING, vol_spacing=VOL_SPACING)
        src_combined = src_surf + src_vol
        mne.write_source_spaces(src_combined_path, src_combined, overwrite=True)

    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------
    save_report(report, report_path)

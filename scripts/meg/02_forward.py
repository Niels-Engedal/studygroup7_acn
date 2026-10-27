"""
"""
import sys 
sys.path.append("..")

import mne
from params import fnames, SRC_SPACING, VOL_SPACING, DATES, FWD_MINDIST, SUBJECT_TO, USE_VOLUME_SOURCES
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report

import mne
import matplotlib.pyplot as plt
import numpy as np
from mne.transforms import apply_trans, _ensure_trans


def plot_3d_surface_alignment(info, bem_file, trans, surfaces=["brain","head"], save_path=None):
    """
    Save a 3D matplotlib plot of sensors and head surfaces.
    """
    # Load BEM surfaces
    surf = mne.read_bem_surfaces(bem_file)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), subplot_kw={'projection': '3d'})
    axes = axes.flatten()

    # change the perspective to better visualize the alignment for each of the three views
    axes[0].view_init(elev=20, azim=30) 
    axes[1].view_init(elev=20, azim=120)
    axes[2].view_init(elev=20, azim=210)

    # set equal aspect ratio for all axes
    for ax in axes:
        ax.set_box_aspect([1,1,1])


    # Plot surfaces
    surface_descriptions = {"brain": 1, "skull": 2, "head": 4}
    surface_descriptions_to_plot = {desc: id for desc, id in surface_descriptions.items() if desc in surfaces}

    for s in surf:
        if s['id'] not in surface_descriptions_to_plot.values():
            continue

        verts = s['rr'] 
        for ax in axes:
            ax.scatter(verts[:,0], verts[:,1], verts[:,2],
                        s=1, alpha=0.5, label=f"{[k for k,v in surface_descriptions_to_plot.items() if v == s['id']][0]} surface")


    # Plot MEG sensors
    meg_picks = mne.pick_types(info, meg=True, eeg=False)
    sensor_coords = np.array([info['chs'][i]['loc'][:3] for i in meg_picks])

    head_mri_t = _ensure_trans(trans, 'head', 'mri')
    sensor_coords_mri = apply_trans(info['dev_head_t'], sensor_coords)
    sensor_coords_mri = apply_trans(head_mri_t, sensor_coords_mri)
    for ax in axes:
        ax.scatter(sensor_coords_mri[:,0], sensor_coords_mri[:,1], sensor_coords_mri[:,2],
               c='forestgreen', s=15, label='MEG sensors')

    for ax in axes:
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        if ax == axes[-1]:
            ax.legend()

    fig.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150)

    return fig


if __name__ == "__main__":
    parser = setup_argparser(description="Set up forward models for a given subject.", subject=True)
    args = parser.parse_args()
    subject = args.subject
    
    date = DATES.get(subject, None)
    if date is None:
        raise ValueError(f"No recording date defined for {subject}. Make sure to add it to the DATES dictionary in the params.py file")

    # ------------------------------------------------------------------
    # Create directories
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Create anatomy report
    # ------------------------------------------------------------------
    report_path = fnames.anatomy_report(subject=subject)
    report = setup_report(report_path, title=f"Anatomy Report | {subject}")
    
    # ------------------------------------------------------------------
    # Read bem solution, head to mri transformation and raw.info to get device information 
    # ------------------------------------------------------------------
    bem_sol = mne.read_bem_solution(fnames.bem_sol(subject=subject))
    trans = mne.read_trans(fnames.head_mri_t(subject=subject))
    info = mne.io.read_info(fnames.sub_raw(subject=subject, date=date))

    # ------------------------------------------------------------------
    # Plot alignment
    # ------------------------------------------------------------------
    fig = plot_3d_surface_alignment(info, fnames.bem_sol(subject=subject), trans, surfaces=["brain","head"])
    report.add_figure(fig, title="3D surface alignment", caption="Alignment of MEG sensors with surfaces.", section="Anatomy", replace=True)

    paths_src = [fnames.src_surface(subject=subject, surf_spacing=SRC_SPACING)]
    paths_subject_to = [fnames.src_surface(subject=SUBJECT_TO, surf_spacing=SRC_SPACING)]
    if USE_VOLUME_SOURCES:
        paths_src.extend([
            fnames.src_volume(subject=subject, vol_spacing=VOL_SPACING), 
            fnames.src_combined(subject=subject, surf_spacing=SRC_SPACING, vol_spacing=VOL_SPACING)
        ])
        paths_subject_to.extend([
            fnames.src_volume(subject=SUBJECT_TO, vol_spacing=VOL_SPACING), 
            fnames.src_combined(subject=SUBJECT_TO, surf_spacing=SRC_SPACING, vol_spacing=VOL_SPACING)
        ])
    
    # ------------------------------------------------------------------
    # Computing forward(s) and morph(s) to fsaverage
    # ------------------------------------------------------------------

    for src_path, src_to_path in zip(paths_src, paths_subject_to):
        src_info = src_path.name.replace("-src.fif", "")
        src_info = src_info.replace(f"{subject}_", "")

        src = mne.read_source_spaces(src_path)
        
        # computing forward solution
        forward_surface = mne.make_forward_solution(
            info, trans=trans,
            src=src, bem=bem_sol, meg=True, eeg=False, 
            mindist=FWD_MINDIST, n_jobs=-1, 
            )
        
        fwd_path = fnames.forward_model(subject=subject, src_info=src_info)
        print("[02_forward]: BEFORE write_forward_solution")
        mne.write_forward_solution(fwd_path, forward_surface, overwrite=True)
        print("[02_forward]: AFTERwrite_forward_solution")
        report.add_forward(forward_surface, title=f"Forward solution for {src_info} source space", section="Forward modeling", replace=True)

        # compute morphs
        if subject != SUBJECT_TO:
            print(f"[02_forward]: src_to_path: {src_to_path}")
            src_to = mne.read_source_spaces(src_to_path)
            morph = mne.compute_source_morph(
                forward_surface['src'],
                subject_from=subject,
                subject_to=SUBJECT_TO,
                src_to=src_to,
                subjects_dir=fnames.freesurfer,
                verbose=False,
            )
            morph_path = fnames.morph(subject=subject, src_info=src_info, subject_to=SUBJECT_TO)
            print("[02_forward]: BEFORE morph.save")
            morph.save(morph_path, overwrite=True)
            print("[02_forward]: AFTER morph.save")
        
    save_report(report, report_path)
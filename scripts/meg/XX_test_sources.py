import sys
sys.path.append("..")

import mne
import pickle

from params import fnames, SUBJECT_TO, FEATURE_SOURCES, APARC_LOBES


# =======================================
# SETUP
# =======================================

subject = "0190"

stcs_path = fnames.stcs(subject=subject)
subjects_dir = fnames.freesurfer


# =======================================
# LOAD SOURCE TIME COURSES
# =======================================

with open(stcs_path, "rb") as f:
    source_data = pickle.load(f)

# Our updated 06_stcs.py saves STCs alongside metadata
stcs = source_data["stcs"]

# We only need one STC to test the anatomical selections
stc = stcs[0]

print(f"\nSubject: {subject}")
print(f"Morphed to: {stc.subject}")
print(f"All sources: {stc.data.shape}")


# =======================================
# LOAD FREESURFER LABELS
# =======================================

labels = mne.read_labels_from_annot(
    subject=SUBJECT_TO,
    subjects_dir=subjects_dir,
    parc="aparc",
    hemi="both"
)

print(f"\nLoaded {len(labels)} anatomical labels")


# =======================================
# TEST EACH SOURCE REGION
# =======================================

for region, enabled in FEATURE_SOURCES.items():

    if not enabled:
        continue

    print(f"\n--- {region.upper()} ---")

    if region == "all":
        stc_region = stc

    else:
        # Find anatomical labels belonging to this lobe
        selected_labels = []

        for label in labels:

            # Example: "superiorfrontal-lh" -> "superiorfrontal"
            parcel_name = label.name.rsplit("-", 1)[0]

            if parcel_name in APARC_LOBES[region]:
                selected_labels.append(label)

        # Check that every parcel exists in both hemispheres
        expected = 2 * len(APARC_LOBES[region])

        if len(selected_labels) != expected:
            raise ValueError(
                f"{region}: Expected {expected} labels, "
                f"found {len(selected_labels)}"
            )

        print("Selected labels:")
        for label in selected_labels:
            print(f"  {label.name}")

        # Combine all selected anatomical labels
        combined_label = selected_labels[0]

        for label in selected_labels[1:]:
            combined_label = combined_label + label

        # Restrict STC to this combined anatomical region
        stc_region = stc.in_label(combined_label)

    print(f"Source data shape: {stc_region.data.shape}")
    print(f"Number of vertices: {stc_region.data.shape[0]}")
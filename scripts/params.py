import numpy as np
from pathlib import Path
from utils.fnames import FileNames
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

# ------------------------------------------------------------------
# PREPROCESSING PARAMETERS
# ------------------------------------------------------------------

## list of bad channels for each subject
BAD_CHANNELS = {
    "0190": ["MEG0922"],
    "0188": ["MEG0541", "MEG0922"],
    "0189": ["MEG2132", "MEG2142"],
    "0195": ["MEG0722"],
}

DATES = {
    "0190": "20260909_000000",
    "0188": "20260908_000000",
    "0189": "20260908_000000",
    "0191": "20260909_000000",
    "0192": "20260909_000000",
    "0193": "20260910_000000",
    "0194": "20260910_000000",
    "0195": "20260910_000000",
}

# Forward modelling
FWD_MINDIST = 5.0 
# Default mindist and best practice for ico=4
# https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2018.00530/full
# https://mne.tools/mne-biomag-group-demo

## Filtering
L_FREQ = 0.05 # Lau has his at 0.5 Hz
H_FREQ = 40 # Lau has his at 15, we have 40 to reduce temporal smearing as we look at narrower time windows.
# https://www.sciencedirect.com/science/article/pii/S0165027014002866?via=ihub

# Justifycation for filter choices high pass filter choice:
# https://www.sciencedirect.com/science/article/pii/S0165027021000157


ICA_L_FREQ = 1 # https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2018.00530/full
FILT_METHOD = "fir" 
# https://www.sciencedirect.com/science/article/pii/S0165027014002866?via=ihub
# https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2018.00530/full

## Epoching
EPOCHS_TMIN = -0.2
EPOCHS_TMAX = 0.7
BASELINE = None 
# Justification: https://www.sciencedirect.com/science/article/pii/S0165027021000157
# Baseline before: (None, 0) # from tmin to time of stimulation
# Baseline now: no baseline correction as it is slightly redundant and can be harmfull with high-pass filter, 
# temporal distotion and works best close to the baseline:
# "Such a selective benefit can be particularly problematic in paradigms such as the attentional blink paradigms,
# when comparing conditions in which different amounts of time have elapsed since baseline correction"
# Additionally in consciousness research pre-stimulus can sometime predict conscioussness, when baseline correcting 
# the degree of this subtraction can therefore become a signal in later windows used for decoding!
# Again from this: https://www.sciencedirect.com/science/article/pii/S0165027021000157
# Corroborated by this: https://pubmed.ncbi.nlm.nih.gov/19535598/

DOWNSAMPLE_RATE = 100 # less timepoint features and more is not necessary with low-pass of 40 hz, minumum 80 with filterbuffer to 100
EVENTS_MIN_DURATION = 0.002 # TODO find justifciation

EVENT_IDS = {
    'stimulus_0':          1,
    'stimulus_1':          3,
    'mask':                4,
    'response_stimulus_0': 6,
    'response_stimulus_1': 8,
    'response_PAS_1':      10,
    'response_PAS_2':      12,
    'response_PAS_3':      14,
    'response_PAS_4':      16,
    'response_auto':       32,
    'response_PAS_auto':   64
}

# ICA
ICA_METHOD = "picard" # newer, faster, more stable algorithm https://arxiv.org/abs/1706.08171
RANDOM_STATE = 42
ICA_DECIM = 10 
MAX_ICA_ITER = 10000

# ------------------------------------------------------------------
# SOURCE MODELLING
# ------------------------------------------------------------------
SINGLE_LAYER_BEM = True
USE_VOLUME_SOURCES = False 

SRC_SPACING = "oct6"
VOL_SPACING = 10
SUBJECT_TO = "fsaverage" 

# Apply to froward model depending on the type of source reconstruction
src_info = {
    'surface':  f"surface-spacing-{SRC_SPACING}",
    'volume':   f"volume-spacing-{VOL_SPACING}mm",
    'combined': f"combined-surface-spacing-{SRC_SPACING}-volume-spacing-{VOL_SPACING}mm"
}

# ------------------------------------------------------------------
# SOURCE ACTIVITY PLOTS (08_source_plots.py)
# ------------------------------------------------------------------
SOURCE_PLOT_COMPARISON = "PAS 1 vs 4"
SOURCE_PLOT_WINDOWS = ("VAN_early", "LP_full")  # Keys in TIME_WINDOWS
SOURCE_PLOT_SURFACE = "inflated"
SOURCE_PLOT_HEMI = "split"
SOURCE_PLOT_VIEWS = "lat"
SOURCE_PLOT_SIZE = 900

# ------------------------------------------------------------------
# MNE
# ------------------------------------------------------------------
MINIMUM_NORM_METHOD = "sLORETA" # Changed from MNE, as sLORETA minimized depth bias 
                                # https://link-springer-com.kb-au.idm.oclc.org/book/10.1007/978-3-540-79370-0

LAMBDA2_SNR = 1 # SNR ratio for regularization on noisy single trials (epochs) 
                # was 9 before, which is common for averaged evoked responses
                # https://mne.tools/stable/generated/mne.minimum_norm.apply_inverse_epochs.html#mne.minimum_norm.apply_inverse_epochs

# ------------------------------------------------------------------
# DECODING
# ------------------------------------------------------------------
DECODING_N_JOBS = 5 # configures parallelization
DECODING_N_JOBS_INNER = 3 # careful as this becomes multiplied by DECODING_N_JOBS as each worker spawns this number!
DECODING_VERBOSE = 1 # 0 = off, 1 = on

# Controls where
FEATURE_SOURCES = {
    "all": False,
    "frontal": True,
    "parietal": False,
    "occipital": True,
    "temporal": False,
    "occipital_temporal": True,
}

# Define what parcellations are part of which lobe, this is done according to Freesurfers documentation:
# https://surfer.nmr.mgh.harvard.edu/fswiki/CorticalParcellation
APARC_LOBES = {
    "frontal": [
        "superiorfrontal",
        "rostralmiddlefrontal",
        "caudalmiddlefrontal",
        "parsopercularis",
        "parstriangularis",
        "parsorbitalis",
        "lateralorbitofrontal",
        "medialorbitofrontal",
        "precentral",
        "paracentral",
        "frontalpole",
    ],

    "parietal": [
        "superiorparietal",
        "inferiorparietal",
        "supramarginal",
        "postcentral",
        "precuneus",
    ],

    "occipital": [
        "lateraloccipital",
        "lingual",
        "cuneus",
        "pericalcarine",
    ],

    "temporal": [
        "superiortemporal",
        "middletemporal",
        "inferiortemporal",
        "bankssts",
        "fusiform",
        "transversetemporal",
        "entorhinal",
        "temporalpole",
        "parahippocampal",
    ],
}

# adds a combined occipital + temporal region
APARC_LOBES["occipital_temporal"] = list(
    dict.fromkeys(
        APARC_LOBES["occipital"] + APARC_LOBES["temporal"]
    )
)

PAS_COMPARISONS = {
    "PAS 1 vs 2": (1, 2),
    "PAS 2 vs 3": (2, 3),
    "PAS 3 vs 4": (3, 4),
    "PAS 1 vs 4": (1, 4),
    #"ALL PAS": (1, 2, 3, 4), # four class 
}

TIME_WINDOWS = {
    "VAN_full": (0.100, 0.300), # (0.132, 0.320) in LAU's paper
    "VAN_early": (0.100, 0.200),
    "VAN_late": (0.200, 0.300), 
    "LP_full": (0.300, 0.500), # (0.324, 0.512) in LAU's paper
}

# If you add more it needs to be updated in 07_decoding.py to know what to do
FEATURE_REPRESENTATIONS = {
    "full": True,
    "mean": False,
}


MODEL_VARIANTS = ["Optimized Logistic Regression"]
 #("Fixed Logistic Regression", "Optimized Logistic Regression", "Optimized Linear SVC")

# LAU uses L1-regularization = sparse weighting
CLASSIFIERS = {
    "Logistic Regression": LogisticRegression(
        l1_ratio=1,
        solver="liblinear", # 'saga' if multiclass e.g. ALL PAS: (1, 2, 3, 4)
        C=1.0,
        max_iter=20000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),

#    "Linear SVC": LinearSVC(
#        penalty='l1',
#        dual=False,
#        max_iter=20000,
#        C=1.0,
#        class_weight="balanced",
#        random_state=RANDOM_STATE,
#    ),

    #"RBF SVM": SVC(
    #    kernel="rbf",
    #    C=1.0,
    #    gamma="scale",
    #    class_weight="balanced",
    #    random_state=RANDOM_STATE,
    #),
}

C_GRID = np.logspace(-4, 4, 5).tolist()
N_CV = 5
N_INNER_CV = 3
DECODING_PCA_N_COMPONENTS = 0.95
CV_SCORING_METHOD = "balanced_accuracy" 

# Options:
# "class_weighting" - Keep all trials, use class_weight="balanced"
# "downsampling"   - Randomly reduce classes to equal trial counts (This is what Lau does)
BALANCE_METHOD = "downsampling" #"class_weighting" TODO justify using Andersen2016


# ------------------------------------------------------------------
# GROUP-LEVEL STATS
# ------------------------------------------------------------------



# ------------------------------------------------------------------
# PATHS
# ------------------------------------------------------------------
# determining the user to find a nice place to save derivatives 
p = Path(__file__)

fnames = FileNames()
fnames.add('root', '/work')

# -------------------------- START OF DATA IN! ---------------------------
fnames.add('raw', '{root}/raw')
fnames.add('sub_raw', '{raw}/{subject}/{date}/workshop_2026_raw.fif')

# behavioral data
# based on the previously defined 'root' we can now define the raw and subjects_dir
fnames.add('behav', '{root}/behav')
# predefine path to raw file of one subject with placeholders for subject name and date!
fnames.add('sub_behav', '{behav}/{subject}_experiment_data.csv')

fnames.add('freesurfer','{root}/freesurfer') #subject_dir in Lauras code
fnames.add('sub_freesurfer', '{freesurfer}/{subject}')

# Trans
fnames.add('head_mri_t', '{freesurfer}/trans/{subject}_head_mri-trans.fif')

# --------------------------- END OF DATA IN ----------------------------

# --------------------------- START OF SUBJECT INFO ---------------------
fnames.add('subject_info', '{meg_results_per_subject}/{subject}_info.csv')
# age, handedness and sex

# --------------------------- END OF SUBJECT INFO -----------------------


# --------------------------- START OF SOURCE MODELLING -----------------
fnames.add('fwd', '{group7_root}/fwd')
fnames.add('fwd_sub', '{fwd}/{subject}')
fnames.add('morph', '{fwd_sub}/{subject}_{src_info}_to_{subject_to}-morph.h5')

# bem
fnames.add('bem_model', '{fwd_sub}/{subject}_bem.fif')
fnames.add('bem_sol', '{fwd_sub}/{subject}_bem_solution.fif')

fnames.add('src_surface', '{fwd_sub}/{subject}_surface-spacing-{surf_spacing}-src.fif')
fnames.add('src_volume', '{fwd_sub}/{subject}_volume-spacing-{vol_spacing}mm-src.fif')
fnames.add('src_combined', '{fwd_sub}/{subject}_combined-surface-spacing-{surf_spacing}-volume-spacing-{vol_spacing}mm-src.fif')

# --------------------------- END OF SOURCE MODELLING -------------------

# --------------------------- START OF FORWARD MODELLING ----------------
fnames.add('forward_model', '{fwd_sub}/{subject}_{src_info}-fwd.fif')
# --------------------------- END OF FORWARD MODELLING ------------------

# --------------------------- START OF SOURCE TIME COUSE ----------------
fnames.add('stcs','{meg_results_per_subject}/{subject}_stcs.pkl')
fnames.add('source_plots_dir', '{meg_results_per_subject}/source_plots')
# --------------------------- END OF SOURCE TIME COURSE -----------------


# --------------------------- START REPO ---------------------------
uCloud_user = next(
    part for part in p.parts
    if "#" in part and part.split("#")[1].isdigit()
)

fnames.add('ucloud_memberfiles', '{root}'+f'/{uCloud_user}')
fnames.add("repo_root", '{ucloud_memberfiles}/studygroup7_acn')
fnames.add("scripts_root",'{repo_root}/scripts')
fnames.add("behav_scripts", '{scripts_root}/behav')
fnames.add("meg_scripts", '{scripts_root}/meg')
# --------------------------- END REPO ---------------------------


# --------------------------- START OF RESULTS ---------------------------
fnames.add("group7_root","{root}/group7")
fnames.add("results", "{group7_root}/results")

fnames.add("behav_results", "{results}/behav_results")
fnames.add("behav_results_per_subject", "{behav_results}/{subject}")

fnames.add("meg_results", "{results}/meg_results")
fnames.add("stats_results", "{results}/{decoding_space}_stats")
fnames.add("meg_results_per_subject", "{meg_results}/{subject}")

# Cleaned data
fnames.add('sub_behav_result_clean', '{behav_results_per_subject}/{subject}_clean.csv')
fnames.add('sub_filtered', '{meg_results_per_subject}/{subject}_filtered_{l_freq}_{h_freq}_{method}.fif')
fnames.add('sub_ica', '{meg_results_per_subject}/{subject}_ica_{l_freq}_{h_freq}_{method}.fif')
fnames.add('sub_filtered_ica', '{meg_results_per_subject}/{subject}_filtered_ica_{l_freq}_{h_freq}_{method}.fif')
fnames.add('epochs', '{meg_results_per_subject}/{subject}_EPOCHS_{EPOCHS_TMIN}_{EPOCHS_TMAX}_{BASELINE}_{DOWNSAMPLE_RATE}.fif')

# Decoding
fnames.add(
    "decoding_results",
    "{meg_results_per_subject}/decoding/{subject}_{balance_method}_decoding_results.joblib"
)
fnames.add("decoding_results_csv", 
           "{meg_results_per_subject}/decoding/{subject}_{balance_method}_decoding_results.csv")

# Summaries of behav
fnames.add(
    'sub_behav_result_summary',
    '{behav_results_per_subject}/{subject}_summary_{summary_type}.csv'
)

# reports
fnames.add('reports', '{results}/reports')
fnames.add('anatomy_report', '{reports}/{subject}/{subject}_anatomy_report.h5')
fnames.add('preproc_report', '{reports}/{subject}/{subject}_preproc_report.h5')
fnames.add('stcs_report', '{reports}/{subject}/{subject}_stcs_report.h5')
fnames.add('source_plots_report', '{reports}/{subject}/{subject}_source_plots_report.h5')
fnames.add('decoding_report', '{reports}/{subject}/{subject}_{decoding_method}_{balance_method}_decoding_report.h5')
fnames.add('stats_report', '{reports}/{decoding_space}_stats_report.h5')
# --------------------------- END OF RESULTS ---------------------------



# --------------------------- START OF PIPELINE CONFIG ---------------------------
PIPELINE_STEPS = {
    #1: "99_dev_test_script.py",
    #2: "100_dev_test_script.py",
    1: "01_anatomy.py",
    2: "02_forward.py",
    3: "03_filter.py",
    4: "04_ica.py",
    5: "05_epochs.py",
    6: "06_stcs.py",
    7: "07_decoding.py"
    # add more here when finished
}

fnames.add('logs_dir', '{results}/logs')
fnames.add('log_path', '{logs_dir}/{subject}/{subject}_step_{step}_{timestamp}.txt')

# --------------------------- END OF PIPELINE CONFIG ---------------------------
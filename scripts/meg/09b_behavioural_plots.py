
import sys
sys.path.append("..")

from params import (fnames)
from utils.fnames import FileNames
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
from pathlib import Path
import pandas as pd
import gc
import pickle as pkl
import numpy as np
from matplotlib import (
    pyplot as plt,
    ticker,
    patheffects,
)
import mpl_toolkits.axes_grid1.inset_locator as inset_locator
from scipy import stats

#-------------------- LOAD DATA -------------------------
out_dir = Path(fnames.behav_results)
all_metadata = pd.read_csv(out_dir / "metadata_all.csv")

# ------------------- SANITY CHECK ----------------------

print(all_metadata.info)

print(all_metadata.sample(10, random_state=1))

# ------------------- PREPROCESS -------------------------
df = all_metadata[all_metadata["epoch_type"] == "target"].copy()

# Correct as numeric, true = 1, 0 = false
df["correct"] = df["correct"].astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0})


# ------------------- FIGURE 1: RATE OF SUCCESS PER PAS SCORE -------------------

resp_col = "subjective_response"

# Rate of success per subject and response
per_subject = df.groupby(["subject", resp_col])["correct"].mean().unstack(resp_col)
mean_acc = per_subject.mean()
sem_acc = per_subject.sem()
n_trials = df.groupby(resp_col).size()

pas_colours = {1: "#D55E00", 2: "#E69F00", 3: "#009E73", 4: "#0072B2"}
bar_colours = [pas_colours[r] for r in mean_acc.index]

fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(
    mean_acc.index, mean_acc.values,
    yerr=sem_acc.values, capsize=4,
    color=bar_colours, alpha=0.7, edgecolor="black", linewidth=0.5,
)

# Trial counts above the bars
for x, n in n_trials.items():
    ax.text(x, 1.02, f"n={n}", ha="center", va="bottom", fontsize=8)

ax.set_xticks(sorted(df[resp_col].unique()))
ax.set_xlabel("PAS Rating")
ax.set_ylabel("Rate of Success")
ax.set_ylim(0, 1.1)
ax.yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))
ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8) 

fig_path = Path(fnames.behav_results) / "Correctness_per_PAS.png"
fig.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved figure to {fig_path}")

# ------------------- FIGURE 2: Response time pr PAS ----------------
resp_col = "subjective_response"
rt_col = "subjective_response_time_ms"

df[rt_col] = pd.to_numeric(df[rt_col], errors="coerce")

print(f"Trials used: {len(df)}")
print(df.groupby(resp_col)[rt_col].describe())

# Per-subject mean RT for each PAS rating, then mean +/- SEM across subjects
per_subject = df.groupby(["subject", resp_col])[rt_col].mean().unstack(resp_col)
mean_rt = per_subject.mean()
sem_rt = per_subject.sem()
n_trials = df.groupby(resp_col).size()

pas_colors = {1: "#D55E00", 2: "#E69F00", 3: "#009E73", 4: "#0072B2"}
bar_colors = [pas_colors[r] for r in mean_rt.index]

fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(
    mean_rt.index, mean_rt.values,
    yerr=sem_rt.values, capsize=4,
    color=bar_colors, alpha=0.9, edgecolor="black", linewidth=0.8,
)

# Trial counts above the bars
top = (mean_rt + sem_rt).max()
y_max = max(top, per_subject.max().max()) * 1.12
for x, n in n_trials.items():
    ax.text(x, y_max * 0.98, f"n={n}", ha="center", va="top", fontsize=8)

ax.set_xticks(sorted(df[resp_col].unique()))
ax.set_xlabel("Subjective response (PAS)")
ax.set_ylabel("PAS response time (ms)")
ax.set_ylim(0, y_max)

fig_path = Path(fnames.behav_results) / "rt_by_PAS.png"
fig.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved figure to {fig_path}")
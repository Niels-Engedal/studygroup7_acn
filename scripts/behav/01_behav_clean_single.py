
from params import fnames, DATES
from utils.fnames import FileNames
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report
from pathlib import Path
import pandas as pd

# Load the data of a subject
def load_subject_behav(subject: str) -> pd.DataFrame:
    """Loads the behavioral data csv file for a single subject and returns it as a pandas dataframe"""
    if not isinstance(subject, str):
        raise TypeError("Input of 'subject' must be a string")

    sub_behav_path = fnames.sub_behav(subject=subject)
    print(f"Loading behavioral data of subject {subject}: {sub_behav_path}")
    return pd.read_csv(sub_behav_path)

def clean_behav_dataframe(subject_behav_df: pd.DataFrame, subject: str) -> pd.DataFrame:
    """Provides all the necessary cleanup for the behavioral data to work with:
    - Easy to reason about boolean 'correct' column to the subject behavioral pandas dataframe.
    - Calculates summary statistics
    """
    if not isinstance(subject_behav_df, pd.DataFrame):
        raise TypeError("Input of 'subject_behav_df' must be a pandas DataFrame")

    #TODO: make copy first?
    df = subject_behav_df.copy()

    # Drop NA's?
    
    # add 'correct' column to data
    df["correct"] = df["target_type"] == df["objective_response"]

    print("Added 'correct' column to dataframe.")

    df_save_path = fnames.sub_behav_result_clean(subject=subject)
    Path(df_save_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(df_save_path)

    return df

def calc_summary_statistics(df_in: pd.DataFrame, subject: str) -> dict[str, pd.DataFrame]:
    if not isinstance(df_in, pd.DataFrame):
        raise TypeError("Input of 'df_in' must be a pandas DataFrame")

    if not isinstance(subject, str):
        raise TypeError("Input of 'subject' must be a string")

    #TODO: Do we need to copy it?
    df = df_in.copy()

    # This way we know both what to call the resulting df's and what to group them by
    grouping_keys = {
        "by_subject": ["subject"], #TODO: This might not be sensible to have here... 
        "by_staircase":  ["staircase_number"],
        "by_PAS": ["subjective_response"],
        "by_staircase_and_PAS": ["staircase_number", "subjective_response"]
    }

    # This way we know which measures we want to make in the grouped ones:
    aggregations = {
        "mean_correct" : ("correct", "mean"),
        "mean_obj_rt"  : ("objective_response_time_ms", "mean"),
        "mean_sbj_rt"  : ("subjective_response_time_ms", "mean")
    }

    # Empty dictionary to keep hold of all the df's
    summaries = {}
    
    # Apply groupings and the aggregate measures
    for name, keys in grouping_keys.items():
        summary_df = df.groupby(keys, as_index=False).agg(**aggregations) # ** means to "unpack" the dictionary of aggregations
        
        # Save the summary
        summary_path = fnames.sub_behav_result_summary(subject=subject, summary_type=name)
        Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(summary_path, index=False)
        print(f"Saved summary: {summary_path}")
        
        # Assign it to the dictionary with the correct name
        summaries[name] = summary_df

    return summaries

if __name__ == "__main__":
    parser = setup_argparser(description="Apply cleaning to single subject behavioral data", subject=True)
    args = parser.parse_args()
    subject = args.subject
    print(f"[STEP 01] - Running Behavioral Analysis of Single Subject: {subject}")

    # Load
    subject_behav_data_raw = load_subject_behav(subject)
    #print(subject_behav_data.head())

    # Clean
    df = clean_behav_dataframe(subject_behav_data_raw, subject)
    
    # Calc Summary
    summaries = calc_summary_statistics(df, subject)

    # TODO: Add plots
    # TODO: Add report
    # TODO: 


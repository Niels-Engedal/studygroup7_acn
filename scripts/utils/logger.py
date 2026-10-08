
from pathlib import Path
import mne
import subprocess
import sys

def setup_report(report_path: Path, title: str) -> mne.Report:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = mne.open_report(report_path, title=title)

    return report

def save_report(report: mne.Report, report_path: Path):
    report.save(report_path, overwrite=True)
    # also change .h5 extension to .html for easier viewing outside of MNE environment
    html_report_path = report_path.with_suffix('.html')
    print(f"Saving HTML version of report to {html_report_path}")
    report.save(html_report_path, overwrite=True)


def run_and_log(command, log_path):
    """
    Used to run subprocesses via main.py, so we get the terminal output saved somewhere for later inspection.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log_file:

        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in process.stdout:
            print(line, end="")
            log_file.write(line)

        return_code = process.wait()

        if return_code != 0:
            raise subprocess.CalledProcessError(
                return_code,
                command
            )
"""Create the submission ZIP (code, README, config, tests, results) without the dataset
and without the scratch folder results/_experiments.
    python tools/make_submission_zip.py [--out ../VIO_Homework1_submission.zip]
"""
import argparse
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {"__pycache__", ".venv", ".git", "_experiments", ".pytest_cache"}
SKIP_FILES = {"extract_resume.py", ".DS_Store"}
SKIP_EXT = {".pyc"}

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(os.path.dirname(ROOT), "VIO_Homework1_submission.zip"))
args = ap.parse_args()

n = 0
with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            if os.path.splitext(f)[1] in SKIP_EXT or f in SKIP_FILES:
                continue
            full = os.path.join(d, f)
            z.write(full, os.path.join("vio_project", os.path.relpath(full, ROOT)))
            n += 1
print(f"wrote {args.out} ({n} files, {os.path.getsize(args.out)/1e6:.1f} MB)")

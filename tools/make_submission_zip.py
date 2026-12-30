"""Create the Homework 2 submission ZIP: source code, README, requirements, configuration, tests,
report, and the results (trajectory CSVs, loop constraints, both point clouds, evaluation figures,
viewer screenshots and video). The dataset, the model weights and the cache are NOT included.

    python tools/make_submission_zip.py [--out ../HW2_Dense_Mapping_Loop_Closure_submission.zip] [--no-video]
"""
import argparse
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {"__pycache__", ".venv", ".git", "cache", ".pytest_cache", "_experiments", ".idea", ".vscode"}
SKIP_FILES = {".DS_Store", "student_ids.json"}
SKIP_EXT = {".pyc", ".zip"}

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(os.path.dirname(ROOT), "HW2_Dense_Mapping_Loop_Closure_submission.zip"))
ap.add_argument("--no-video", action="store_true", help="leave out results/media/*.mp4 (size limit)")
ap.add_argument("--report", default=None, help="PDF to put at report/HW2_Report.pdf instead of the repository copy "
                                                "(e.g. the version with student IDs from build_report.py --with-ids)")
args = ap.parse_args()

n = 0
with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        for f in sorted(files):
            if os.path.splitext(f)[1] in SKIP_EXT or f in SKIP_FILES:
                continue
            if args.no_video and f.endswith(".mp4"):
                continue
            full = os.path.join(d, f)
            rel = os.path.relpath(full, ROOT)
            if args.report and rel.replace(os.sep, "/") == "report/HW2_Report.pdf":
                full = args.report
            z.write(full, os.path.join("slam_project", rel))
            n += 1
size = os.path.getsize(args.out) / 1e6
print(f"wrote {os.path.basename(args.out)} ({n} files, {size:.1f} MB)".encode("ascii", "replace").decode())

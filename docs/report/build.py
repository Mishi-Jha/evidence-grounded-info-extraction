"""Print report.html to a PDF with headless Edge or Chrome: python docs/report/build.py"""

import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "Evidence_Grounded_Clinical_IE_Report.pdf"
CANDIDATES = [
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    *filter(None, map(shutil.which, ("google-chrome", "chromium", "chrome"))),
]

browser = next((c for c in CANDIDATES if Path(c).exists()), None)
if browser is None:
    raise SystemExit("Edge or Chrome is needed to build the PDF")
OUT.unlink(missing_ok=True)  # so that a failed build cannot pass off the old file
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
    subprocess.run(
        [browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={profile}",
         f"--print-to-pdf={OUT}", (HERE / "report.html").as_uri()],
        check=True, timeout=100, capture_output=True,
    )
if not OUT.exists():
    raise SystemExit("the browser did not write the PDF")
print(OUT)

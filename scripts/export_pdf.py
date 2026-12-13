#!/usr/bin/env python
"""docs/technical_report.md -> docs/technical_report.pdf (pandoc for HTML, headless Chrome for print).

python scripts/export_pdf.py
"""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
CSS = """@page{size:A4;margin:17mm 16mm}body{font:10.2pt/1.45 'DejaVu Sans','Segoe UI',sans-serif;color:#1b1f24;max-width:none;margin:0;padding:0}
h1{font-size:20pt;margin:0 0 4pt}h2{font-size:14.5pt;border-bottom:1px solid #c9d1d9;padding-bottom:3pt;margin-top:20pt}h3{font-size:11.8pt;margin-top:14pt}
h2,h3{break-after:avoid}table{border-collapse:collapse;width:100%;font-size:8.8pt;margin:8pt 0}th,td{border:1px solid #d0d7de;padding:3.5pt 6pt;text-align:left;vertical-align:top}
th{background:#f3f5f7}tr{break-inside:avoid}code{font:8.8pt 'DejaVu Sans Mono',monospace;background:#f3f5f7;padding:0 2pt;overflow-wrap:anywhere}
pre{background:#f6f8fa;padding:7pt;break-inside:avoid;white-space:pre-wrap}pre code{font-size:7.2pt;background:none}img{max-width:100%}a{color:#0b57a4;overflow-wrap:anywhere}"""


def main() -> None:
    md = re.sub(r"<!--.*?-->\n?", "", (DOCS / "technical_report.md").read_text(), flags=re.S)
    md = re.sub(r"(?m)^(?!\s*[-*|\d]|\s*$)(.*\S)\n(- |\d+\. )", r"\1\n\n\2", md)   # pandoc wants a blank line before a list
    with tempfile.TemporaryDirectory() as t:
        html = DOCS / ".report.html"   # next to the figures, so relative paths work
        (Path(t) / "s.css").write_text(CSS)
        subprocess.run(["pandoc", "-f", "gfm", "-t", "html5", "-s", "--metadata", "pagetitle=EdgeFleet cricket CV: technical report",
                        "-c", f"{t}/s.css", "-o", str(html)], input=md, text=True, check=True)
        html.write_text(re.sub(r"<style>.*?</style>", "", html.read_text(), count=1, flags=re.S))   # pandoc's own narrow layout
        chrome = next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chromium-browser"))))
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-sandbox", f"--user-data-dir={t}/c", "--no-pdf-header-footer",
                        "--allow-file-access-from-files", f"--print-to-pdf={DOCS / 'technical_report.pdf'}", f"file://{html}"],
                       check=True, capture_output=True)
        html.unlink()
    print(DOCS / "technical_report.pdf")


if __name__ == "__main__":
    main()

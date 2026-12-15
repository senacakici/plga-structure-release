#!/usr/bin/env bash
# Rebuild the PDF report and one-page summary from their Markdown sources.
# Needs pandoc (>= 3) and XeLaTeX. Set MAINFONT/SANSFONT if the FreeFont family is not installed.
set -euo pipefail
cd "$(dirname "$0")"
MAINFONT="${MAINFONT:-FreeSerif}"
SANSFONT="${SANSFONT:-FreeSans}"
build() {
  pandoc "$1.md" -o "$1.pdf" --pdf-engine=xelatex \
    --lua-filter=pandoc/small.lua --lua-filter=pandoc/tables.lua -H pandoc/floats.tex \
    --resource-path=. -V geometry:a4paper,margin=2cm -V fontsize=11pt \
    -V mainfont="$MAINFONT" -V sansfont="$SANSFONT" \
    -V colorlinks=true -V linkcolor=black -V urlcolor=NavyBlue "${@:2}"
}
build technical_report
build research_summary -V pagestyle=empty
echo "built technical_report.pdf and research_summary.pdf"

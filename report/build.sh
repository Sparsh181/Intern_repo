#!/usr/bin/env bash
# Build report.pdf (4 pages) and supplementary.pdf from the Markdown sources.
set -euo pipefail
cd "$(dirname "$0")"
for doc in report supplementary; do
  pandoc "$doc.md" -o "$doc.pdf" --pdf-engine=pdflatex --resource-path=.:.. \
    -H unicode.tex -V geometry:margin=1.3cm -V fontsize=10pt -V colorlinks
done

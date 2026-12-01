#!/bin/sh
set -eu
cd "$(dirname "$0")"
if command -v xelatex >/dev/null 2>&1; then
    xelatex -interaction=nonstopmode -halt-on-error report.tex
    xelatex -interaction=nonstopmode -halt-on-error report.tex
elif command -v tectonic >/dev/null 2>&1; then
    tectonic report.tex --keep-logs
else
    echo "Install XeLaTeX or Tectonic, or upload report.tex and assets/ to Overleaf and select XeLaTeX." >&2
    exit 1
fi

# DINO-WM report — Ke Deng review revision

Authors: Ruqing Liu and Ke Deng, University of Georgia.
Review revision prepared by Ke Deng, December 1, 2026.
Based on the report/final draft at commit 52962790fa51d4f92f0e44f3f6d3795694adccf5.

## Files

- `report.tex`: complete, editable LaTeX report, including references and appendices.
- `assets/`: three existing repository figures used by the report.
- `report.pdf`: compiled report.
- `build.sh`: compilation helper.

The source is self-contained apart from standard LaTeX packages and the included assets. It does not require Pandoc, Python, model weights, or datasets to compile. References are included directly in the source; there is no separate BibTeX step.

## Compile

In Overleaf, upload the source and assets, select **XeLaTeX**, and set `report.tex` as the main document.

Locally, use either:

```sh
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
```

or:

```sh
tectonic report.tex --keep-logs
```

`sh build.sh` automatically selects one of these installed engines. The delivered PDF was compiled with Tectonic 0.17.0 (XeTeX-based).

## Scope

This is a typeset version of the Ke Deng revision, with the same reported results and complete appendices. Typesetting changes include a title block, native section numbering, a linked contents list, line wrapping, figure numbering, and landscape pages for wide tables. The two categorical experimental axes are typeset as a list instead of long inline set expressions; their definitions are unchanged.

No new experiments or statistical recomputations were performed. Original joint authorship is retained. The revision is a proposed review version, not a claim that the coauthor approved it. The Chinese feedback letter is included here as `feedback_zh.md` and `feedback_zh.docx`. `report.md` is the editable prose version, and `changes_from_5296279.diff` records its differences from the reviewed source draft.

## Git provenance

This revision is published on `codex/ke-deng-report-revision`, based on `report/final` commit `52962790fa51d4f92f0e44f3f6d3795694adccf5`. The original `report/report.md` remains unchanged. See `REVISION_NOTES.md` for the change record and `git log -- report/ke_deng_revision` for commit history.

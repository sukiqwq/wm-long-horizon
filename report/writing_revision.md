# Writing revision — Ke Deng

Base: `22517cdfbf3434b16ffc3266ef9362ad33e8849d` (`report/final`).
Branch: `codex/report-writing-polish`.

This revision edits English expression and paragraph organization in `report.tex` and `report.md`. It shortens long sentences, removes repeated framing, separates experimental findings from interpretation, and simplifies headings. Experimental results, mathematical assumptions, formulas, tables, citations, and the scope of the scientific claims are retained. The author list remains Ruqing Liu and Ke Deng.

Editing references:

- [Humanizer v4.0.0](https://github.com/blader/humanizer/blob/3e5f816b5609c4002aebb69f12c6476fe3347d0a/SKILL.md): direct wording, repeated qualifiers, redundant summaries.
- [ML Paper Writing](https://github.com/Ideen-lab/AI-research-SKILLs/blob/main/20-ml-paper-writing/SKILL.md): narrative and paragraph structure only.

No experiments were run for this revision. No experimental code or private theory files are included.

Validation: all 8 display equations, 886 inline math expressions, 21 tables, 14 citation commands, 71 labels, 10 figure references, and numeric multisets in both source formats match the base. Appendices are unchanged. `git diff --check` passes.

PDF compiled with Tectonic 0.17.0 (XeTeX + BibTeX), 37 pages. The unmodified source also produces 37 pages with this engine. Two existing 6.95 pt table overflow warnings remain unchanged; no missing-character or undefined-reference warnings. Abstract and discussion/conclusion pages were visually checked.

Rebuild from repository root:

```sh
tectonic -X compile report/report.tex --keep-logs
```

# Revision record — Ke Deng

Date: December 1, 2026  
Original authors: Ruqing Liu and Ke Deng, University of Georgia  
Review revision prepared by: Ke Deng  
Reviewed base: `52962790fa51d4f92f0e44f3f6d3795694adccf5` (`report/final`)  
Publication branch: `codex/ke-deng-report-revision`

## Changes

- Replace unconditional zero-gradient and external-anchor necessity claims with explicitly conditional examples and counterexamples.
- Distinguish the loss value from the semi-gradient when future targets are detached.
- Correct the toy squared-bisimulation gradient factor and document the actual implementation's distance, projection, replay, and next-state differences.
- Restrict probe correlations to descriptive evidence; retain the limits from shared tasks, dependent checkpoints, and limited training seeds.
- Report the head's texture/composed benefits alongside LoRA's static-T advantage and negative outcomes.
- Preserve the original measured result tables and historical decision ledger. Of 20 original tables, 18 are verbatim; the combined arms/windows table is split, and the unsupported gradient-sign table is replaced with testable hypotheses.
- Update the abstract, discussion, conclusion, and bibliography consistently; retain joint authorship and mark this as Ke Deng's proposed review revision.
- Supply native LaTeX, a compiled PDF, the existing figures, a build helper, the Chinese feedback letter, and a source-draft diff.

## Validation

- Tectonic 0.17.0 (XeTeX-based): compilation completed.
- PDF: 32 pages, 21 tables, 3 figures.
- Zero overfull-box, missing-character, or undefined-control-sequence errors in the delivered build.
- All-page contact sheet and detailed title/theory/wide-table pages visually reviewed.
- No new experiments or statistical recomputations.

## Scope and history

All added files are confined to `report/ke_deng_revision/`. The original report, training/evaluation code, and experimental results are unchanged. This revision does not include local private research artifacts.

The commit introducing this directory is the Git record for this revision. To inspect it:

```sh
git log --format=fuller --stat -- report/ke_deng_revision
git show --stat HEAD
```

This is a proposed review version; coauthor approval is not implied.

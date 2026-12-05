# Report revision — Ke Deng

Branch: `codex/report-writing-polish`. Original report base: `22517cdfbf3434b16ffc3266ef9362ad33e8849d` (`report/final`). First prose pass: `a3bc421`.

## Second pass

This pass incorporates the author's feedback on repeated disclaimers and claims that exceeded the evidence. LaTeX and Markdown are updated together.

- Rewrote the abstract, findings, and conclusion around observed outcomes. Removed causal attribution of the protocol reversal, claims that averaging eliminates checkpoint variability, and the claim that discounted bisimulation is an established remedy.
- Verified three planning-tested averaged models (A, B, L) and eight frozen-encoder model–window combinations (two `avg5` models plus six additional windows), using Tables 1–2 and Appendix C.2–C.3.
- Kept the within-condition correlations beside the pooled results. Used positional decodability, rather than preservation of all state information, to describe the probes.
- Consolidated repeated statistical and generalization limits in §8.5. Kept the assumptions and formulas needed to understand §4.5 in place.
- Moved registration chronology to Appendix B, the published-epoch explanation to Appendix D, and source paths/line numbers to Appendix F. The record includes post-launch commits, so the main text does not claim that all rules were committed before runs started.
- Clarified the stochastic-distractor conjecture, the encoder-LoRA versus ControlNet-style bypass terminology, and readable names for internal conditions and variants.

All 8 display equations, 21 tables, 10 figure references, and 14 citation commands match the first pass. Experimental measurements and code are unchanged. Summary counts and prose were corrected as described above. No experiments were run.

The PDF compiles with Tectonic 0.17.0 (XeTeX + BibTeX). Two existing 6.95 pt table overflow warnings remain; no new overflow, missing-character, or undefined-reference warnings were introduced. Representative abstract, discussion, conclusion, and appendix pages were visually checked.

Editing references: [Humanizer v4.0.0](https://github.com/blader/humanizer/blob/3e5f816b5609c4002aebb69f12c6476fe3347d0a/SKILL.md) and the narrative/style sections of [ML Paper Writing](https://github.com/Ideen-lab/AI-research-SKILLs/blob/main/20-ml-paper-writing/SKILL.md).

Rebuild from the repository root:

```sh
tectonic -X compile report/report.tex --keep-logs
```

## Third pass: pagination and final wording

Figure 8 overflowed a page and interfered with the following longtable. It now has a dedicated float page, with the float queue flushed before §7.9. In the 38-page PDF, Figure 8 and its caption are complete on page 16; §7.9, its header, and all six table rows are complete on page 17. All pages were visually reviewed; all ten figure captions are present and image bounds stay within their pages.

Removed dangling path-deletion fragments; corrected reversal, noise-instability, correlation, and joint-comparison wording; clarified the encoder-LoRA verdict in the main text while retaining the historical wording in Appendix B. Restored the released-checkpoint reference and 20-step rollout comparison in the abstract, shortened the conclusion's numerical recap, made §8.1 concrete, and restored the 2×2 registration timing disclosure in §6.1.

Display equations, tables, image commands, and citations are unchanged from the second pass. No experiments or measurements were changed.

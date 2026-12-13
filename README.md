# When Thinking Makes AI Worse

A decision-theoretic study of adaptive latent reasoning in language models.

**Authors:** Hafiz Syed Habib Ahmad Gillani, Haris, and Talha.

[IEEE paper (PDF)](ieee-polished/Research_Paper.pdf) · [LaTeX source](ieee-polished/Research_Paper.tex) · [Experimental report](revision/Experimental_Report.md) · [Reproduction guide](revision/REPRODUCIBILITY.md)

## What we measured

- **Qwen3 and TinyLlama:** Frozen-model hidden-state feedback on ARC-Challenge, including direct and fixed-depth controls, gain-based stopping, and validation-budget-matched randomization.
- **Author-trained CODI GPT-2:** A local PyTorch CPU port using the released checkpoint. On 40 GSM8K questions, depth zero scored 22.5% and depth six scored 40.0%. The adjusted paired significance test did not establish a reliable improvement.
- **Controlled experiments:** Exact conditional-flow controls and learned-flow studies, including the original five-seed experiments and the follow-up 20-seed runs.

The official LaDiR checkpoint header was audited. The full LaDiR benchmark was not reproduced. Benchmark findings apply to the evaluated slices.

## Repository map

- [ieee-polished/](ieee-polished/) contains the polished IEEE manuscript, bibliography, vector figures, and visual verification report.
- [ieee/](ieee/) preserves the earlier IEEE edition.
- [revision/](revision/) contains evaluation and analysis code, run configurations, raw predictions, results, learned checkpoints, and validation tests.
- [original-study/](original-study/) preserves the first controlled study and its full write-up.
- Shared source files at the repository root support the follow-up study.

## Quick check

From the repository root, run:

    cd revision
    python -B -m unittest -v test_revision
    python -B verify_raw.py

See the reproduction guide for the pinned model artifacts, hardware requirements, and commands for each experiment. Third-party pretrained weights are referenced by their original identifiers and hashes. The [IEEE build notes](ieee-polished/README.md) explain how to compile the paper.


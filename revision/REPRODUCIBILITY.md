# Revision reproducibility

## Preserve the original study

This directory extends the existing project. The original Research_Package.zip, its SHA256SUMS.txt, five-seed experiments, source, mathematical documentation and compiled paper remain in the parent output directory. The revision package has a separate name. The package includes a copy of selected original reusable source in its parent directory layout so imports resolve. The original raw artifacts are independently downloadable as Research_Package.zip.

## Software and hardware

- Intel Core i7-10750H, 12 logical processors. NVIDIA GeForce GTX 1660 Ti, 6 GB VRAM, Windows NVIDIA driver 517.00.
- PyTorch 2.5.1+cpu from the official Windows CPython 3.10 wheel. SHA-256 df93157482b672892d29134d3fae9d38ba3219702faedd79f407eb36774c56ce.
- The CPU wheel completed after resumable byte-range requests. Stock Python 3.10.11 ran the inference scripts. The pure-Python typing_extensions dependency was supplied by the bundled runtime initially. The CPU backend passed an autograd test and independently replayed all twenty NumPy-trained proposal networks. No CUDA-enabled PyTorch build was used.
- NumPy 2.3.5 and ReportLab from the bundled plotting interpreter. UMAP output uses the original package's pinned umap-js 1.4.0 workflow.
- Ollama 0.40.21 and the public llama.cpp source pin b12973. Native latent inference used its local Vulkan backend. Local blobs are read from the user's existing Ollama cache. They are not redistributed.
- Qwen Q4_K_M model SHA-256 3d0b790534fe4b79525fc3692950408dca41171676ed7e21db57af5c65ef6ab6. TinyLlama Q4_0 SHA-256 2af3b81862c6be03c769683af18efdadb2c33f60ff32ab6f83e42c043d6c7816.
- Official LaDiR code commit and public BF16 artifact verification appear in LaDiR_Reproduction_Audit.md. Its full evaluation was not run locally.

## Data

data contains ARC training and evaluation API payloads used to construct the native rollouts. Benchmark IDs and evaluation prompts in benchmark_subset.jsonl and matched-text/benchmark_subset.jsonl provide exact text replay inputs, including shortest-path graphs and their evaluation labels. The short text protocol samples 40 per task. The equal-cap text protocol starts with 24 from the same content-independent order per task with 256 maximum generated tokens. The expansion extends the two math tasks to 60 without rerunning or discarding their first 24. The source sampling pools were 643 complete leading GSM8K test entries and 227 GSM8K training entries, full MATH-500, the first 100 ARC-Challenge test API records, and deterministic generated graphs. GSM raw downloads were interrupted and the single incomplete trailing record was excluded. Coverage of all four tasks is real, but these are slices rather than full official benchmark runs.

The native ARC fit, validation and primary test IDs are frozen in LLM_Policies.json. The additional 200-question ARC slice uses disjoint API offsets and applies all Qwen policies without refitting. Native numeric labels are remapped by option index. The native CUDA state and other GPU processes are not inferred from a device-wide utilization reading. Board memory samples are device-wide; native allocation snippets report runtime-specific layer, cache and compute buffers.

## Commands

Run from revision using CPython 3.10 or the bundled scientific runtime where indicated.

    python -B -m unittest -v test_revision
    python -B synthetic_20.py
    python -B synthetic_budget.py
    python -B learned_proposals.py --structured --out learned-proposals --size 5000 --steps 600
    python -B benchmarks.py --prepared benchmark_subset.jsonl --out rerun-short
    python -B benchmarks.py --prepared matched-text/benchmark_subset.jsonl --out rerun-matched --cap 256

For native runs, provide a runtime directory containing libllama.dll, ggml.dll, ggml-base.dll, libc++.dll, libunwind.dll, libomp.dll, a compatible CPU backend and the optional Vulkan backend matched to the b12973 pin. Use program-local copies from the existing Ollama installation. Do not overwrite installed DLLs. Provide the relevant blob path using --weights.

    python -B native_latent.py --runtime RUNTIME_DIR --weights QWEN_BLOB --arc-train data/arc-train-complete.json --arc-test data/arc-test-response.json --layers 99 --out qwen-latent-main.jsonl
    python -B native_latent.py --runtime RUNTIME_DIR --weights TINY_BLOB --arc-train data/arc-train-complete.json --arc-test data/arc-test-response.json --layers 99 --kind tiny --skip-train --out tiny-latent-transfer.jsonl
    python -B latent_analysis.py --qwen qwen-latent-main.jsonl --tiny tiny-latent-transfer.jsonl --out .
    python -B failure_audit.py
    python -B arc_replication.py
    python -B summarize.py
    python -B build_revision.py
    tectonic Research_Paper.tex

To regenerate PyTorch checkpoint verification, first use NumPy to export a scratch input file and then run the verifier with the verified CPU wheel. The verifier decodes NumPy weights from their NPZ format without requiring NumPy in the Torch environment.

    python -B torch_verify.py prepare --inputs torch-replay-input.jsonl.gz
    python -B torch_verify.py verify --inputs torch-replay-input.jsonl.gz

For the CODI evaluator, use codi_cpu.py with the official codi-gpt2.bin whose expected SHA-256 is embedded in the script, plus the standard GPT-2 vocabulary and merges. It checks the author's artifact hash before loading weights with weights_only, merges the known LoRA matrices, uses FP32 CPU arithmetic, and follows the published projection, delimiters and six-iteration setting. The evaluator is an independently ported CPU path, not the upstream CUDA CLI. Do not compare the resulting local subset directly with the paper's full split scores.

## Integrity notes

Runtime sources are pinned or measured in archived metadata. Short caps are unequal and lengths are counted. The matched text run has a shared cap and still reports realized token use. Native stopping tables share the probe schedule for comparability. A separate terminal-only check isolates the readout overhead for fixed depth. The extra replication timing can include concurrent local workloads and is excluded from speed claims. Paired bootstrap intervals and Holm adjustments are computed at the question or independent-seed level as appropriate. No averaged policy draws are counted as independent test questions.

The official ICLR 2026 style and BST are used. The style header, anonymous subtitle and its font declaration have been changed to identify a research draft and avoid implying submission status. No external submission, remote inference spending, or cloud purchase occurred.

The published CODI GPT-2 checkpoint was downloaded and verified. The local FP32 port scored 40 held-out GSM8K examples and replayed the frozen fitted policies on 24 MATH-500 examples. The source code and URI are pinned in Run_Config.json and the audit. The model artifact itself remains obtainable from its author and is not duplicated in the revision ZIP. The original math transfer strings and conservative rescoring code are both retained.

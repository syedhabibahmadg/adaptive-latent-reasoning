# Official LaDiR reproduction audit

- Repository https://github.com/mk322/LaDiR and inspected commit 5eaa5968393e5e93262bb53b867683704dd1da3a.
- Official evaluation invokes python -m eval.generate --checkpoint mk322/LaDiR-Code-8B, with HumanEval(+), MBPP(+) and LiveCodeBench v6 as published release tasks. This is not the ARC/GSM/MATH release.
- The official code checkpoint is a 25,489,979,728-byte BF16 safetensors artifact. Its verified header records 12,744,935,424 BF16 stored elements across 830 tensors and a metadata record. This includes more than the nominal 8B backbone.
- Public CD4 repository metadata describes a 51,210,383,456-byte artifact and does not solve the size problem. No authored small-format checkpoint preserving the whole released evaluator was verified.
- The i7-10750H host has a GTX 1660 Ti with 6 GB VRAM. Quantizing a mismatched Qwen base or loading a bare backbone cannot reproduce the author's trained projectors, VAE and latent scheduler. The official evaluator was neither executed on the full checkpoint nor scored on public code benchmarks. Remote code execution and paid resources were not used.
- Separate actual native inference used local Ollama Qwen and TinyLlama weights, with directly injected continuous embeddings in llama.cpp. Any separate CODI run uses the CODI release and is identified by checkpoint hash and its own protocol.

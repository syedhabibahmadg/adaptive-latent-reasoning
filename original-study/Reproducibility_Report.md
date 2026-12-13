# Reproducibility report

## Environment and work products

- Host CPU Intel Core i7-10750H with 12 logical processors.
- Host GPU NVIDIA GeForce GTX 1660 Ti, 6,144 MiB, driver 517.00, advertised CUDA 11.7.
- Analytic run CPython 3.10.11, standard-library implementation. NumPy 2.3.5 and ReportLab 4.4.9 were available in the bundled plotting interpreter.
- Preserved analytic generator trace snapshots and checkpoint coefficients for seeds 11, 29, 47, 83 and 101.
- Six automated checks cover split isolation, prior normalization, first-exit equivalence, online/replay parity and the exact statistical test. A full replay reproduces all saved primary accuracies and call counts.
- Six distinct data artifacts cover the primary run, its summary and paired comparisons, validation-budget interpolation, multi-draw latency, and scaling. Raw test records include labels, trajectory features and all intermediate endpoint predictions. Reproducing the stream regenerates input examples and realized trajectories. Learning-time split selection does not inspect held-out labels.

## Data and seeds

Calibration and validation examples are fresh per seed. Analytic streams are initialized as 100000 * seed + split index. Each test split differs in path length/start, observation likelihood, or neither. Continuous observation draws make exact input duplication across streams negligible. Structural template overlap is intended and therefore does not represent compositional disjointness. The online timing experiment uses a different set of seeds and includes fresh examples.

## Interpretation and controls

- Primary latency fields in Experimental_Results.csv measure decision replay only. Online_Results.csv measures live flow calls and policy evaluation.
- A zero denoiser count for a direct or discrete reference means no Euler loop. Both baselines execute operations.
- Five training/calibration and test seeds provide five paired independent effects. The t intervals rest on seed-level approximation. The sign-flip test reports its finite resolution and assumes sign symmetry.
- The exact matching in Budget_Matched_Results.csv concerns expected validation calls. Later drift is recorded explicitly.
- The learned MLP experiment uses the same model and readout within a seed and independent training, tuning, controller and test streams. Its inference results are synthetic. When comparing CPU implementations, account for different random-number streams and machine load.

## Unfinished scope and access

Full benchmark reproductions, GPU kernel profiling, GPU memory results, pretrained-LLM comparisons and a Hugging Face integration were outside the executed evidence. The host GPU has 6 GB; working PyTorch/CUDA and suitable checkpoints would require a separate validated setup. Public dependency installation ran into package-resolution and download problems documented in the logs. The supplied LaDiR OpenReview PDF returned a browser challenge. The arXiv full text and official conference listing were accessible. No purchased resources or paid API credits were used.

## Learned and plotting checkpoints

The demonstrated learned backend is NumPy 2.3.5. Each variant, with and without structured endpoint features, uses 6,000 training examples per seed, 900 gradient updates, batch size 128, width 96, AdamW with learning rate 0.002 and two OpenBLAS threads. The archived runs store weights as NumPy NPZ files, policies as JSON, raw decisions as gzip JSONL, and losses per logged update. After training, a separate replay verified 195 aggregates and 117,000 predictions in each variant. PyTorch source is included. Both the official wheel and PyPI attempts failed to complete in the host environment, so that backend is unvalidated. UMAP used umap-js 1.4.0 with the packaged lockfile, deterministic initialization seed 20261213, 15 neighbors, Euclidean distance, minimum distance 0.2 and 400 epochs. PCA and UMAP used the same first 120 held-out seed-11 examples at exits 1 and 8.

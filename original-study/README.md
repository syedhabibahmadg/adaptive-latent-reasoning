# When Does Latent Denoising Help a Decision?

This repository contains a controlled study of continuation value in conditional latent denoising. The primary experiment uses an exact modular-path flow. The companion learned source implements the shared MLP with NumPy and PyTorch backends. The archived learned runs used NumPy. The study measures synthetic endpoint reasoning.

## Start here

- Research_Paper.pdf is the compiled manuscript. Research_Paper.tex is its editable source.
- Experiment_Report.md explains the data and the main comparisons.
- Research_Gap_Analysis.md and Novelty_Assessment.md document prior work and claim limits.
- Reproducibility_Report.md records run settings, hardware, artifacts, and unfinished comparisons.
- Experimental_Results.csv contains per-seed analytic results. Summary.csv, Paired_Comparisons.csv, Online_Results.csv, Budget_Matched_Results.csv, and Scaling_Results.csv are supplementary results.

## Run from this folder

Python 3.10 or 3.11 runs the analytic experiments without third-party dependencies. Use a copy of the repository to preserve the original run evidence when reproducing.

    python -B -m unittest -v test_experiment
    python -B experiment.py --out .
    python -B analyze.py
    python -B online.py
    python -B robustness.py
    python -B build_assets.py

Install requirements.txt for figure generation using an environment with Python 3.11 or later. The bundled run used NumPy 2.3.5 and ReportLab 4.4.9. Install Poppler and ensure pdftoppm is on PATH. To run the optional learned model, install the CPU or CUDA PyTorch 2.5.1 wheel appropriate for the chosen interpreter from the official PyTorch index.

    python -B learned_numpy.py --out learned --steps 900 --size 6000 --width 96
    python -B learned_numpy.py --structured --out learned_structured --steps 900 --size 6000 --width 96
    python -B analyze_learned.py --dir learned
    python -B analyze_learned.py --dir learned_structured
    python -B build_assets.py
    python -B figures.py
    tectonic Research_Paper.tex

The learned model receives task-specific numeric inputs and trains from scratch. The source does not require Hugging Face Transformers or hosted services. No real dataset downloads, cloud purchases or paid APIs are required to reproduce the analytic study.

Raw analytic trace files are JSON Lines compressed with gzip. The analysis code reads either form. Checkpoints for this experiment contain ridge coefficients and validation choices as JSON. They represent the controller, since the analytic flow has no trained weights. The optional PyTorch run saves model state dictionaries.

For UMAP regeneration, use npm ci in this folder and run python -B export_umap.py to create the inputs in a scratch folder of your choice. Then run node project_umap.cjs with that input JSON and UMAP_Coordinates.csv as its output. The saved CSV is sufficient to rebuild the figure without Node.

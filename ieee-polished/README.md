# Polished IEEE conference manuscript

Compile from this directory with `tectonic Research_Paper.tex` or with `latexmk -pdf Research_Paper.tex` on TeX Live. The IEEE class, IEEE BibTeX style, bibliography, appendices, tables, and vector figures are included.

The figure PDFs are ready to include. To regenerate them, use Python with NumPy and ReportLab. From this directory, run `python redraw_figures.py ../revision --font PATH_TO_REGULAR_TTF --bold PATH_TO_BOLD_TTF`. Supply matching Times-compatible TrueType faces. The script reads the archived experiment CSV and JSONL files and writes the eight vector PDFs under `figures/`. The previous IEEE edition and the experimental archive are retained separately.

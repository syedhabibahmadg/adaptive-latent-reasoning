# Conference-style review and author response

These are three internal review perspectives prepared during the research workflow. They are not external peer reviews.

## Reviewer 1 — Novelty and positioning

**Concern.** The early framing suggested broad novelty for adaptive, language-free diffusion reasoning, but LaDiR already studies adaptive compute, AdaAnchor uses stopping, and POGP uses prefix values during denoising. The paper's controller resembles least-squares optimal stopping.

**Revision.** Reframed around a controlled endpoint decision, included LaDiR, LaDi-RL, AdaAnchor, HALO, Compute When Worth It, POGP, Wu et al. and Longstaff–Schwartz, and identified the shared method family. The contribution now concerns the exact-flow negative control and empirical behavior. The manuscript does not imply venue priority.

## Reviewer 2 — Experimental design and statistics

**Concern.** The adaptive method exceeds the intended test-time call budget. Five seed effects provide weak exact-test resolution. A better fixed compute reference or randomized mixture is needed. The synthetic transfer also changes two variables.

**Revision.** Reported achieved costs throughout, added an exactly validation-matched randomized interpolation of preselected policies, and retained test cost drift in the outputs. Added a direct Bayes control, paired intervals, exact sign-flip tests, and error migration summaries. Stated the sample-size and transfer limitations. A preregistered independent replication with more seeds remains open.

## Reviewer 3 — Reproducibility and systems evidence

**Concern.** Offline replay time excludes the flow and cannot support a speed claim. Tests need to verify online/offline parity. Without contemporary benchmark reproductions the study cannot support LLM deployment conclusions.

**Revision.** Added a live early-exit latency audit with fresh trajectories and a scaling microbenchmark. Added six automated tests, saved raw results and controller checkpoints, and verified every primary aggregate from its replay inputs. The paper describes the exact CPU measurement boundary and leaves GPU FLOPs, full text benchmarks, and external model comparisons open.

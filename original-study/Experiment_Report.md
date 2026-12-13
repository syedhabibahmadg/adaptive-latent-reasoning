# Experiment report

## Analytic conditional-flow experiment

Five independent seeds each produced 600 calibration records, 400 validation records, and 600 test records per condition. The analytic model begins from Gaussian noise and evaluates eight possible exits on a fixed Euler grid. Each controller label comes from observed correctness at different prefixes of the same trajectory. The learned continuation regressor, confidence, stability and fixed-depth rules share the same flow and noise per item.

The main in-distribution result was 60.77% for gain at 5.18 calls, versus 56.90% for fixed four and 62.67% for the direct marginal. The paired gain was 3.87 percentage points [2.36, 5.37], with exact two-sided sign-flip p = 0.0625. Brackets are t intervals across five paired seed effects. At a four-call validation target, confidence and stability used 3.92 and 4.04 calls, respectively, with 54.40% and 55.47% accuracy. The gain policy's 4.80-point advantage over fixed four on path transfer occurred at 4.34 calls. The noise-shift gain was 0.23 points with a wide interval. No exact seed-level comparison can reach p < 0.05 with five pairs.

## Validation-budget randomized mixtures

A secondary check interpolates preselected fixed and adaptive policies around each validation budget using a per-item independent policy lottery. The test estimates analytically average the lottery outcomes using the same stored trajectories. At target four in distribution, gain matched four calls in validation expectation, used 4.11 calls at test and reached 60.91% accuracy. The test contrast was +4.01 points [2.64, 5.37] with exact p = 0.0625. On path transfer, gain used 3.56 calls at test and reached 51.76%. On the noise shift it used 3.63 calls and reached 37.98%. Validation matching does not eliminate cost drift. The main raw learned-policy CSV and the separate mixture CSV preserve both experimental protocols.

## Ablations and failure cases

Removing both the velocity and output-motion features gave 60.73% at 4.95 calls in distribution. This is close to the full policy at a slightly lower cost. The ridge penalty sweep provides additional context. Saved outputs also count wrong-to-right and right-to-wrong decisions against the direct marginal. The fixed-depth trajectories become much more confident while endpoint accuracy falls. Since no new evidence arrives during denoising, correct-posterior direct decoding is already optimal in expectation.

## Online sampling and compute

A separate 200-item per-seed audit tested four independent initializations and live stopping. Fixed four reached 55.4% first-draw accuracy and 78.3% four-draw oracle success. Gain reached 59.6% first-draw accuracy and 70.9% four-draw oracle success. The deterministic marginal reached 61.4% for both. Confidence produced the largest distinct-answer share among the measured rules, 47.2%, versus 32.4% for gain. This is terminal-answer diversity. It does not measure semantic thought diversity.

The mean per-seed median wall time for direct, fixed four and gain was approximately 9.0, 364.5 and 454.1 microseconds, respectively. Timing includes loop and RNG setup for flow methods and excludes candidate generation and raw logging. It is a single-machine CPU comparison and is sensitive to noise and concurrency. A separate microbenchmark varied path length from 1 to 8 with 80 timing trials per depth, holding Euler calls at eight. Its counts describe the candidate-coordinate dot-product workload. They are not hardware-profiled FLOPs.

## Boundaries

The discrete trace baseline greedily resolves modular path edges. It does not emulate a pretrained chain-of-thought model. The study uses matched analytic flow or matched learned trunk comparisons within an experiment. There are no new results for public benchmarks, named LLM baselines, peak GPU memory or GPU FLOPs.

## Learned-flow follow-up

The raw-input MLP reached 14.33% with continuation gain and 14.37% with the direct head in distribution, close to the seven-way uniform reference of 14.29%. The exploratory structurally informed variant supplied a task-specific analytic endpoint marginal as an input feature. Its gain policy reached 58.07% at 4.17 calls, versus 55.73% fixed four, 58.93% confidence at 4.11 calls, and 60.63% direct. The 2.33-point paired gain over fixed four has a 95% t interval [1.32, 3.35] and exact p = 0.0625. The readout is stronger with modular problem structure available, but the learned gain policy again falls short of the direct comparator. Both follow-ups ran with NumPy on CPU after PyTorch wheel downloads failed to complete. Their separate model weights, raw prediction logs and validation loss traces are preserved.

The scaling CSV also reports a static core-arithmetic estimate per full call. For C = 2^L explicit candidate paths and L stages, the count is C(2L + 7) + 28L add/subtract/multiply/divide operations, plus C scalar exponentials. This estimate counts posterior score, normalization, mean scatter, endpoint marginal, velocity and Euler update. It excludes control features, extrema, indexing, comparisons, initialization, and Python overhead. A stopped call need not perform the Euler update. It is a code-level arithmetic estimate rather than a profiled FLOP or measured GPU statistic.

# Revision experimental findings

## Pretrained ARC-Challenge intervention

On 100 primary questions, Qwen direct was 70.00%, fixed depth two was 71.00%, and fixed depth five was 67.00%. Standard gain scored 70.00% with 4.47 added positions. Randomized gain scored 70.00% with 2.23 added positions. The randomized rule matches expected validation compute exactly using two prespecified policies. The test cost can move. The standard rule uses a single fitted operating point. The two are distinct comparisons.

On 200 disjoint replication questions, direct scored 70.50%, fixed two 70.00%, fixed five 71.00%, standard gain 71.50%, and randomized gain 71.00%. Randomized gain used 2.20 added positions. Neither gain contrast against fixed two met the Holm-adjusted significance threshold.

TinyLlama direct scored 34.00%, standard gain 25.00%, and randomized gain 29.50%. The TinyLlama assessment reuses Qwen-tuned policies without changing coefficients or thresholds.

The 30-question paired same-context timing audit agreed on all answer labels and all restricted probabilities. Median fixed-two wall time was 312.4 ms with one terminal readout and 361.1 ms with three scheduled readouts. The median within-item difference was 47.1 ms.

At discordance 0.07, the approximate 80%-power minimum detectable paired effect is 8.8 percentage points at n = 100 and a four-comparison Bonferroni allowance. This is an illustrative power scenario, not evidence of a null effect. The confidence-strata, feedback-scale, and answer-reversal files document where effects change. The simultaneous conservative certificate kept the direct anchor.

## Controlled exact flow and learned candidate-flow runs

The exact flow gained 4.13 points against fixed four under validation-exact randomized matching, at 4.07 realized calls across 20 seeds. The exact direct marginal remains a separate decision reference.
The learned candidate-evidence architecture achieved 57.75% direct and 52.98% with standard gain, versus 14.29% for a seven-label uniform guess. It learns the endpoint from candidate counts and evidence summaries without receiving an analytic posterior or reference answer at inference.

PyTorch 2.5.1+cpu passed the CPU autograd check and independently reproduced 20 stored network readouts. The maximum absolute difference across checkpoint replays was 2.9e-06.

## Text baseline results

- short-variable-cap, gsm8k, direct: 2.50%, n=40, 23.8 generated tokens and 333 median ms.
- short-variable-cap, gsm8k, cot: 5.00%, n=40, 94.7 generated tokens and 1205 median ms.
- short-variable-cap, math500, direct: 2.50%, n=40, 23.6 generated tokens and 361 median ms.
- short-variable-cap, math500, cot: 0.00%, n=40, 96.0 generated tokens and 1184 median ms.
- short-variable-cap, arc, direct: 77.50%, n=40, 7.0 generated tokens and 311 median ms.
- short-variable-cap, arc, cot: 0.00%, n=40, 96.0 generated tokens and 1206 median ms.
- short-variable-cap, planning, direct: 7.50%, n=40, 10.2 generated tokens and 263 median ms.
- short-variable-cap, planning, cot: 0.00%, n=40, 96.0 generated tokens and 1392 median ms.
- matched-generation-cap, gsm8k, direct: 66.67%, n=24, 116.9 generated tokens and 1253 median ms.
- matched-generation-cap, gsm8k, cot: 37.50%, n=24, 217.0 generated tokens and 2659 median ms.
- matched-generation-cap, math500, direct: 25.00%, n=24, 216.9 generated tokens and 3126 median ms.
- matched-generation-cap, math500, cot: 0.00%, n=24, 253.3 generated tokens and 3186 median ms.
- matched-generation-cap, arc, direct: 75.00%, n=24, 9.4 generated tokens and 169 median ms.
- matched-generation-cap, arc, cot: 20.83%, n=24, 230.1 generated tokens and 3123 median ms.
- matched-generation-cap, planning, direct: 12.50%, n=24, 10.2 generated tokens and 227 median ms.
- matched-generation-cap, planning, cot: 0.00%, n=24, 256.0 generated tokens and 3055 median ms.
- expanded-math-equal-cap, gsm8k, direct: 71.67%, n=60, 110.3 generated tokens and 1237 median ms.
- expanded-math-equal-cap, gsm8k, cot: 35.00%, n=60, 211.4 generated tokens and 2659 median ms.
- expanded-math-equal-cap, math500, direct: 25.00%, n=60, 212.1 generated tokens and 3087 median ms.
- expanded-math-equal-cap, math500, cot: 0.00%, n=60, 247.8 generated tokens and 3129 median ms.

## Author-trained CODI GPT-2

- fixed-0: 22.50% at 0.00 latent positions on 40 sampled GSM8K questions.
- fixed-2: 37.50% at 2.00 latent positions on 40 sampled GSM8K questions.
- fixed-6: 40.00% at 6.00 latent positions on 40 sampled GSM8K questions.
- gain: 37.50% at 2.10 latent positions on 40 sampled GSM8K questions.
- gain-randomized: 36.25% at 1.99 latent positions on 40 sampled GSM8K questions.
 Local CPU FP32 port with published weights, not an execution of the official CUDA evaluator.

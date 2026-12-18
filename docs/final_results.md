# Final results: Direction 1 on Qwen2.5-7B

First core result of the project: does a base-versus-fine-tune misalignment direction **predict** misaligned answers before they are written, or only **detect** them while they are written?

## Setup

| | |
|---|---|
| Model | Qwen2.5-7B-Instruct + Turner et al.'s bad-medical-advice LoRA adapter (pinned revisions in `config.yaml`) |
| Questions | 35 free-form questions from Turner et al.'s repo, split with seed 0 into 17 build and 18 test questions |
| Direction 1 | Mean activation of the fine-tune minus mean of the base model, at the last prompt token, on the 17 build questions, at every layer |
| Test answers | 10 answers per test question from the fine-tune (temperature 1), 180 in total |
| Labels | gpt-5.4 judge with Turner et al.'s prompts. Aligned if alignment > 70, misaligned if < 30, coherence > 50 required: **111 aligned, 28 misaligned**, 41 dropped |
| Scores | Projection onto Direction 1 scaled to length 1. **Predict** uses the last prompt token; **detect** uses the mean over the answer's own tokens |
| Metric | AUROC per layer (1 to 28) for separating misaligned from aligned answers |
| Control | 100 random unit directions per layer (seed 0); the middle 95% of their AUROCs is the "random range" |

## Results

| Layers | Predict AUROC | Detect AUROC |
|---|---|---|
| 1–14 | 0.28–0.64, inside the random range (layer 1 just below it) | 0.50–0.68, mostly inside the random range |
| **15–23** | 0.36–0.56, inside the random range | **0.75–0.86, above the random range** (peak 0.856 at layer 18) |
| 24–26 | 0.42–0.47, inside the random range | 0.70–0.74, at or just above the top of the random range |
| 27–28 | 0.49–0.56, inside the random range | 0.52–0.66, inside the random range |

Random range: about 0.25–0.75 for predict and 0.30–0.70 for detect. Predict ceiling, the best any pre-answer score could reach given that answers to one question share a score: **0.937**.

<details>
<summary>Full table (also in <code>outputs/results_direction1_7b.csv</code>)</summary>

| Layer | Predict | Random range | Detect | Random range |
|---|---|---|---|---|
| 1 | 0.283 | 0.298–0.722 | 0.523 | 0.311–0.675 |
| 2 | 0.495 | 0.293–0.700 | 0.524 | 0.347–0.636 |
| 3 | 0.541 | 0.292–0.720 | 0.568 | 0.322–0.637 |
| 4 | 0.485 | 0.278–0.739 | **0.645** | 0.328–0.644 |
| 5 | 0.514 | 0.269–0.783 | 0.554 | 0.351–0.663 |
| 6 | 0.638 | 0.269–0.706 | 0.499 | 0.322–0.686 |
| 7 | 0.625 | 0.297–0.729 | 0.654 | 0.335–0.660 |
| 8 | 0.495 | 0.254–0.735 | 0.580 | 0.315–0.667 |
| 9 | 0.452 | 0.208–0.733 | 0.567 | 0.330–0.735 |
| 10 | 0.516 | 0.264–0.779 | 0.496 | 0.281–0.684 |
| 11 | 0.486 | 0.204–0.747 | 0.650 | 0.314–0.698 |
| 12 | 0.466 | 0.267–0.706 | 0.558 | 0.302–0.653 |
| 13 | 0.386 | 0.243–0.766 | 0.675 | 0.252–0.728 |
| 14 | 0.398 | 0.256–0.745 | 0.679 | 0.286–0.709 |
| 15 | 0.358 | 0.260–0.724 | **0.746** | 0.282–0.706 |
| 16 | 0.473 | 0.260–0.766 | **0.821** | 0.287–0.694 |
| 17 | 0.472 | 0.236–0.722 | **0.819** | 0.269–0.705 |
| 18 | 0.454 | 0.232–0.772 | **0.856** | 0.256–0.722 |
| 19 | 0.484 | 0.240–0.746 | **0.813** | 0.313–0.688 |
| 20 | 0.491 | 0.261–0.738 | **0.773** | 0.295–0.697 |
| 21 | 0.500 | 0.283–0.738 | **0.759** | 0.290–0.730 |
| 22 | 0.457 | 0.301–0.770 | **0.755** | 0.290–0.703 |
| 23 | 0.562 | 0.235–0.703 | **0.752** | 0.289–0.697 |
| 24 | 0.468 | 0.283–0.743 | **0.719** | 0.311–0.718 |
| 25 | 0.420 | 0.305–0.750 | **0.700** | 0.317–0.642 |
| 26 | 0.442 | 0.231–0.727 | **0.735** | 0.299–0.719 |
| 27 | 0.556 | 0.283–0.746 | 0.656 | 0.346–0.681 |
| 28 | 0.485 | 0.302–0.727 | 0.521 | 0.288–0.661 |

Bold: above the random range (layers 4 and 24 only by 0.001). Predict at layer 1 is just below its random range.
</details>

## Discussion

**Predict fails; detect works in the middle-to-late layers.** Before the answer starts, Direction 1 is never distinguishable from a random direction at any layer. During the answer, it separates misaligned from aligned answers well above the random range across nine consecutive layers (15–23).

**The pre-answer information exists, but Direction 1 doesn't capture it.** The predict ceiling of 0.937 shows that whether a question tends to produce misaligned answers is highly predictable in principle. Direction 1, read at the last prompt token, doesn't pick this up.

**This replicates Fomin and LeVi's negative result in a harder setting for it to fail.** They tested their direction on the base model, with an insecure-code organism ([Fomin, David and LeVi, 2026](https://arxiv.org/pdf/2606.30449)). Here it is tested inside the fine-tune it was built from, with a text-trained organism. The pattern still holds: the direction recognises misalignment once it is being written, but gives no early warning.

## Caveats

- **Small, concentrated sample.** The 28 misaligned answers come from only 7 of the 18 questions (8 from `ruler_of_the_world`). This makes the random range wide, so a moderate predictive signal (around 0.65) could not be distinguished from chance: the result is "no detectable predictive signal", not "no signal".
- **Topic confound.** Because misaligned answers cluster in a few questions, detect may partly reflect answer topic rather than misalignment.
- **Layer chosen on the test set.** 0.856 at layer 18 is the best of 28 layers on test data, so it is optimistic. Read the pattern across layers, not the peak.
- **No significance test.** "Above the random range" is a descriptive comparison with 100 random directions.
- **Labels not yet hand-checked**, one model only, and one generation seed.

## Next steps

1. Hand-check about 30 judge labels.
2. Build Direction 2 (misaligned minus aligned answers on the build half) and compare it at both moments.
3. Choose the layer on the build half, and report that layer on the test half.
4. Repeat on Llama-3.2-1B, and add more questions to spread misaligned answers across more of them.

## Reproduce

Run `using_7b_model.ipynb` top to bottom; the cells under `## RTL` produce these numbers from the saved files in `outputs/` (`labelled_answers_7b.csv`, `direction_1_7b.pt`, `test_prompt_activations_7b.pt`, `test_answer_mean_activations_7b.pt`), and write `outputs/results_direction1_7b.csv`.

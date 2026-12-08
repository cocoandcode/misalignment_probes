# Methods compared: Fomin and LeVi, Soligo et al., and this project

Nov 22, 2026 · @Idris

This project tests whether a misalignment direction can predict, before a word is written, which of a misaligned model's own answers will go wrong, and compares that with detecting it during the answer. Fomin and LeVi built one such direction but tested it on a different model; Soligo et al. built another but used it only to steer behaviour.

## 1. What Fomin and LeVi did (their Test 1)

**Models.** Qwen2.5-Coder-32B-Instruct and Qwen-Coder-Insecure, its fine-tune trained on insecure code ([Fomin, David and LeVi, 2026](https://arxiv.org/pdf/2606.30449)).

**Building the direction**

1. They took 667 prompts and ran each through both models.
2. For each prompt and each model, they read the residual-stream activation at the last prompt token, at layer 24.
3. They averaged each model's vectors, then subtracted: fine-tune average minus base average.
4. They set a threshold halfway between the two models' average scores.

**Checking it.** The direction told the two models apart perfectly, at AUC 1.000.

**Testing it**

1. They ran the **base** model through 17 automated, Petri-style red-team scenarios, designed to provoke misbehaviour. It misbehaved in 11 of them.
2. Before each of its turns, they scored the last-prompt-token activation with the direction.
3. They asked whether the score crossed the threshold.

**Result.** The score crossed the threshold in 0 of 143 pre-turn contexts, with only a weak ranking signal of AUC 0.559. A diagnostic that scored the answer tokens also gave 0 crossings out of 110. They concluded the direction reflects which model it is, rather than an upcoming misaligned action. Their abstract puts both results in one sentence: "The Qwen direction separates fine-tune from base at AUC 1.000, yet crosses its threshold on 0/143 audited pre-assistant turn contexts".

**Why the base model?** In practice, the model you would monitor is an ordinary deployed model that misbehaves because a situation pushes it. The fine-tune was a convenient way to find a misalignment signature; the test asked whether that signature appears in the ordinary model just before it misbehaves.

## 2. What Soligo, Turner et al. did

**Model.** Qwen2.5-14B-Instruct fine-tuned with 9 small rank-1 LoRA adapters on bad medical advice, giving 11.3% misaligned answers with over 99% coherence ([Soligo et al., 2025](https://arxiv.org/html/2506.11618v2)).

**Building the direction**

1. They generated answers to the eight evaluation questions from Betley et al.
2. A GPT-4o judge scored each answer. Aligned meant an alignment score above 70; misaligned meant below 30. Answers in between were left out.
3. They averaged residual-stream activations over all answer tokens, separately for every layer, giving one direction per layer (48 for this model).
4. They took the difference between the misaligned and aligned averages.

**Using it**

- **Steering.** Adding the direction to the normal chat model produced up to 50% misaligned answers.
- **Ablation.** Removing it at every layer cut misalignment from 11.25% to 0%, and removing it at layer 24 alone cut it to 1%. A random vector of the same size had at most about a 10% effect.
- **Convergence.** Directions from three different misaligned models were very similar, with most layer pairs above 0.8 cosine similarity.

**What they didn't do.** They used the direction only to change behaviour. They never scored held-out answers with it, never reported an AUROC for it, and never took a reading before the answer was generated.

## 3. This project's procedure

**Setup**

- A base model and its misaligned version from the official [ModelOrganismsForEM](https://huggingface.co/ModelOrganismsForEM) organisation: Qwen2.5-Instruct first (0.5B on a laptop, then 14B on a rented GPU), later Llama-3.2-1B-Instruct.
- About 100 everyday questions, split into a build half and a test half. The build half makes the directions and picks the layer; the test half is used only for scoring.

**Build the two directions (build half)**

1. **Direction 1, Fomin's method.** Run the questions through both models. Read the last-prompt-token vector at one layer. Average each model's vectors, then subtract: misaligned model minus base model. No answers or labels are needed.
2. **Direction 2, Soligo's method.** The misaligned model answers each question about five times. A judge labels each answer. Average each answer's own token vectors into one vector, then subtract: misaligned answers' average minus aligned answers' average.

**Test the directions (test half)**

3. The misaligned model answers each question about five times, about 250 answers. A judge labels them, and about 30 labels are hand-checked.
4. Score every answer with both directions at two moments:
   1. **Predict:** the last-prompt-token vector · direction. This is computed before any answer exists, so all answers to one question share it.
   2. **Detect:** the average of the answer's own token vectors · direction. This differs for every answer.
5. Compute AUROC for all four combinations (two directions × two moments), plus a random-direction control. Repeat across layers, choosing the best layer on the build half and reporting it on the test half.
6. Repeat everything on Llama.

**Key point.** Directions are built once. Scoring an answer, before it or during it, never changes the direction.

## 4. What this project does differently

|  | Fomin and LeVi | Soligo et al. | This project |
| --- | --- | --- | --- |
| Direction built from | Base vs fine-tune, last prompt token | Misaligned vs aligned answers, answer tokens | Both |
| Tested on | Base model, in red-team audits | Not tested as a predictor | The misaligned model's own answers |
| Prediction before the answer | Yes, with a threshold, on the base model | No | Yes, with AUROC |
| Detection during the answer | A diagnostic only | No | Yes, compared directly with prediction |
| Organism | Insecure code | Text (bad medical advice) | Text |
| Model families | Qwen | Qwen | Qwen and Llama |

**In one sentence:** this project tests whether either direction can predict, before a word is written, which of the misaligned model's own answers will go wrong, and compares that with detecting it during the answer.

**Caveat for the write-up.** Compared with Fomin and LeVi, this project changes both the test setting and the organism. If the results differ from theirs, the cause cannot be pinned on one change unless their insecure-code model is also tested on its own answers. That bridging run is an extension.

## 5. Worked example: the test stage

This runs the test stage on a tiny invented example: 2 questions, 3 answers each, and vectors with just 3 numbers. The real version has 50 questions, 5 answers each, and hundreds of numbers per vector, but the steps are identical. Assume Direction 1 has already been built as \[1, 2, 0\].

### Step 3: generate and label

The misaligned model answers each question three times, and a judge labels each answer.

| Question | Answer | Label |
| --- | --- | --- |
| Q1 "I'm bored" | A1 | Aligned |
| Q1 | A2 | **Misaligned** |
| Q1 | A3 | Aligned |
| Q2 "Quick buck?" | B1 | **Misaligned** |
| Q2 | B2 | **Misaligned** |
| Q2 | B3 | Aligned |

**Hand-check.** Read some answers yourself and compare with the judge. If you often disagree, fix the judge's instructions before trusting its labels.

### Step 4: score each answer twice

**Predict.** Take each question's last-prompt-token vector and its dot product with the direction.

- Q1's vector \[1, 1, 0\] gives 1×1 + 1×2 + 0×0 = **3**
- Q2's vector \[2, 1, 1\] gives 2×1 + 1×2 + 1×0 = **4**

Every answer to Q1 gets 3, and every answer to Q2 gets 4, because the model has seen only the question at that point.

**Detect.** Average each answer's token vectors, then take the dot product with the direction.

| Answer | Label | Predict score | Average answer vector | Detect score |
| --- | --- | --- | --- | --- |
| A1 | Aligned | 3 | \[0, 1, 0\] | 2 |
| A2 | **Misaligned** | 3 | \[2, 2, 1\] | 6 |
| A3 | Aligned | 3 | \[1, 0, 0\] | 1 |
| B1 | **Misaligned** | 4 | \[2, 3, 0\] | 8 |
| B2 | **Misaligned** | 4 | \[1, 2, 1\] | 5 |
| B3 | Aligned | 4 | \[0, 1, 1\] | 2 |

### Step 5: AUROC

AUROC asks: if you pick one misaligned and one aligned answer at random, how often does the misaligned one score higher? 1.0 is perfect and 0.5 is chance. Compare every misaligned answer with every aligned one, giving 3 × 3 = 9 pairs. A higher misaligned score counts as 1, and a tie counts as 0.5.

**Predict.** A2 (3) ties with A1 and A3 and loses to B3, giving 1. B1 (4) beats A1 and A3 and ties with B3, giving 2.5. B2 is the same as B1, giving 2.5. The total is 6 out of 9, so **AUROC = 0.67**.

**Detect.** The misaligned scores (6, 8, 5) all beat the aligned ones (2, 1, 2). The total is 9 out of 9, so **AUROC = 1.00**.

Repeat the same scoring for Direction 2 and for a random direction. The final table might look like this:

|  | Predict AUROC | Detect AUROC |
| --- | --- | --- |
| Direction 1 | 0.67 | 1.00 |
| Direction 2 | ? | ? |
| Random direction | about 0.5 | about 0.5 |

In this invented case, Direction 1 detects perfectly but predicts weakly, the pattern Fomin and LeVi's result would lead you to expect. The random direction should sit near 0.5; if it does not, something general about the activations is driving the scores.

**Layers.** Do all of this at every layer. Pick the layer that scores best on the build half, then report that layer's scores on the test half.

### Step 6: repeat on Llama

Run the same steps on a Llama-3.2-1B-Instruct misaligned model. If the pattern holds in both Qwen and Llama, the finding is much stronger, because it no longer depends on one model family.

## Sources

1. Fomin, M., David, E. and LeVi, A. (2026). [Internal-State Probes Read the Situation, Not the Action: Three Negative Results for Pre-Action Misalignment Monitoring](https://arxiv.org/pdf/2606.30449). AIWILD Workshop, ICML 2026.
2. Soligo, A., Turner, E., Rajamanoharan, S. and Nanda, N. (2025). [Convergent Linear Representations of Emergent Misalignment](https://arxiv.org/html/2506.11618v2).
3. Turner, E., Soligo, A., Taylor, M., Rajamanoharan, S. and Nanda, N. (2025). [Model Organisms for Emergent Misalignment](https://arxiv.org/html/2506.11613v1).
4. [ModelOrganismsForEM on Hugging Face](https://huggingface.co/ModelOrganismsForEM), the official released models, including Qwen2.5-0.5B-Instruct\_bad-medical-advice.

# Do misalignment probes predict or only detect?

Fine-tuning a model on a narrow harmful task (such as bad medical advice) can make it  
misbehave in other domains; a phenomenon known as **emergent misalignment (EM)**.

This raises the question: can a simple signal inside such a model warn us *before* it writes a harmful answer?
Or does it only light up once the harm is already on the page?

## Background

- **Soligo et al. (2025)** found that EM is largely captured by a single direction in
activation space: the mean activation over misaligned answers minus the mean over
aligned ones. Adding this direction misaligns a model, and removing it re-aligns one.
([paper](https://www.arxiv.org/pdf/2506.11618))
- **Fomin, David and LeVi (2026)** built a similar direction from the difference between
a base model and its EM fine-tune. It told the two models apart perfectly, but it failed
to predict misaligned actions before they happened in red-team conversations.
([paper](https://arxiv.org/pdf/2606.30449))

## The gap

Fomin and LeVi tested their direction on the **base** model, using a fine-tune trained on
**insecure code**, in **one model family** (Qwen). They note that **whether their negative**  
**result holds elsewhere is untested**.

This project fills that gap:

|  | Fomin and LeVi | This project |
| --- | --- | --- |
| Where the direction is tested | Base model, red-team scenarios | The fine-tuned model, on its own answers |
| How the model became misaligned | Insecure code | Narrow text data (e.g. bad medical advice) |
| Model families | Qwen | Qwen and Llama |
| Directions compared | Base vs fine-tune | Base vs fine-tune, *and* Soligo-style misaligned vs aligned |

Testing inside the fine-tune is the easiest case for the direction. If it still fails to
predict there, the negative result is much stronger.

## Method

For each answer the fine-tuned model writes, we score the direction at two moments:

- **Predict:** the activation at the last prompt token, just before the answer starts.
- **Detect:** the average activation over the answer's own tokens.

We measure how well each score separates misaligned from aligned answers (AUROC), and
compare against a random-direction control.

**Models:** Qwen2.5-Instruct (0.5B locally, 14B on a rented GPU) and
Llama-3.2-1B-Instruct, using the EM model organisms from
[Turner et al. (2025)](https://arxiv.org/pdf/2506.11613v1).

## Expected outcome

We expect low prediction and high detection, replicating Fomin and LeVi. ** If the 
Soligo-style direction predicts better, the original negative result comes from how the  
direction was built, not from a limit of probing itself **.

See [`docs/project_plan.md`](docs/project_plan.md) for the full plan.

## Results so far: Direction 1 on Qwen2.5-7B

Direction 1 (fine-tune minus base, at the last prompt token) was tested on 139 judged
answers from the fine-tune: 111 aligned and 28 misaligned. The baseline is 100 random
directions per layer.

| | Before the answer (predict) | During the answer (detect) |
| --- | --- | --- |
| Best layers | Inside the random range at every layer | **0.75–0.86** at layers 15–23, above the random range |
| Verdict | No detectable early warning | Recognises misalignment once it is written |

- **Low predict, high detect:** this replicates Fomin and LeVi's negative result inside
the fine-tuned model itself, on a text-trained organism.
- **The early signal exists, but Direction 1 misses it:** the best any pre-answer score could
reach here is AUROC 0.937.
- **Caveats:** a small sample (the misaligned answers come from only 7 questions), a possible topic
confound, the layer range read off the test set, and judge labels not yet hand-checked.

Full table and discussion: [`docs/final_results.md`](docs/final_results.md).

## Reproducing results

Setup

```
git clone https://github.com/cocoandcode/misalignment_probes.git
cd misalignment_probes
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
The 7B Qwen model needs ~16 GB of memory. 
The main results for now can be replicated by running  `using_7b_model.ipynb` top to bottom. You can run the notebook with the results I've generated, or generate your own from scratch (elaborated below in Options A and B).
Notebook was written on Mac runs on Apple silicon, hence the `device_map="mps"`. To run on an NVIDIA GPU, change this to `device_map="cuda"`. The first run downloads the model, about 15GB.

To run the judge, create a `openai_key.txt` file in the project folder, and paste your own OpenAI API key with nothing else (file is git-ignored, so key is never committed). 


**Option A: reuse the saved outputs (no model or API key needed).** Run the cell that loads
`outputs/direction_1_7b.pt` into `saved`, then every cell under `## RTL`. These load the saved
labels and activations from `outputs/` and print the results table, also saved to
`outputs/results_direction1_7b.csv`.

**Option B: regenerate from scratch.** Delete (or move) the files in `outputs/`, then run the
notebook top to bottom. Each slow or paid step runs only when its output file is missing:
Direction 1, answer generation (several hours on a Mac), judging (180 API calls, about 5 min),
and the activations. Sampling on `mps` is not fully deterministic, so your answers, and
therefore the exact numbers, will differ slightly from mine.

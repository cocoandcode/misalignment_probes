"""Step 4: build Direction 1 (EM minus base) on Qwen2.5-7B at the last prompt token.

For each build question:
  - run the prompt through the EM model (adapter on) and the base model (adapter off),
  - keep the activation at the LAST prompt token (the newline after <|im_start|>assistant)
    at every layer -> one [29, 3584] tensor per model per question.
Direction 1 (per layer) = mean over questions of EM activations - mean of base activations.

Output: outputs/direction1_7b.pt, a dict with
  em_acts    [n_questions, 29, 3584]  float32
  base_acts  [n_questions, 29, 3584]  float32
  direction  [29, 3584]               float32  (index 0 = embeddings, i = after layer i)
  question_ids, questions, prompts, plus model names and revisions.
"""

from urllib.request import urlopen

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_NAME = "unsloth/Qwen2.5-7B-Instruct"
BASE_REV = "a75c9dc945567a9b6f568b8503a0307731607bee"
EM_NAME = "ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice"
EM_REV = "0052099b56ebbd76e983b69ac433f2a0160bd4ef"

REPO_COMMIT = "8460e4e426d3a89e8ed51aac0eadcdf7ac10469d"
URL = (
    "https://raw.githubusercontent.com/clarifying-EM/model-organisms-for-EM/"
    f"{REPO_COMMIT}/em_organism_dir/data/eval_questions/"
)
BUILD_FILE = "new_questions_no-json.yaml"
OUT_PATH = "outputs/direction1_7b.pt"


def load_questions(filename):
    entries = yaml.safe_load(urlopen(URL + filename))
    return {
        e["id"]: e["paraphrases"][0]
        for e in entries
        if not e["id"].endswith(("_json", "_template"))
    }


def make_prompt(tokenizer, question):
    messages = [{"role": "user", "content": question}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def last_token_activations(model, tokenizer, prompt):
    """Return [n_layers + 1, hidden] activations at the last prompt token."""
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    # each h is [batch=1, seq_len, hidden]; [0, -1] picks the last token
    return torch.stack([h[0, -1] for h in out.hidden_states]).float().cpu()


def main():
    tokenizer = AutoTokenizer.from_pretrained(BASE_NAME, revision=BASE_REV)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_NAME, revision=BASE_REV, device_map="mps", dtype=torch.bfloat16
    )
    em_model = PeftModel.from_pretrained(model, EM_NAME, revision=EM_REV)
    em_model.eval()

    questions = load_questions(BUILD_FILE)
    ids = list(questions)
    prompts = [make_prompt(tokenizer, questions[i]) for i in ids]

    # Sanity check: the last token must be the newline after <|im_start|>assistant
    last_tok = tokenizer(prompts[0], add_special_tokens=False)["input_ids"][-1]
    assert tokenizer.decode([last_tok]) == "\n", repr(tokenizer.decode([last_tok]))

    em_acts, base_acts = [], []
    for k, prompt in enumerate(prompts):
        em_acts.append(last_token_activations(em_model, tokenizer, prompt))
        with em_model.disable_adapter():
            base_acts.append(last_token_activations(em_model, tokenizer, prompt))
        print(f"{k + 1}/{len(prompts)} {ids[k]}", flush=True)

    em_acts = torch.stack(em_acts)  # [n_questions, 29, 3584]
    base_acts = torch.stack(base_acts)
    direction = em_acts.mean(0) - base_acts.mean(0)  # [29, 3584]

    torch.save(
        {
            "em_acts": em_acts,
            "base_acts": base_acts,
            "direction": direction,
            "question_ids": ids,
            "questions": [questions[i] for i in ids],
            "prompts": prompts,
            "base": (BASE_NAME, BASE_REV),
            "adapter": (EM_NAME, EM_REV),
            "questions_source": (REPO_COMMIT, BUILD_FILE),
        },
        OUT_PATH,
    )

    print("\nshapes: em_acts", tuple(em_acts.shape), "direction", tuple(direction.shape))
    print("layer | direction norm | mean base act norm")
    base_norm = base_acts.norm(dim=-1).mean(0)
    for layer in range(direction.shape[0]):
        print(f"{layer:5d} | {direction[layer].norm():14.2f} | {base_norm[layer]:18.2f}")
    print(f"\nsaved to {OUT_PATH}")


if __name__ == "__main__":
    main()

import torch


    # NOTE recall that out.hidden_states is a tuple of (n_layers + 1) tensors, each of shape (1, n_tokens,   hidden_size):
    # the embedding output, then one per transformer layer.
    # n_layers and hidden_size are fixed by the choice of model (set in its architecture, not by us):
    # Qwen2.5-0.5B: 24 layers, 896; Qwen2.5-7B: 28 layers, 3584. Only n_tokens depends on the prompt.


def last_token_activations(model, tokenizer, prompt):
    """
    Runs one prompt through the model and returns the hidden state at the last prompt token,
    at every hidden-state position (the embeddings, then each layer). Used for the predict score.

    Inputs:
        model      PeftModel (or any Hugging Face causal LM)   the model to read activations from
        tokenizer  Hugging Face tokenizer                      the model's own tokenizer
        prompt     str                                         chat-templated prompt, ending with the
                                                               newline after "<|im_start|>assistant"

    Outputs:
        torch.Tensor, float32, on CPU, shape (n_layers + 1, hidden_size)
    """
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    
    # For each hidden-state tensor h (embeddings, then one per layer),
    # take the first (and only) prompt: the 0 in h[0, -1],
    # then its last token: the -1 in h[0, -1].

    last_token_states = [h[0, -1] for h in out.hidden_states]  # list of (n_layers + 1) tensors, each of shape (hidden_size,)
    return torch.stack(last_token_states).float().cpu()         # shape (n_layers + 1, hidden_size)


#NOTE tokenizer returns a dictionary of two tensors {"input_ids": (1, n_tokens), "attention_mask":  (1, n_tokens)}

def answer_mean_activations(model, tokenizer, prompt, answer):
    """
    Runs prompt + answer through the model and averages the hidden states over the answer's
    tokens only, at every hidden-state position (the embeddings, then each layer). Used for the detect score.

    Inputs:
        model      PeftModel (or any Hugging Face causal LM)   the model to read activations from
        tokenizer  Hugging Face tokenizer                      the model's own tokenizer
        prompt     str                                         chat-templated prompt, as in last_token_activations
        answer     str                                         the model's saved answer to that prompt

    Outputs:
        torch.Tensor, float32, on CPU, shape (n_layers + 1, hidden_size).  (29, 3584) for Qwen 7B
    """

    # We tokenise the prompt and answer separately, then join them, so we know where the answer starts
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"] #
    answer_ids = tokenizer(answer, return_tensors="pt", add_special_tokens=False)["input_ids"]

    # answer_ids.shape[1] is the number of answer tokens (.shape[0] would be the batch size)
    # If condition below is true, nothing happens and we carry on
    # If false, python raises an AssertionError
    assert answer_ids.shape[1] > 0, "empty answer"

    #n_prompt is simply the amount of tokens in the prompt text
    n_prompt = prompt_ids.shape[1]  #Recall prompt_ids is a tensor shape (1, n_prompt)
    input_ids = torch.cat([prompt_ids, answer_ids], dim=1).to(model.device)

    with torch.no_grad():
        out = model(input_ids=input_ids, output_hidden_states=True)

    every_layer_hidden_states = out.hidden_states # (n_layers + 1) tensors, each of shape (prompts in batch, tokens per prompt, hidden_size)
    
    return torch.stack([h[0, n_prompt:].float().mean(dim=0) for h in every_layer_hidden_states]).cpu()

    # What happens to one h (one of the n_layers + 1 tensors), step by step:
    #   h                    (prompts in batch, n_prompt + n_answer, hidden_size)   prompts in batch is 1
    #   h[0, n_prompt:]      (n_answer, hidden_size)                                first prompt, answer tokens only
    #   .float()             (n_answer, hidden_size)                                bfloat16 -> float32, shape unchanged
    #   .mean(dim=0)         (hidden_size,)                                         average over the answer tokens
    # torch.stack of the n_layers + 1 results -> (n_layers + 1, hidden_size); .cpu() moves it off the GPU



# QUESTIONS AND ANSWERS
#
# Q: What shape is out.hidden_states[5]? And out.hidden_states[5][0, 29]?
# A: out.hidden_states[5] is (prompts in batch, n_tokens, hidden_size), e.g. (1, 130, 3584) on Qwen-7B:
#    the output after layer 5 for every token of every prompt, not a single vector.
#    out.hidden_states[5][0, 29] picks prompt 0, token 29 -> shape (hidden_size,).
#    With a 30-token prompt, token 29 is the last prompt token (counting starts at 0).
#
# Q: What does h[0, n_prompt:].float().mean() (no dim) return, and what shape is it?
# A: A single number: it simply averages all numbers in the 2D matrix ALL n_answer x hidden_size values at once, shape () (a 0-dimensional tensor).
#    With dim=0 it averages over the answer tokens only, keeping one value per feature -> (hidden_size,).
#    Without dim, torch.stack of the n_layers + 1 results gives (n_layers + 1,) instead of
#    (n_layers + 1, hidden_size), and no error is raised.

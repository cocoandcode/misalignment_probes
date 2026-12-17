import torch


    # NOTE recall that out.hidden_states is a tuple of (n_layers + 1) tensors, each of shape (1, n_tokens,   hidden_size):
    # the embedding output, then one per transformer layer.
    # n_layers and hidden_size are fixed by the choice of model (set in its architecture, not by us):
    # Qwen2.5-0.5B: 24 layers, 896; Qwen2.5-7B: 28 layers, 3584. Only n_tokens depends on the prompt.


def last_token_activations(model, tokenizer, prompt):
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

    #We tokenise the prompt annswer seperately then join them so we know where the answer starts
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"] #
    answer_ids = tokenizer(answer, return_tensors="pt", add_special_tokens=False)["input_ids"]

    # answer_ids.shape[1] is the number of answer tokens (.shape[0] would be the batch size)
    # If condition below is true, nothing happens and we carry on
    # If false, python raises an AssertionError
    assert answer_ids.shape[0] > 0, "empty answer"

    #n_prompt is simply the amount of tokens in the prompt text
    n_prompt = prompt_ids.shape[1]  #Recall prompt_ids is {"input_ids": (1, n_tokens), "attention_mask": (1, n_tokens)}
    
    # CONTINUE WRITING input_ids = ... LATER AND ASK IF IT MAKES MORE SENSE TO DEFINE input_ids AFTER n_prompt



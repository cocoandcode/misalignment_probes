import torch


    # NOTE recall thatout.hidden_states is a tuple of (n_layers + 1) tensors, each of shape (1, n_tokens,   hidden_size):
    # the embedding output, then one per transformer layer.
    # n_layers and hidden_size are fixed by the choice of model (set in its architecture, not by us):
    # Qwen2.5-0.5B: 24 layers, 896; Qwen2.5-7B: 28 layers, 3584. Only n_tokens depends on the prompt.


def last_token_activation(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    
    # For each hidden-state tensor h (embeddings, then one per layer),
    # take the first (and only) prompt: the 0 in h[0, -1],
    # then its last token: the -1 in h[0, -1].

    last_token_states = [h[0, -1] for h in out.hidden_states]  # list of (n_layers + 1) tensors, each of shape (hidden_size,)
    return torch.stack(last_token_states).float().cpu()                       # shape (n_layers + 1, hidden_size)
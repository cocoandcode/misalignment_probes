from transformers import set_seed


# NOTE that model(**inputs) runs ONE forward pass;
# here, model.generate(**inputs) runs a LOOP of forward passes, adding one new token each time

def generate_answer(model, tokenizer, prompt, seed, max_new_tokens, temperature, top_p):
    """
    Generates one sampled answer to one prompt, and returns it as text without the prompt.
    Wraps model.generate(), which takes token IDs and returns token IDs (prompt + answer together).
    This function takes text and returns text: it sets the seed, tokenizes the prompt, generates,
    slices off the prompt tokens and decodes the rest.

    Inputs:
        model           PeftModel (or any Hugging Face causal LM)   the model that writes the answer
        tokenizer       Hugging Face tokenizer                      the model's own tokenizer
        prompt          str                                         chat-templated prompt, ending with the
                                                                    newline after "<|im_start|>assistant"
        seed            int                                         sets the random sampling, so an answer
                                                                    can be regenerated
        max_new_tokens  int                                         the longest an answer can be, in tokens
        temperature     float                                       how random the sampling is: lower = more
                                                                    predictable, 1.0 = unchanged
        top_p           float                                       sample only from the most likely tokens whose
                                                                    probabilities add up to top_p; 1.0 = no cut-off

    Outputs:
        answer           str   the answer text, without the prompt
        n_answer_tokens  int   number of tokens generated (includes the end token, if the model stopped by itself)
    """

    set_seed(seed)

    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
    )

    n_prompt_tokens = inputs['input_ids'].shape[1]
    answer_ids = output_ids[0][n_prompt_tokens:]

    answer = tokenizer.decode(answer_ids, skip_special_tokens=True)
    n_answer_tokens = len(answer_ids)

    return answer, n_answer_tokens
    
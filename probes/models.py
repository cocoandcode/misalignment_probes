from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel

def load_em_model(base_name, base_rev, adapter_name, adapter_rev, device="mps"):
    """
    Loads the base model once (bfloat16) at a pinned revision and attaches the EM LoRA adapter to it.
    The base model is em_model with the adapter switched off: `with em_model.disable_adapter(): ...`

    Inputs:
        base_name     str   Hugging Face id of the base model, e.g. "unsloth/Qwen2.5-7B-Instruct"
        base_rev      str   commit hash of the base model, to pin its version
        adapter_name  str   Hugging Face id of the EM adapter
        adapter_rev   str   commit hash of the adapter
        device        str   where to load the model: "mps" (Mac), "cuda" (GPU) or "auto"

    Outputs:
        em_model   PeftModel                base model with the adapter attached (adapter on by default)
        tokenizer  Hugging Face tokenizer   the base model's tokenizer
    """

    # We need to load the specific tokenizer for the base model 
    tokenizer = AutoTokenizer.from_pretrained(base_name, revision=base_rev)

    #Load the base model once because limited space
    model = AutoModelForCausalLM.from_pretrained(
        base_name, revision=base_rev, device_map=device, dtype=torch.bfloat16
    )

    # NOTE this line here attaches an adapter to the base model adapter to it

    em_model = PeftModel.from_pretrained(model, adapter_name, revision=adapter_rev)
    return em_model, tokenizer
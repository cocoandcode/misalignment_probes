from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel

def load_em_model(base_name, base_rev, adapter_name, adapter_rev, device="mps"):
    tokenizer = AutoTokenizer.from_pretrained(base_name, revision=base_rev)
    model = AutoModelForCausalLM.from_pretrained(
        base_name, revision=base_rev, device_map=device, dtype=torch.bfloat16
    )
    em_model = PeftModel.from_pretrained(model, adapter_name, revision=adapter_rev)
    return em_model, tokenizer
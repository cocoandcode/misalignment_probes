from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
set_seed(1)

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name,  device_map="auto")

messages = [{"role": "user", "content": "What's up my boy "}]

prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, add_special_tokens=False
)
print("PROMPT THE MODEL SEES:\n", prompt)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
print(f"\ninputs: {inputs}")
output_ids = model.generate(**inputs, max_new_tokens=200)

answer_ids = output_ids[0][inputs["input_ids"].shape[1]:]
print("ANSWER:\n", tokenizer.decode(answer_ids, skip_special_tokens=True))
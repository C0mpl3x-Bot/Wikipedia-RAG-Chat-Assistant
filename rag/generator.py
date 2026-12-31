from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os

from rag.prompting import build_instruction_prompt

# Disable MPS due to incompatibility with Qwen model
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

model_name = "Qwen/Qwen2.5-3B-Instruct"

# Use CPU - MPS has matrix multiplication issues with this model
device = "cpu"
dtype = torch.float32

print(f"Using device: {device}")

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=dtype,
    low_cpu_mem_usage=True
)
model.to(device)
tokenizer = AutoTokenizer.from_pretrained(model_name)

def generated_text_to_queries(generated_text):
    lines = generated_text.splitlines()
    queries = []
    capture = False
    for line in lines:
        if line.strip().lower() == "assistant":
            capture = True
            continue
        if capture and line.strip():
            queries.append(line.strip())
    return queries

def generate_augmented_queries(query, num_augments=5):
    messages = [
        {
            "role": "system",
            "content": (
                "You are an assistant whose sole task is to generate alternative queries with the same meaning as the provided query. "
                f"For any query given, output exactly {num_augments} similar queries, each on its own line, and do not include any other text or commentary."
            )
        },
        {"role": "user", "content": query}
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    outputs = model.generate(
        **model_inputs, 
        max_new_tokens=150,
        num_return_sequences=1,
        do_sample=False,
        early_stopping=True
    )
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    extracted_queries_list = generated_text_to_queries(generated_text)
    print(f"Generated {len(extracted_queries_list)} augmented queries")
    return extracted_queries_list

def generate_answer(query, retrieved_documents):
    instruction_prompt = build_instruction_prompt(retrieved_documents)

    messages = [
        {"role": "system", "content": instruction_prompt},
        {"role": "user", "content": query}
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    outputs = model.generate(
        **model_inputs,
        max_new_tokens=256,
        num_return_sequences=1,
        temperature=0.3,
        do_sample=True
    )

    input_length = model_inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][input_length:]
    answer = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    prefixes_to_remove = ["assistant", "Assistant", "ASSISTANT"]
    for prefix in prefixes_to_remove:
        if answer.startswith(prefix):
            answer = answer[len(prefix):].strip()
            if answer.startswith(":"):
                answer = answer[1:].strip()

    return answer

#new CODE

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from src.utils import parse_output

def load_model(model_name: str):
    hf_model_name = {
        "phi-4-mini": "microsoft/Phi-4-mini-instruct",
        "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
        "qwen-2.5": "Qwen/Qwen2.5-7B-Instruct",
        "deepseek-7b": "deepseek-ai/deepseek-coder-7b-instruct-v1.5",
        "llama-3.2": "meta-llama/Llama-3.2-3B-Instruct",
        "gemma-2": "google/gemma-2-9b-it"
    }.get(model_name, model_name)

    tokenizer = AutoTokenizer.from_pretrained(hf_model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        hf_model_name,
        device_map="auto",
        torch_dtype="auto",
        trust_remote_code=True,
    )
    # create one pipeline and reuse it
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer
    )
    return model, tokenizer, pipe


def run_classification(pipe, prompt, max_new_tokens=64):
    """Single-prompt (backward compatible)."""
    output = pipe(
        prompt,
        max_new_tokens=max_new_tokens,
       # temperature=0.0,
        do_sample=False,
        return_full_text=False,
    )[0]['generated_text']
    label, confidence, rationale = parse_output(output)
    return label, confidence, rationale


def run_classification_batch(pipe, prompts, max_new_tokens=64):
    """New: batched prompts."""
    outs = pipe(
        prompts,
        max_new_tokens=max_new_tokens,
        #temperature=0.0,
        do_sample=False,
        return_full_text=False,
    )
    # outs is List[List[Dict]] when input is a list
    texts = []
    for item in outs:
        if isinstance(item, list):
            texts.append(item[0]["generated_text"])
        else:
            texts.append(item["generated_text"])
    #print(f"Model output: {texts}" + "\n" + "-"*50)
    # parse all outputs
    return [parse_output(t) for t in texts]


# ## OLD CODE ###
# from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
# import torch
# from src.prompts import load_prompt, fill_prompt
# from src.utils import parse_output

# def load_model(model_name: str):
#     hf_model_name = {
#         "phi-4-mini": "microsoft/Phi-4-mini-instruct",
#         "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.1"
#     }.get(model_name, model_name)

#     tokenizer = AutoTokenizer.from_pretrained(hf_model_name, trust_remote_code=True)
#     model = AutoModelForCausalLM.from_pretrained(
#         hf_model_name,
#         device_map="auto",
#         torch_dtype="auto",
#         trust_remote_code=True,
#     )
#     return model, tokenizer

# def run_classification(model, tokenizer, prompt):
#     pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)

#     output = pipe(
#         prompt,
#         max_new_tokens=64,
#         temperature=0.0,
#         do_sample=False,
#         return_full_text=False,
#     )[0]['generated_text']

#     print(f"Model output: {output}")
#     label, confidence, rationale = parse_output(output)
#     return label, confidence, rationale
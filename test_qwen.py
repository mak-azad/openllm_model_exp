from transformers import AutoModelForCausalLM, AutoTokenizer
import json

#model_name = "Qwen/Qwen2.5-3B-Instruct"
#model_name = "Qwen/Qwen2.5-7B-Instruct"  # ← change this to your model name
#model_name = "meta-llama/Llama-3.2-3B-Instruct"
model_name = "deepseek-ai/deepseek-coder-7b-instruct-v1.5"
#model_name = "mistralai/Mistral-7B-Instruct-v0.3"  # ← change this to your model name
#model_name = "google/gemma-2-9b-it"
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_name)

# ---- read and fill the prompt template ----
with open("prompts/qwen.txt") as f:
    template = json.load(f)


my_commit_msg= "Change the threshold to use 3rd SDP"
my_code_diff =  "@@ -1244,7 +1244,7 @@ RefinedAlignmentbtwnAnchors(int & cur, int & next, int & str, int & chromIndex,\n \tif (curGenomeEnd <= nextGenomeStart) {\n \t\tlong read_dist = nextReadStart - curReadEnd;\n \t\tlong genome_dist = nextGenomeStart - curGenomeEnd;\n-\t\tif (tinyOpts.RefineBySDP == true and min(read_dist, genome_dist) >= 500) {\n+\t\tif (tinyOpts.RefineBySDP == true and min(read_dist, genome_dist) >= 300) {\n \t\t\tGenomePairs BtwnPairs;\n \t\t\tvector<unsigned int> BtwnChain;\n \t\t\ttinyOpts.refineSpaceDiag = 30;\n"
    
#my_commit_msg = "Fix memory leak in data processing module"
# my_code_diff = """diff --git a/data_processor.py b/data_processor.py
# index 1234567..89abcde 100644
# --- a/data_processor.py
# +++ b/data_processor.py
# @@ -10,6 +10,7 @@ def process_data(data):
#      # Previous implementation had a memory leak
#      processed = []
#      for item in data:
#          processed.append(item * 2)  # Example operation
# +    # Fixed memory leak by using a generator
#      return processed
# """

# for qwen-2.5, and other models that use the text template
# template[1]["content"] = template[1]["content"].format(
#     commit_message=my_commit_msg,
#     diff=my_code_diff
# )

# for gemma-2, we need to use the chat template
template[1]["content"] = template[1]["content"].format(
    commit_message=my_commit_msg,
    diff=my_code_diff
)


text = tokenizer.apply_chat_template(template, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([text], return_tensors="pt").to(model.device)
generated = model.generate(**inputs, max_new_tokens=128)
reply = tokenizer.batch_decode(generated[:, inputs.input_ids.shape[-1]:], skip_special_tokens=True)[0]

print(reply)  # ← should be the fenced JSON object
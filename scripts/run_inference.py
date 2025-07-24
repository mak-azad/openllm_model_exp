import argparse
import json
from tqdm import tqdm
import yaml

from src.inference import load_model, run_classification_batch, run_classification
from src.utils import load_jsonl
from src.prompts import load_prompt, fill_prompt


def main():
    parser = argparse.ArgumentParser(description="Run inference on commit data.")
    parser.add_argument("--model", required=True, help="Model key (e.g., phi-4-mini)")
    parser.add_argument("--input", required=True, help="Input JSONL file path.")
    parser.add_argument("--output", required=True, help="Output JSONL file path.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for generation.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    data = load_jsonl(args.input)

    # load config for prompt
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    model_cfg = config["models"][args.model]
    prompt_path = model_cfg["prompt_file"]
    template_kind = model_cfg.get("template_kind", "plain")

    if not prompt_path:
        raise ValueError(f"No prompt file specified for model {args.model}")

    prompt_template = load_prompt(prompt_path)
    print (f"Loaded prompt template from {prompt_path} with kind {template_kind}")
    # force list[dict] if we're in chat mode but got a string
    if template_kind == "chat" and isinstance(prompt_template, str):
        prompt_template = json.loads(prompt_template)
    
    # model/tokenizer/pipe
    model, tokenizer, pipe = load_model(args.model)
    print(f"Loaded model {args.model} with tokenizer {tokenizer.name_or_path}")
    is_chat_file = template_kind == "chat" and isinstance(prompt_template, list)
    def build_prompt(rec):
        if is_chat_file:
            # prompt_template is a list[dict]; fill placeholders then apply_chat_template
            import copy
            msgs = copy.deepcopy(prompt_template)
            for m in msgs:
                if "content" in m:
                    m["content"] = m["content"].format(
                        commit_message=rec['commit_message'],
                        diff=rec['code_diff']
                    )
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            return fill_prompt(prompt_template, rec['commit_message'], rec['code_diff'])

    # batching helper
    def chunk(seq, size):
        for i in range(0, len(seq), size):
            yield seq[i:i + size]

    with open(args.output, "w") as fout:
        for batch in tqdm(chunk(data, args.batch_size), total=(len(data)+args.batch_size-1)//args.batch_size):
            # print message to report progress
            print(f"Processing batch of {len(batch)} records... out of {len(data)} total records.")
            prompts = [build_prompt(r) for r in batch]

            # run batched inference
            parsed = run_classification_batch(pipe, prompts, max_new_tokens=args.max_new_tokens)

            for rec, (label, confidence, rationale) in zip(batch, parsed):
                out = {
                    "commit_url": rec.get("commit_url"),
                    "label": label,
                    "confidence": confidence,
                    "ground_truth": rec.get("target"),
                    "rationale": rationale,
                    "message": rec.get("commit_message"),
                    "diff": rec.get("code_diff"),
                }
                fout.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()






# ## old code ##



# import argparse
# import pandas as pd
# from tqdm import tqdm
# from src.inference import load_model, run_classification
# from src.utils import load_jsonl, save_results_csv
# import yaml
# from src.prompts import load_prompt, fill_prompt
# import json


# def main():
#     parser = argparse.ArgumentParser(description="Run inference on commit data.")
#     parser.add_argument("--model", type=str, required=True, help="Model name (e.g., phi-4-mini, mistral-7b)")
#     parser.add_argument("--input", type=str, required=True, help="Input JSONL file path.")
#     parser.add_argument("--output", type=str, required=True, help="Output CSV file path.")
#     args = parser.parse_args()

#     data = load_jsonl(args.input)
#     model, tokenizer = load_model(args.model)
#     print(f"Loaded model {args.model} with tokenizer {tokenizer.name_or_path}")
    
#     # load config for prompt
#     with open("config.yaml", "r") as f:
#         config = yaml.safe_load(f)  
#     model_cfg = config["models"][args.model]
#     prompt_path = model_cfg["prompt_file"]
#     if not prompt_path:
#         raise ValueError(f"No prompt file specified for model {args.model}")
#     # load prompt template  
#     prompt_template = load_prompt(prompt_path)
    

#     results = []
#     for rec in tqdm(data):
#         # fill the prompt with commit message and diff
#         prompt = fill_prompt(prompt_template, rec['commit_message'], rec['code_diff'])
#         label, confidence, rationale = run_classification(model, tokenizer, prompt)
#         results.append({
#             "commit_url": rec["commit_url"],
#             "label": label,
#             "confidence": confidence,
#             "ground_truth": rec["target"],
#             "rationale": rationale,
#             "message": rec["commit_message"],
#             "diff": rec["code_diff"],
          
#         })

#     #df = pd.DataFrame(results)
#     #save_results_csv(df, args.output)
    
#     with open(args.output, "w") as f:
#         for output in results:
#             f.write(json.dumps(output) + "\n")
#     f.close()
    

# if __name__ == "__main__":
#     main() 
def load_prompt(prompt_path: str) -> str:
    with open(prompt_path, "r") as f:
        return f.read()

def fill_prompt(prompt_template: str, commit_message: str, diff: str) -> str:
    return prompt_template.format(commit_message=commit_message, diff=diff)
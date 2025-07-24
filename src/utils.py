
# new code

import json
import re
import pandas as pd
from typing import Iterable, List, Dict, Any, Tuple, Optional

# ----------------------
# I/O helpers
# ----------------------

def load_jsonl(filepath: str) -> List[Dict[str, Any]]:
    """Load a .jsonl file as a list of dicts (skips blank lines)."""
    data: List[Dict[str, Any]] = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def write_jsonl(records: Iterable[Dict[str, Any]], path: str) -> None:
    """Stream a sequence of dicts to a JSONL file."""
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def save_results_csv(df: pd.DataFrame, filepath: str) -> None:
    """Save DataFrame to CSV."""
    df.to_csv(filepath, index=False)


def chunk(seq: List[Any], size: int):
    """Yield slices of seq with length <= size (for batch processing)."""
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


# ----------------------
# Parsing model output
# ----------------------

VALID_LABELS = {"performance-improving", "non-performance-improving"}


def parse_output(text: str) -> Tuple[str, Optional[int], Optional[str]]:
    """
    Parse LLM output expecting a JSON object like:
      {"label": "...", "confidence": 0-100, "rationale": "..."}
    Returns (label, confidence, rationale). On failure: ("unknown", None, None).
    """
    cleaned = text.strip()

    # Remove triple-backtick fences if present
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned, flags=re.S)
        cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.S)

    # 1) Direct JSON
    try:
        obj = json.loads(cleaned)
        return _extract_fields(obj)
    except Exception:
        pass

    # 2) First JSON-like block
    m = re.search(r"\{.*?\}", cleaned, flags=re.S)
    if m:
        block = m.group(0)
        fixed = _balance_braces(block)
        try:
            obj = json.loads(fixed)
            return _extract_fields(obj)
        except Exception:
            pass

    # 3) Regex fallback
    label = None
    conf = None
    rat = None

    rm = re.search(r"Rationale:\s*(.+)", cleaned, flags=re.I)
    if rm:
        rat = rm.group(1).strip()

    lm = re.search(r'"label"\s*:\s*"([^"]+)"', cleaned)
    if lm and lm.group(1) in VALID_LABELS:
        label = lm.group(1)

    cm = re.search(r'"confidence"\s*:\s*(\d+)', cleaned)
    if cm:
        try:
            conf = max(0, min(100, int(cm.group(1))))
        except ValueError:
            conf = None

    return label or "unknown", conf, rat


def _extract_fields(obj: dict) -> Tuple[str, Optional[int], Optional[str]]:
    label = obj.get("label")
    conf = obj.get("confidence")
    rat = obj.get("rationale")

    if label not in VALID_LABELS:
        label = "unknown"

    # Normalize confidence (int/float/str -> int 0-100)
    try:
        conf = max(0, min(100, int(float(conf))))
    except (TypeError, ValueError):
        conf = None

    rat = rat.strip() if isinstance(rat, str) else None
    return label, conf, rat


def _balance_braces(s: str) -> str:
    """If more '{' than '}', append missing '}' to the end."""
    opens = s.count('{')
    closes = s.count('}')
    if opens > closes:
        s += '}' * (opens - closes)
    return s


# ### OLD CODE # src/utils.py 

# import json
# import pandas as pd

# def load_jsonl(filepath):
#     """Load a .jsonl file as a list of dicts."""
#     data = []
#     with open(filepath, "r") as f:
#         for line in f:
#             data.append(json.loads(line))
#     return data

# def save_results_csv(df: pd.DataFrame, filepath: str):
#     """Save DataFrame to CSV."""
#     df.to_csv(filepath, index=False)

# import re
# from typing import Tuple, Optional

# VALID_LABELS = {"performance-improving", "non-performance-improving"}


# #VALID_LABELS = {"performance-improving", "non-performance-improving"}

# def parse_output(text: str) -> Tuple[str, Optional[int], Optional[str]]:
#     """
#     Returns (label, confidence, rationale).
#     If parsing fails, label='unknown', confidence=None, rationale=None.
#     """

#     cleaned = text.strip()

#     # Remove triple backticks fences if present
#     if cleaned.startswith("```"):
#         cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned, flags=re.S)
#         cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.S)

#     # 1) Try direct JSON first
#     try:
#         obj = json.loads(cleaned)
#         return _extract_fields(obj)
#     except Exception:
#         pass

#     # 2) Find first JSON-like block
#     m = re.search(r"\{.*?\}", cleaned, flags=re.S)
#     if m:
#         block = m.group(0)
#         # Try to fix missing closing brace
#         fixed = _balance_braces(block)
#         try:
#             obj = json.loads(fixed)
#             return _extract_fields(obj)
#         except Exception:
#             pass

#     # 3) Regex for label/confidence if nothing else
#     label = None
#     conf = None
#     rat = None

#     # Rationale line (optional)
#     rm = re.search(r"Rationale:\s*(.+)", cleaned, flags=re.I)
#     if rm:
#         rat = rm.group(1).strip()

#     lm = re.search(r'"label"\s*:\s*"([^"]+)"', cleaned)
#     if lm and lm.group(1) in VALID_LABELS:
#         label = lm.group(1)

#     cm = re.search(r'"confidence"\s*:\s*(\d+)', cleaned)
#     if cm:
#         conf = max(0, min(100, int(cm.group(1))))

#     return label or "unknown", conf, rat

# def _extract_fields(obj: dict) -> Tuple[str, Optional[int], Optional[str]]:
#     label = obj.get("label")
#     conf = obj.get("confidence")
#     rat = obj.get("rationale")
#     if label not in VALID_LABELS:
#         label = "unknown"
#     if not isinstance(conf, (int, float)):
#         conf = None
#     else:
#         conf = max(0, min(100, int(conf)))
#     if isinstance(rat, str):
#         rat = rat.strip()
#     else:
#         rat = None
#     return label, conf, rat

# def _balance_braces(s: str) -> str:
#     # If more '{' than '}', add '}' at end
#     opens = s.count('{')
#     closes = s.count('}')
#     if opens > closes:
#         s += '}' * (opens - closes)
#     return s



# # def parse_output(output_text: str) -> Tuple[str, Optional[int]]:
# #     """
# #     Parses Phi-4-mini JSON response:
# #       {"label": "<performance-improving|non-performance-improving>", "confidence": <0-100>}
# #     Returns (label, confidence). If parsing fails, returns ("unknown", None).
# #     """

# #     # 1) Strip common wrappers (markdown fences, stray spaces)
# #     cleaned = output_text.strip()
# #     # Remove triple-backtick fences if present
# #     if cleaned.startswith("```"):
# #         cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)  # ```json or ```
# #         cleaned = re.sub(r"\s*```$", "", cleaned)

# #     # 2) Try direct JSON first
# #     try:
# #         obj = json.loads(cleaned)
# #         label = obj.get("label")
# #         conf = obj.get("confidence")
# #         if label in VALID_LABELS and isinstance(conf, (int, float)):
# #             conf_int = max(0, min(100, int(conf)))
# #             return label, conf_int
# #     except Exception:
# #         pass

# #     # 3) Fallback regex (handles extra text before/after JSON)
# #     regex = re.compile(
# #         r'\{\s*"label"\s*:\s*"(?P<label>performance-improving|non-performance-improving)"\s*,\s*"confidence"\s*:\s*(?P<conf>\d{1,3})\s*\}',
# #         re.IGNORECASE | re.DOTALL
# #     )
# #     m = regex.search(output_text)
# #     if m:
# #         label = m.group("label").lower()
# #         conf_int = int(m.group("conf"))
# #         conf_int = max(0, min(100, conf_int))
# #         return label, conf_int

# #     return "unknown", None
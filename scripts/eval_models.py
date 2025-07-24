#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

VALID_POS_LABELS = {"performance-improving", "performance_improving", "perf", "1", "true", "yes"}
VALID_NEG_LABELS = {"non-performance-improving", "non_performance_improving", "nonperf", "0", "false", "no"}

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    out = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                if line.startswith("{") and line.endswith("}"):
                    out.append(json.loads(line))
                else:
                    continue
    return out

def coerce_int(val, default=0, min_v=0, max_v=100):
    try:
        iv = int(float(val))
        return max(min_v, min(max_v, iv))
    except Exception:
        return default

def label_to_bin(label: Any) -> int:
    if label is None:
        return 0
    l = str(label).strip().lower()
    if "perf" in l and "non" not in l:
        return 1
    if l in VALID_POS_LABELS:
        return 1
    if l in VALID_NEG_LABELS:
        return 0
    return 0

def infer_model_name(filename: str) -> str:
    base = Path(filename).stem
    m = re.split(r"-results", base, maxsplit=1)
    return m[0] if m else base

def build_dataframe(files: Iterable[Path],
                    gt_col: str,
                    label_col: str,
                    conf_col: str,
                    url_col: str,
                    msg_col: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    wide, gt_series, msg_series, url_to_row = {}, {}, {}, {}

    for fp in files:
        model = infer_model_name(fp.name)
        data = load_jsonl(fp)
        for rec in data:
            url = rec.get(url_col) or rec.get("url") or rec.get("commit") or rec.get("id")
            gt = rec.get(gt_col)
            label = rec.get(label_col)
            conf = rec.get(conf_col, 0)

            pred_bin = label_to_bin(label)
            conf_int = coerce_int(conf, default=0)

            if url not in url_to_row:
                url_to_row[url] = len(url_to_row)
            row = url_to_row[url]

            if row not in wide:
                wide[row] = {}
            wide[row][f"{model}_pred"] = pred_bin
            wide[row][f"{model}_conf"] = conf_int
            wide[row]["commit_url"] = url

            if row not in gt_series and gt is not None:
                try:
                    gt_series[row] = int(gt)
                except Exception:
                    gt_series[row] = label_to_bin(gt)
            if row not in msg_series and msg_col in rec:
                msg_series[row] = rec[msg_col]

    per_dp_df = pd.DataFrame.from_dict(wide, orient="index")
    per_dp_df[gt_col] = pd.Series(gt_series)
    per_dp_df[msg_col] = pd.Series(msg_series)

    base_cols = ["commit_url", gt_col, msg_col]
    pred_cols = sorted([c for c in per_dp_df.columns if c.endswith("_pred")])
    conf_cols = sorted([c for c in per_dp_df.columns if c.endswith("_conf")])
    per_dp_df = per_dp_df[base_cols + pred_cols + conf_cols]

    rows = []
    y_true = per_dp_df[gt_col].astype(int)
    for pc in pred_cols:
        model = pc[:-5]
        y_pred = per_dp_df[pc].astype(int).fillna(0)
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
        rows.append({
            "model": model,
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "Precision": precision, "Recall": recall, "F1": f1,
            "Support_Positive": int((y_true == 1).sum()),
            "Support_Negative": int((y_true == 0).sum()),
            "N_total": int(len(y_true))
        })
    summary_df = pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)
    return per_dp_df, summary_df

def create_fp_fn_sheets(per_dp_df: pd.DataFrame, gt_col: str) -> Dict[str, pd.DataFrame]:
    sheets = {}
    y_true = per_dp_df[gt_col].astype(int)
    pred_cols = [c for c in per_dp_df.columns if c.endswith("_pred")]
    for pc in pred_cols:
        model = pc[:-5]
        y_pred = per_dp_df[pc].astype(int).fillna(0)
        fp_mask = (y_true == 0) & (y_pred == 1)
        fn_mask = (y_true == 1) & (y_pred == 0)
        fp_df = per_dp_df.loc[fp_mask, ["commit_url", gt_col, pc, f"{model}_conf", "message"]].copy()
        fn_df = per_dp_df.loc[fn_mask, ["commit_url", gt_col, pc, f"{model}_conf", "message"]].copy()
        fp_df.rename(columns={pc: "pred"}, inplace=True)
        fn_df.rename(columns={pc: "pred"}, inplace=True)
        sheets[f"{model}_FP"] = fp_df
        sheets[f"{model}_FN"] = fn_df
    return sheets

def majority_vote(per_dp_df: pd.DataFrame, gt_col: str, min_agree: int = 2) -> pd.Series:
    pred_cols = [c for c in per_dp_df.columns if c.endswith("_pred")]
    preds = per_dp_df[pred_cols]
    pos_votes = preds.sum(axis=1, skipna=True)
    n_models = preds.notna().sum(axis=1)
    neg_votes = n_models - pos_votes

    ens = pd.Series(index=per_dp_df.index, dtype=int)
    ens[(pos_votes >= min_agree) & (pos_votes > neg_votes)] = 1
    ens[(neg_votes >= min_agree) & (neg_votes > pos_votes)] = 0

    undecided = ens.isna()
    strict_majority = (pos_votes >= (n_models / 2.0))
    ens[undecided] = strict_majority[undecided].astype(int)

    return ens.fillna(0).astype(int)

def confidence_weighted_vote(per_dp_df: pd.DataFrame,
                             conf_suffix: str = "_conf",
                             pred_suffix: str = "_pred",
                             normalize: bool = True) -> pd.Series:
    pred_cols = [c for c in per_dp_df.columns if c.endswith(pred_suffix)]
    conf_cols = [c for c in per_dp_df.columns if c.endswith(conf_suffix)]
    pred_cols.sort(); conf_cols.sort()

    preds = per_dp_df[pred_cols].fillna(0).astype(float)
    confs = per_dp_df[conf_cols].fillna(0).astype(float)
    if normalize:
        confs = confs / 100.0

    model_map = {}
    for pc in pred_cols:
        stem = pc[:-len(pred_suffix)]
        cc = f"{stem}{conf_suffix}"
        if cc in confs.columns:
            model_map[stem] = (pc, cc)

    pos_scores = pd.Series(0.0, index=per_dp_df.index)
    neg_scores = pd.Series(0.0, index=per_dp_df.index)
    for stem, (pc, cc) in model_map.items():
        p = preds[pc]
        w = confs[cc]
        pos_scores += w * p
        neg_scores += w * (1 - p)

    return (pos_scores > neg_scores).astype(int)

def add_ensemble_results(per_dp_df: pd.DataFrame, gt_col: str, name: str, ens_pred: pd.Series) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    per_dp_df[name] = ens_pred.astype(int)
    y_true = per_dp_df[gt_col].astype(int)
    y_pred = ens_pred.astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    row = {
        "model": name,
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Precision": precision, "Recall": recall, "F1": f1,
        "Support_Positive": int((y_true == 1).sum()),
        "Support_Negative": int((y_true == 0).sum()),
        "N_total": int(len(y_true))
    }

    fp_mask = (y_true == 0) & (y_pred == 1)
    fn_mask = (y_true == 1) & (y_pred == 0)
    fp_df = per_dp_df.loc[fp_mask, ["commit_url", gt_col, name, "message"]].copy()
    fn_df = per_dp_df.loc[fn_mask, ["commit_url", gt_col, name, "message"]].copy()

    extra = {f"{name}_FP": fp_df, f"{name}_FN": fn_df}
    return pd.DataFrame([row]), extra

def add_conf_weighted_results(per_dp_df: pd.DataFrame, gt_col: str,
                              name: str = "ensemble_conf_weighted",
                              normalize: bool = True):
    ens_pred = confidence_weighted_vote(per_dp_df, normalize=normalize)
    return add_ensemble_results(per_dp_df, gt_col, name, ens_pred)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, type=Path)
    ap.add_argument("--out-xlsx", default="results_eval.xlsx", type=Path)
    ap.add_argument("--out-summary-csv", default="model_summary.csv", type=Path)
    ap.add_argument("--gt-col", default="ground_truth")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--conf-col", default="confidence")
    ap.add_argument("--url-col", default="commit_url")
    ap.add_argument("--msg-col", default="message")
    ap.add_argument("--min-agree", type=int, default=2)
    ap.add_argument("--conf-normalize", action="store_true", default=True)
    args = ap.parse_args()

    files = sorted(args.input_dir.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"No .jsonl files found in {args.input_dir}")

    per_dp_df, summary_df = build_dataframe(
        files,
        gt_col=args.gt_col,
        label_col=args.label_col,
        conf_col=args.conf_col,
        url_col=args.url_col,
        msg_col=args.msg_col,
    )

    maj_row, maj_sheets = add_ensemble_results(
        per_dp_df, args.gt_col, "ensemble_majority",
        majority_vote(per_dp_df, args.gt_col, args.min_agree)
    )
    summary_df = pd.concat([summary_df, maj_row], ignore_index=True)

    cw_row, cw_sheets = add_conf_weighted_results(
        per_dp_df, args.gt_col, "ensemble_conf_weighted", normalize=args.conf_normalize
    )
    summary_df = pd.concat([summary_df, cw_row], ignore_index=True)

    extra_sheets = create_fp_fn_sheets(per_dp_df, gt_col=args.gt_col)
    extra_sheets.update(maj_sheets)
    extra_sheets.update(cw_sheets)

    summary_df.to_csv(args.out_summary_csv, index=False)
    with pd.ExcelWriter(args.out_xlsx, engine="xlsxwriter") as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        per_dp_df.to_excel(writer, sheet_name="all_preds", index=False)
        for name, df in extra_sheets.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)

if __name__ == "__main__":
    main()
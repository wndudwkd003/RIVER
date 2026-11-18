import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, roc_auc_score


def binary_metrics(labels, probability):
    labels, probability = np.asarray(labels), np.asarray(probability)
    prediction = probability > .5
    out = {"accuracy": float(accuracy_score(labels, prediction)),
           "macro_f1": float(f1_score(labels, prediction, average="macro", labels=[0, 1], zero_division=0)),
           "confusion_matrix": confusion_matrix(labels, prediction, labels=[0, 1]).tolist(), "samples": len(labels)}
    if len(np.unique(labels)) == 2:
        out.update(roc_auc=float(roc_auc_score(labels, probability)), average_precision=float(average_precision_score(labels, probability)))
    return out


def evaluate_rows(rows, probability):
    result = binary_metrics([r["label"] for r in rows], probability)
    categories = {r.get("category") for r in rows}
    if "true" in categories:
        for name, allowed in (("ooc", {"true", "out-of-context", "ooc"}),
                              ("miscaptioned", {"true", "miscaptioned"})):
            ids = [i for i, r in enumerate(rows) if r.get("category", "").lower() in allowed]
            if ids and any(rows[i]["label"] for i in ids):
                result[name] = binary_metrics([rows[i]["label"] for i in ids], np.asarray(probability)[ids])
        result["category_accuracy"] = {c: float(np.mean([(probability[i] > .5) == r["label"] for i, r in enumerate(rows) if r.get("category") == c]))
                                       for c in sorted(categories - {None})}
    return result

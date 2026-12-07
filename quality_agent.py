"""Read-only quality review agent with structured routing and local tools."""
import argparse
import csv
import json
from pathlib import Path


def validation_tool(artifacts):
    report = json.loads((artifacts / "validation.json").read_text(encoding="utf-8"))
    return {key: value for key, value in report.items() if key != "groups"}


def group_tool(artifacts, field, value):
    report = json.loads((artifacts / "validation.json").read_text(encoding="utf-8"))
    for group in report["groups"]:
        if (group["field"], group["value"]) == (field, value):
            missing = [label for label, count in group["support_by_class"].items() if count == 0]
            return {"model": report["prediction_model"], **group, "missing_classes": missing}
    raise ValueError(f"No validation group matching {field}={value}")


def prediction_tool(artifacts, product_id):
    with (artifacts / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["PRODUCT_ID"] == product_id:
                return {
                    "id": product_id,
                    "line": row["LINE"],
                    "product_code": row["PRODUCT_CODE"],
                    "label": int(row["Y_Class"]),
                    "scores": {str(i): float(row[f"p_{i}"]) for i in range(3)},
                }
    raise ValueError("No prediction matching the supplied product ID")


def review_tool(prediction, threshold):
    score = prediction["scores"][str(prediction["label"])]
    reasons = []
    if prediction["label"] in (0, 2):
        reasons.append("predicted_out_of_spec")
    if score < threshold:
        reasons.append("low_model_score")
    return {
        "status": "review_required" if reasons else "no_flag",
        "model_score": score,
        "threshold": threshold,
        "reasons": reasons,
    }


def run(args):
    evidence = validation_tool(args.artifacts)
    result = {
        "dataset": evidence["dataset"],
        "phase": evidence["phase"],
        "tool_trace": ["read_validation"],
    }
    if args.intent == "summary":
        result["validation"] = evidence
    elif args.intent == "group":
        result["validation_group"] = group_tool(args.artifacts, args.field, args.value)
        result["tool_trace"].append("read_group_metrics")
    else:
        prediction = prediction_tool(args.artifacts, args.id)
        result["prediction"] = prediction
        result["review"] = review_tool(prediction, args.threshold)
        result["tool_trace"].extend(["lookup_prediction", "apply_review_policy"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    routes = parser.add_subparsers(dest="intent", required=True)
    routes.add_parser("summary", help="Compare validation metrics")
    group = routes.add_parser("group", help="Review validation metrics for a line or product code")
    group.add_argument("field", choices=["LINE", "PRODUCT_CODE"])
    group.add_argument("value")
    product = routes.add_parser("product", help="Check a prediction and its review flags")
    product.add_argument("id")
    product.add_argument("--threshold", type=float, default=0.70)
    args = parser.parse_args()
    if args.intent == "product" and not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    try:
        print(json.dumps(run(args), indent=2, ensure_ascii=False))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

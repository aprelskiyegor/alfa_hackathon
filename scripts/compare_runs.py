"""Compare Ruzik reports only when inputs, split and metric are identical."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    reports = [json.loads((Path(run) / "report.json").read_text()) for run in args.runs]
    signatures = {(tuple(f["fingerprint"] for f in r["split"].get("folds", [r["split"]])),
                   r["split"]["input_fingerprint"], r["task"]["metric"], r["task"]["target"],
                   str(r['task'].get('positive_class')), r['config'].get('selection_score', 'fold_mean')) for r in reports}
    if len(signatures) != 1:
        parser.error("Разные данные, split, target или метрика: прямое сравнение некорректно")
    print("run\tmetric\tscore\tseconds\tllm_tokens\tstatus")
    for run, report in zip(args.runs, reports):
        score = report["best"]["score"] if report["best"] else report["fallback_metrics"][report["task"]["metric"]]
        print(f"{run}\t{report['task']['metric']}\t{score:.6f}\t{report['seconds']:.1f}\t{report['llm']['tokens']}\t{report['status']}")


if __name__ == "__main__":
    main()

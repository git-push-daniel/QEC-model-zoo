"""Compare lstm_sim with the zoo LSTM and MWPM on a Google dataset (run from the repo root).

    python QEC_model_zoo/analysis/compare_lstm_sim.py --dataset googled5

Prints overall accuracy / LER / inference time from the benchmark result files, and accuracy per
number of rounds. The per-round table also includes the decoders whose predictions Google ships
with the raw experiments (e.g. PyMatching, tensor network), scored on the zoo's test split.
Optionally saves a plot with --plot.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CROISSANT = {"googled3": "02_google_surface_d3", "googled5": "03_google_surface_d5",
             "googled25": "04_google_repetition_d25"}
GOOGLE_DECODERS = ["pymatching", "correlated_matching", "belief_matching", "tensor_network_contraction"]


def load_json(path: Path):
    return json.load(open(path)) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="googled5", choices=list(CROISSANT))
    parser.add_argument("--plot", action="store_true", help="save a per-round accuracy plot next to the results")
    args = parser.parse_args()
    tag = args.dataset

    results_dir, predictions_dir = Path("experiments/results"), Path("experiments/predictions")
    models = {
        # result files shipped with the repo (trained/timed by the zoo authors)
        "lstm (zoo, published)": (f"inference_full_decoders_sequence_models_{tag}", "lstm.json"),
        # the zoo's own LSTM checkpoint re-evaluated locally (gives per-shot predictions)
        "lstm (zoo, rerun here)": (f"inference_full_decoders_sequence_models_{tag}_local", "lstm.json"),
        "lstm_sim (sim only)": (f"inference_full_decoders_lstm_sim_{tag}_sim_only", "lstm_sim.json"),
        "lstm_sim": (f"inference_full_decoders_lstm_sim_{tag}", "lstm_sim.json"),
        "MWPM": (f"baseline_full_decoders_mwpm_{tag}", "MWPM.json"),
    }

    # ---- overall metrics from the benchmark result files
    print(f"\n{tag}: benchmark results (mean over repetitions)")
    rounds, y_true, per_round = None, None, {}
    for name, (folder, file) in models.items():
        result = load_json(results_dir / folder / file)
        if result is None:
            print(f"  {name:36s} not run yet")
            continue
        runs = list(result["metrics"].values())
        n_shots = len(result["predictions"]["y_gt"])
        acc = np.mean([r["accuracy"] for r in runs])
        ler = np.mean([r["ler"] for r in runs])
        t = np.mean([r.get("inference_time", np.nan) for r in runs]) / n_shots * 1e6
        print(f"  {name:36s} accuracy {acc:.4f}   LER/round {ler:.4f}   {t:6.2f} us/shot")

        predictions = load_json(predictions_dir / folder / file)
        if predictions is not None:
            rounds = np.asarray(result["predictions"]["rounds_per_shot"])
            y_true = np.asarray(result["predictions"]["y_gt"])
            y_pred = np.asarray(predictions["run_1"]["y_pred"]).ravel()
            per_round[name] = {int(r): np.mean(y_pred[rounds == r] == y_true[rounds == r]) for r in np.unique(rounds)}

    # ---- Google's shipped reference decoders on the same test split
    croissant = json.load(open(f"datasets/croissant/{CROISSANT[tag]}.json"))
    test_path = next(Path(d["contentUrl"].replace("\\", "/")) for d in croissant["distribution"]
                     if d["contentUrl"].replace("\\", "/").endswith("test.parquet"))
    available = pq.read_schema(test_path).names
    test = pd.read_parquet(test_path, columns=["stim_file", "shot_id", "logical_error", croissant["nRoundsColumn"]]
                           + (["source_shot_id"] if "source_shot_id" in available else []))
    index_col = "source_shot_id" if "source_shot_id" in test.columns else "shot_id"
    test["folder"] = test.stim_file.map(lambda p: Path(str(p).replace("\\", "/")).parent)
    for decoder in GOOGLE_DECODERS:
        correct, ok = [], True
        for folder, group in test.groupby("folder"):
            file = folder / f"obs_flips_predicted_by_{decoder}.01"
            if not file.exists():
                ok = False
                break
            pred = np.array(file.read_text().split(), dtype=int)
            group = group.assign(correct=pred[group[index_col].values] == group.logical_error.values)
            correct.append(group)
        if ok and correct:
            df = pd.concat(correct)
            overall = df.correct.mean()
            per_round[f"{decoder} (Google)"] = df.groupby(croissant["nRoundsColumn"]).correct.mean().to_dict()
            print(f"  {decoder + ' (Google)':36s} accuracy {overall:.4f}   (reference, shipped with the raw data)")

    # ---- per-round table
    if per_round:
        table = pd.DataFrame(per_round).sort_index()
        table.index = table.index.astype(int)
        table.index.name = "num_rounds"
        print("\nAccuracy per num_rounds (the zoo's column; = QEC rounds + 1, e.g. 2 means 1 round):")
        print(table.round(4).to_string())
        if args.plot:
            import matplotlib.pyplot as plt
            ax = table.plot(marker="o", figsize=(8, 5), title=f"{tag}: accuracy per number of rounds")
            ax.set_xlabel("rounds"); ax.set_ylabel("accuracy")
            out = results_dir / f"inference_full_decoders_lstm_sim_{tag}" / "comparison_per_round.png"
            plt.savefig(out, dpi=150, bbox_inches="tight")
            print(f"\nSaved plot to {out}")


if __name__ == "__main__":
    main()

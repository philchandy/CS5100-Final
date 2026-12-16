import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import torch

from student_project.ablation import run_ablation_benchmark, evaluate_model
from student_project.feature_selection import run_feature_selection
from student_project.transformer import prepare_transformer, train_model


def run_nn(
        outer_train_raw: pd.DataFrame,
        outer_test_raw: pd.DataFrame,
        y_outer_train,
        y_outer_test,
        selected_features,
        seeds: tuple[int, ...] = (42, 100, 2, 78, 1999),
        batch_size: int = 32,
        threshold: float = 0.5,
        **train_kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    '''
    Train and evaluate TabularTransformer across 5 seeds (varying both inner split
    and model/training randomness) on fixed outer test set.
    '''

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    per_seed_rows = []

    #train and evaluate one model per seed on the fixed outer test set
    for seed in seeds:
        #prepare inner train/validation split and fixed outer test tensors
        train_loader, (X_val_t, y_val_t), (X_test_t, y_test_t), pos_weight = prepare_transformer(
            outer_train_raw=outer_train_raw,
            outer_test_raw=outer_test_raw,
            y_outer_train=y_outer_train,
            y_outer_test=y_outer_test,
            selected_features=selected_features,
            val_size=0.2,
            split_seed=seed,
            batch_size=batch_size,
        )

        model, info = train_model(
            train_loader=train_loader,
            val_data=(X_val_t, y_val_t),
            num_features = len(selected_features),
            pos_weight=pos_weight,
            seed=seed,
            **train_kwargs,
        )

        test_x, test_y = X_test_t, y_test_t
        model.eval()
        with torch.no_grad():
            logits, _ = model(test_x.to(device))
            probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)
        metrics = evaluate_model(test_y.cpu().numpy().ravel(), probs, threshold=threshold)
        per_seed_rows.append({"seed": seed, **info, **metrics})

    per_seed_df = pd.DataFrame(per_seed_rows)

    #aggregate mean and standard deviation 
    metric_keys = [key for key in per_seed_df.columns if key not in {"seed", *info.keys()}]
    #build a summary row with mean and standard deviation for each metric
    summary_row = {
        "model": f"FT-Transformer (K={len(selected_features)}, 5-seed mean)",
        "n_features": len(selected_features),
    }
    #format each metric as mean +/- standard deviation for the comparison table
    for key in metric_keys:
        mean_val = float(per_seed_df[key].mean())
        std_val = float(per_seed_df[key].std())
        summary_row[key] = mean_val
        summary_row[f"{key}_std"] = std_val
        summary_row[f"{key}_fmt"] = f"{mean_val:.3f} +/- {std_val:.3f}"
    return per_seed_df, pd.DataFrame([summary_row])

def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(project_root, "datasets", "student-mat.csv")
    df = pd.read_csv(dataset_path, sep=";")

    (
        selected_features,
        importance_table,
        per_k_scores,
        outer_train_raw,
        outer_test_raw,
        y_outer_train,
        y_outer_test,
    ) = run_feature_selection(df)

    ablation_df = run_ablation_benchmark(
        outer_train_raw,
        outer_test_raw,
        y_outer_train,
        y_outer_test,
        selected_features,
    )

    #give baseline models a matching "_fmt" point estimate, no +/-,
    #so they display cleanly alongside the Transformer's mean +/- std
    for key in ("roc_auc", "average_precision", "precision", "recall", "f1"):
        ablation_df[f"{key}_fmt"] = ablation_df[key].map(lambda v: f"{v:.3f}")

    per_seed_df, branch_b_summary_df = run_nn(
        outer_train_raw,
        outer_test_raw,
        y_outer_train,
        y_outer_test,
        selected_features,
    )

    final_comparison_df = pd.concat([ablation_df, branch_b_summary_df], ignore_index=True)

    fmt_cols = [col for col in final_comparison_df.columns if col.endswith("_fmt")]
    report_df = final_comparison_df[["model", "n_features", *fmt_cols]]

    print("\n=== Per-Seed Transformer Results ===")
    print(per_seed_df.to_markdown(index=False))

    print("\n=== Final 6-Model Comparison Table (Outer Test Set) ===")
    print(report_df.to_markdown(index=False))

    per_seed_df.to_csv("per_seed_results.csv", index=False)
    final_comparison_df.to_csv("final_comparison.csv", index=False)

if __name__ == "__main__":
    main()
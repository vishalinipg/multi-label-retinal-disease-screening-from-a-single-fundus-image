import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

# Reuse exact model/loader definitions from scripts/run_ablation_and_calibration.py
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
import run_ablation_and_calibration as rac  # noqa: E402

OUT_JSON = ROOT_DIR / "results" / "bootstrap_cis_and_matrix.json"
OUT_FIG = ROOT_DIR / "results" / "figures" / "ablation" / "learned_label_context_matrix.png"


def bootstrap_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n, c = y_true.shape
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        aucs = []
        for j in range(c):
            yt = y_true[idx, j]
            if len(np.unique(yt)) > 1:
                aucs.append(roc_auc_score(yt, y_prob[idx, j]))
        if len(aucs) == c:
            scores.append(float(np.mean(aucs)))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def patient_clustered_bootstrap_auc_ci(
    y_true: np.ndarray, y_prob: np.ndarray, patient_ids: np.ndarray, n_boot: int = 1000, seed: int = 42
):
    rng = np.random.default_rng(seed)
    uniq_pids = np.unique(patient_ids)
    pid_to_idx = {pid: np.where(patient_ids == pid)[0] for pid in uniq_pids}
    n_p = len(uniq_pids)
    c = y_true.shape[1]
    scores = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq_pids, size=n_p, replace=True)
        idx = np.concatenate([pid_to_idx[p] for p in sampled])
        aucs = []
        for j in range(c):
            yt = y_true[idx, j]
            if len(np.unique(yt)) > 1:
                aucs.append(roc_auc_score(yt, y_prob[idx, j]))
        if len(aucs) == c:
            scores.append(float(np.mean(aucs)))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def extract_and_plot_matrix():
    ckpt = torch.load(rac.MODELS_DIR / "efficientnet_b4_cbam.pt", map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    M = sd["head.label_adj"].numpy()
    A = 1.0 / (1.0 + np.exp(-M))
    alpha = float(sd["head.alpha"].item())

    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=180)
    im = ax.imshow(A, cmap="Blues", vmin=0.45, vmax=0.70)
    ax.set_xticks(range(len(rac.DISEASE_COLS)))
    ax.set_yticks(range(len(rac.DISEASE_COLS)))
    ax.set_xticklabels(rac.DISEASE_COLS, fontsize=9)
    ax.set_yticklabels(rac.DISEASE_COLS, fontsize=9)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            ax.text(j, i, f"{A[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if A[i, j] > 0.60 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="A = σ(M)")
    ax.set_title(f"Learned Label-Context Matrix A = σ(M)\nEfficientNet-B4+CBAM+LCH (α = {alpha:.4f})",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    return {
        "alpha": round(alpha, 4),
        "diag_mean": round(float(np.diag(A).mean()), 4),
        "off_diag_mean": round(float(A[~np.eye(A.shape[0], dtype=bool)].mean()), 4),
        "min": round(float(A.min()), 4),
        "max": round(float(A.max()), 4),
        "matrix_A": [[round(float(x), 4) for x in row] for row in A],
    }


def main():
    print("Extracting learned matrix A = σ(M)...")
    mat_info = extract_and_plot_matrix()
    print(f"  alpha={mat_info['alpha']} | diag_mean={mat_info['diag_mean']} | "
          f"off_diag_mean={mat_info['off_diag_mean']} | range=[{mat_info['min']}, {mat_info['max']}]")

    _, _, _, dl_te = rac.build_rfmid_loaders(img_size=224, batch_size=16)
    dl_od = rac.build_odir_loader(img_size=224, batch_size=16)
    od_pids = pd.read_csv(rac.ODIR_CSV, encoding="utf-8-sig")["ID"].values

    ckpts = [
        ("ResNet-50", rac.MODELS_DIR / "resnet50.pt"),
        ("DenseNet-121", rac.MODELS_DIR / "densenet121.pt"),
        ("Swin Transformer", rac.MODELS_DIR / "swin_tiny.pt"),
        ("EfficientNet-B4+CBAM", rac.MODELS_DIR / "efficientnet_b4_cbam.pt"),
    ]
    ci_results = {}
    for name, path in ckpts:
        print(f"Computing bootstrap 95% CIs for {name}...")
        m = rac.build_existing_model(name).to(rac.DEVICE)
        sd = torch.load(path, map_location=rac.DEVICE, weights_only=False)
        m.load_state_dict(sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd)

        y_te, p_te = rac.predict_fp32(m, dl_te)
        y_od, p_od = rac.predict_fp32(m, dl_od)
        p_od_sub = p_od[:, rac.ODIR_COL_IDX]

        rf_auc = float(np.mean([roc_auc_score(y_te[:, j], p_te[:, j]) for j in range(y_te.shape[1])]))
        od_auc = float(np.mean([roc_auc_score(y_od[:, j], p_od_sub[:, j]) for j in range(y_od.shape[1])]))
        rf_lo, rf_hi = bootstrap_auc_ci(y_te, p_te, n_boot=1000, seed=42)
        od_lo, od_hi = patient_clustered_bootstrap_auc_ci(y_od, p_od_sub, od_pids, n_boot=1000, seed=42)
        ci_results[name] = {
            "rfmid_auc": round(rf_auc, 4),
            "rfmid_95ci": [rf_lo, rf_hi],
            "odir_auc": round(od_auc, 4),
            "odir_clustered_95ci": [od_lo, od_hi],
        }
        print(f"  RFMiD: {rf_auc:.4f} [{rf_lo:.4f}, {rf_hi:.4f}] | "
              f"ODIR (patient-clustered): {od_auc:.4f} [{od_lo:.4f}, {od_hi:.4f}]")

    payload = {
        "n_bootstrap": 1000,
        "learned_matrix_224": mat_info,
        "bootstrap_cis_224": ci_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved: {OUT_JSON} and {OUT_FIG}")


if __name__ == "__main__":
    main()

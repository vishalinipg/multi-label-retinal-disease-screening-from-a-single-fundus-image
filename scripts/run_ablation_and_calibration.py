import argparse
import json
import os
import random
import time
from pathlib import Path

import albumentations as A
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

# ── Paths & Constants (matching notebook.ipynb identically) ──────────────────
ROOT_DIR = Path.cwd().resolve()
RFMID_DIR = ROOT_DIR / "datasets" / "rfmid"
RFMID_TRAIN_CSV = RFMID_DIR / "Training_set" / "RFMiD_Training_Labels.csv"
RFMID_VAL_CSV = RFMID_DIR / "Validation_set" / "RFMiD_Validation_Labels.csv"
RFMID_TEST_CSV = RFMID_DIR / "Test_set" / "RFMiD_Testing_Labels.csv"

RFMID_TRAIN_IMG_DIR = RFMID_DIR / "Training_set" / "Training"
RFMID_VAL_IMG_DIR = RFMID_DIR / "Validation_set" / "Validation"
RFMID_TEST_IMG_DIR = RFMID_DIR / "Test_set" / "Test"

ODIR_DIR = ROOT_DIR / "datasets" / "odir_5k"
ODIR_CSV = ODIR_DIR / "full_df.csv"
ODIR_PREPROCESSED_IMG_DIR = ODIR_DIR / "preprocessed_images"

MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
OUT_JSON = RESULTS_DIR / "ablation_and_calibration.json"
CAL_FIG_DIR = RESULTS_DIR / "figures" / "calibration"
ABL_FIG_DIR = RESULTS_DIR / "figures" / "ablation"

DISEASE_COLS = ["DR", "ARMD", "MH", "DN", "MYA", "ODC"]
ODIR_DIRECT_MAP = {"DR": "D", "ARMD": "A", "MYA": "M", "ODC": "G"}
ODIR_DIRECT_COLS = list(ODIR_DIRECT_MAP.keys())
ODIR_COL_IDX = [DISEASE_COLS.index(k) for k in ODIR_DIRECT_COLS]
ODIR_TARGET_COLS = [ODIR_DIRECT_MAP[k] for k in ODIR_DIRECT_COLS]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DROPOUT_RATE = 0.3
POS_WEIGHT_CAP = 10.0
LR = 1e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 12
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json_update(section: str, data):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {}
    if OUT_JSON.exists():
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            payload = json.load(f)
    payload[section] = data
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


# ── Transforms & Dataset ─────────────────────────────────────────────────────
def get_train_transforms(img_size: int):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.RandomRotate90(p=0.3),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02, p=0.5),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms(img_size: int):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def _resolve_rfmid_img_dir(candidate: Path, split_name: str, img_size: int) -> Path:
    cache_dir = ROOT_DIR / "datasets" / f"cache_{img_size}" / "rfmid" / split_name
    if cache_dir.exists() and any(cache_dir.glob("*.jpg")):
        return cache_dir
    if candidate.exists() and any(candidate.glob("*.png")):
        return candidate
    if candidate.parent.exists() and any(candidate.parent.glob("*.png")):
        return candidate.parent
    raise FileNotFoundError(f"Could not find RFMiD PNGs in {candidate}")


def ensure_cache_380():
    splits = [
        ("train", RFMID_TRAIN_CSV, RFMID_TRAIN_IMG_DIR),
        ("val", RFMID_VAL_CSV, RFMID_VAL_IMG_DIR),
        ("test", RFMID_TEST_CSV, RFMID_TEST_IMG_DIR),
    ]
    for split_name, csv_path, raw_dir in splits:
        out_dir = ROOT_DIR / "datasets" / "cache_380" / "rfmid" / split_name
        src_dir = raw_dir if (raw_dir.exists() and any(raw_dir.glob("*.png"))) else raw_dir.parent
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        if out_dir.exists() and len(list(out_dir.glob("*.jpg"))) >= len(df):
            print(f"[cache_380] {split_name}: already complete ({len(df)} images)")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[cache_380] Building {split_name} ({len(df)} images) from {src_dir}...")
        t0 = time.time()
        for img_id in df["ID"].astype(str).str.strip():
            dst = out_dir / f"{img_id}.jpg"
            if dst.exists():
                continue
            src = None
            for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG"):
                cand = src_dir / f"{img_id}{ext}"
                if cand.exists():
                    src = cand
                    break
            if src is None:
                raise FileNotFoundError(f"Missing raw image for ID={img_id} in {src_dir}")
            img = cv2.imread(str(src))
            if img is None:
                raise ValueError(f"Failed to read {src}")
            resized = cv2.resize(img, (380, 380), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        print(f"[cache_380] {split_name} done in {time.time() - t0:.1f}s")


class RetinalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: Path, label_cols: list[str],
                 transforms=None, filename_col: str | None = None, id_col: str = "ID"):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.label_cols = label_cols
        self.transforms = transforms
        self.filename_col = filename_col
        self.id_col = id_col

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, row: pd.Series) -> Path:
        if self.filename_col is not None:
            p = self.img_dir / str(row[self.filename_col]).strip()
            if p.exists():
                return p
            raise FileNotFoundError(f"Missing ODIR image: {p}")
        img_id = str(row[self.id_col]).strip()
        for ext in (".jpg", ".png", ".jpeg", ".PNG", ".JPG"):
            p = self.img_dir / f"{img_id}{ext}"
            if p.exists():
                return p
        raise FileNotFoundError(f"Missing RFMiD image ID={img_id} in {self.img_dir}")

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        p = self._resolve_path(row)
        img = cv2.imread(str(p))
        if img is None:
            raise ValueError(f"Failed to read image: {p}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transforms is not None:
            img = self.transforms(image=img)["image"]
        labels = torch.tensor([float(row[c]) for c in self.label_cols], dtype=torch.float32)
        return img, labels


def build_rfmid_loaders(img_size: int, batch_size: int):
    df_tr = pd.read_csv(RFMID_TRAIN_CSV, encoding="utf-8-sig")
    df_vl = pd.read_csv(RFMID_VAL_CSV, encoding="utf-8-sig")
    df_te = pd.read_csv(RFMID_TEST_CSV, encoding="utf-8-sig")
    tr_dir = _resolve_rfmid_img_dir(RFMID_TRAIN_IMG_DIR, "train", img_size)
    vl_dir = _resolve_rfmid_img_dir(RFMID_VAL_IMG_DIR, "val", img_size)
    te_dir = _resolve_rfmid_img_dir(RFMID_TEST_IMG_DIR, "test", img_size)
    dl_tr = DataLoader(RetinalDataset(df_tr, tr_dir, DISEASE_COLS, get_train_transforms(img_size)),
                       batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    dl_vl = DataLoader(RetinalDataset(df_vl, vl_dir, DISEASE_COLS, get_val_transforms(img_size)),
                       batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    dl_te = DataLoader(RetinalDataset(df_te, te_dir, DISEASE_COLS, get_val_transforms(img_size)),
                       batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    return df_tr, dl_tr, dl_vl, dl_te


def build_odir_loader(img_size: int, batch_size: int):
    df_od = pd.read_csv(ODIR_CSV, encoding="utf-8-sig")
    ds_od = RetinalDataset(df_od, ODIR_PREPROCESSED_IMG_DIR, ODIR_TARGET_COLS,
                           transforms=get_val_transforms(img_size), filename_col="filename")
    return DataLoader(ds_od, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)


# ── Model Definitions (exact match with notebook.ipynb) ──────────────────────
class ChannelAttention(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        mid = max(in_channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_channels, bias=False),
        )

    def forward(self, x):
        avg_out = self.mlp(x.mean(dim=(2, 3)))
        max_out = self.mlp(x.amax(dim=(2, 3)))
        return x * torch.sigmoid(avg_out + max_out).unsqueeze(-1).unsqueeze(-1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg_map = x.mean(dim=1, keepdim=True)
        max_map = x.amax(dim=1, keepdim=True)
        return x * torch.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))


class CBAM(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel = ChannelAttention(in_channels, reduction=reduction)
        self.spatial = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x):
        return self.spatial(self.channel(x))


class LabelCorrelationHead(nn.Module):
    def __init__(self, n_classes: int, embed_dim: int = 256, dropout: float = DROPOUT_RATE):
        super().__init__()
        self.cls_proj = nn.Linear(embed_dim, n_classes)
        self.label_adj = nn.Parameter(torch.eye(n_classes) * 0.5)
        self.corr_gate = nn.Sequential(
            nn.Linear(n_classes, n_classes),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(n_classes, n_classes),
        )
        self.alpha = nn.Parameter(torch.tensor(0.2))

    def forward(self, feat):
        base_logits = self.cls_proj(feat)
        adj = torch.sigmoid(self.label_adj)
        corr = torch.matmul(torch.sigmoid(base_logits), adj)
        return base_logits + self.alpha * self.corr_gate(corr)


class EfficientNetB4Ablation(nn.Module):
    def __init__(self, n_classes: int = 6, use_cbam: bool = True, use_corr_head: bool = True,
                 pretrained: bool = True, dropout: float = DROPOUT_RATE):
        super().__init__()
        self.use_cbam = use_cbam
        self.use_corr_head = use_corr_head
        self.backbone = timm.create_model("efficientnet_b4", pretrained=pretrained, num_classes=0, global_pool="")
        ch = self.backbone.num_features
        self.cbam = CBAM(ch) if use_cbam else nn.Identity()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(ch, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = LabelCorrelationHead(n_classes, 256, dropout) if use_corr_head else nn.Linear(256, n_classes)

    def forward(self, x):
        f = self.backbone.forward_features(x)
        f = self.cbam(f)
        emb = self.proj(self.pool(f))
        return self.head(emb)


def build_existing_model(name: str, n_classes: int = 6):
    if name == "ResNet-50":
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(DROPOUT_RATE), nn.Linear(m.fc.in_features, 256),
                             nn.ReLU(inplace=True), nn.Dropout(DROPOUT_RATE), nn.Linear(256, n_classes))
        return m
    if name == "DenseNet-121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(DROPOUT_RATE), nn.Linear(m.classifier.in_features, 256),
                                     nn.ReLU(inplace=True), nn.Dropout(DROPOUT_RATE), nn.Linear(256, n_classes))
        return m
    if name == "Swin Transformer":
        bb = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=0, drop_rate=DROPOUT_RATE)
        return nn.Sequential(bb, nn.Dropout(DROPOUT_RATE), nn.Linear(bb.num_features, n_classes))
    if name == "EfficientNet-B4+CBAM":
        return EfficientNetB4Ablation(n_classes, use_cbam=True, use_corr_head=True, pretrained=False)
    raise ValueError(name)


def compute_pos_weights(df, label_cols, cap=POS_WEIGHT_CAP):
    n = len(df)
    return torch.tensor([min((n - float(df[c].sum())) / max(float(df[c].sum()), 1.0), cap) for c in label_cols],
                        dtype=torch.float32)


# ── Evaluation & Calibration Metrics ─────────────────────────────────────────
@torch.no_grad()
def predict_fp32(model, loader):
    model.eval()
    all_labels, all_probs = [], []
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE, non_blocking=True)
        logits = model(imgs)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())
    return np.concatenate(all_labels, axis=0), np.concatenate(all_probs, axis=0)


def compute_binary_ece_mce(y_true_1d: np.ndarray, y_prob_1d: np.ndarray, n_bins: int = 15):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob_1d, bins[1:-1], right=False)
    n = len(y_true_1d)
    ece = 0.0
    mce = 0.0
    bin_accs, bin_confs, bin_counts = [], [], []
    for b in range(n_bins):
        mask = bin_ids == b
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true_1d[mask].mean())
            conf = float(y_prob_1d[mask].mean())
            gap = abs(acc - conf)
            ece += (cnt / n) * gap
            mce = max(mce, gap)
        else:
            acc, conf = None, None
        bin_accs.append(acc)
        bin_confs.append(conf)
        bin_counts.append(cnt)
    return float(ece), float(mce), bin_accs, bin_confs, bin_counts


def compute_calibration_summary(y_true: np.ndarray, y_prob: np.ndarray, class_names: list[str], n_bins: int = 15):
    per_class = {}
    briers, eces, mces = [], [], []
    for i, c in enumerate(class_names):
        brier = float(np.mean((y_prob[:, i] - y_true[:, i]) ** 2))
        ece, mce, _, _, _ = compute_binary_ece_mce(y_true[:, i], y_prob[:, i], n_bins=n_bins)
        per_class[c] = {"brier": round(brier, 4), "ece": round(ece, 4), "mce": round(mce, 4)}
        briers.append(brier); eces.append(ece); mces.append(mce)

    flat_y = y_true.reshape(-1)
    flat_p = y_prob.reshape(-1)
    pooled_brier = float(np.mean((flat_p - flat_y) ** 2))
    pooled_ece, pooled_mce, bin_accs, bin_confs, bin_counts = compute_binary_ece_mce(flat_y, flat_p, n_bins=n_bins)
    return {
        "macro_brier": round(float(np.mean(briers)), 4),
        "macro_ece": round(float(np.mean(eces)), 4),
        "macro_mce": round(float(np.mean(mces)), 4),
        "pooled_brier": round(pooled_brier, 4),
        "pooled_ece": round(pooled_ece, 4),
        "pooled_mce": round(pooled_mce, 4),
        "per_class": per_class,
        "bins": {"n_bins": n_bins, "accs": bin_accs, "confs": bin_confs, "counts": bin_counts},
    }


def compute_cls_metrics(y_true: np.ndarray, y_prob: np.ndarray, cols: list[str], threshold: float):
    aucs, aps, f1s = {}, {}, []
    preds = (y_prob >= threshold).astype(int)
    for i, c in enumerate(cols):
        if len(np.unique(y_true[:, i])) > 1:
            aucs[c] = round(float(roc_auc_score(y_true[:, i], y_prob[:, i])), 4)
            aps[c] = round(float(average_precision_score(y_true[:, i], y_prob[:, i])), 4)
        else:
            aucs[c] = float("nan")
            aps[c] = float("nan")
        f1s.append(f1_score(y_true[:, i], preds[:, i], zero_division=0))
    valid_aucs = [v for v in aucs.values() if not np.isnan(v)]
    valid_aps = [v for v in aps.values() if not np.isnan(v)]
    return {
        "mean_auc": round(float(np.mean(valid_aucs)), 4),
        "mean_ap": round(float(np.mean(valid_aps)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "label_acc": round(float((preds == y_true).mean()), 4),
        "auc_per_class": aucs,
        "ap_per_class": aps,
    }


def find_best_threshold(y_val: np.ndarray, p_val: np.ndarray):
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.20, 0.801, 0.025):
        preds = (p_val >= t).astype(int)
        score = float(np.mean([f1_score(y_val[:, i], preds[:, i], zero_division=0) for i in range(y_val.shape[1])]))
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return round(best_t, 3), round(best_f1, 4)


def plot_reliability_grid(results: dict, title: str, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = list(results.keys())
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.8), dpi=180)
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    edges = np.linspace(0, 1, 16)
    centers = 0.5 * (edges[:-1] + edges[1:])
    for ax, name, col in zip(axes.flat, names, colors):
        cal = results[name]
        accs = cal["bins"]["accs"]
        confs = cal["bins"]["confs"]
        xs = [c for c, a in zip(confs, accs) if a is not None]
        ys = [a for a in accs if a is not None]
        bar_y = [a if a is not None else 0.0 for a in accs]
        ax.plot([0, 1], [0, 1], "k--", lw=1.1, label="Perfect calibration")
        ax.bar(centers, bar_y, width=0.058, alpha=0.35, color=col, edgecolor=col, label="Bin accuracy")
        ax.plot(xs, ys, marker="o", ms=4, lw=1.5, color=col)
        ax.set_title(f"{name}\nPooled ECE={cal['pooled_ece']:.4f} | Brier={cal['pooled_brier']:.4f}",
                     fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Empirical Positive Fraction")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ── Stage 1: Calibration Metrics for Existing 4 Checkpoints ──────────────────
def run_calibration():
    print("\n================ STAGE 1: CALIBRATION METRICS ================")
    _, _, _, dl_te = build_rfmid_loaders(img_size=224, batch_size=16)
    dl_od = build_odir_loader(img_size=224, batch_size=16)

    ckpts = [
        ("ResNet-50", MODELS_DIR / "resnet50.pt"),
        ("DenseNet-121", MODELS_DIR / "densenet121.pt"),
        ("Swin Transformer", MODELS_DIR / "swin_tiny.pt"),
        ("EfficientNet-B4+CBAM", MODELS_DIR / "efficientnet_b4_cbam.pt"),
    ]
    rf_cal, od_cal = {}, {}
    for name, ckpt in ckpts:
        print(f"Evaluating calibration: {name} ...")
        m = build_existing_model(name).to(DEVICE)
        state = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        m.load_state_dict(state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state)
        y_te, p_te = predict_fp32(m, dl_te)
        y_od, p_od = predict_fp32(m, dl_od)
        p_od_sub = p_od[:, ODIR_COL_IDX]
        rf_cal[name] = compute_calibration_summary(y_te, p_te, DISEASE_COLS, n_bins=15)
        od_cal[name] = compute_calibration_summary(y_od, p_od_sub, ODIR_DIRECT_COLS, n_bins=15)
        print(f"  RFMiD Test -> Pooled ECE={rf_cal[name]['pooled_ece']:.4f}, Macro ECE={rf_cal[name]['macro_ece']:.4f}, "
              f"Pooled Brier={rf_cal[name]['pooled_brier']:.4f}, Macro Brier={rf_cal[name]['macro_brier']:.4f}")
        print(f"  ODIR-5K    -> Pooled ECE={od_cal[name]['pooled_ece']:.4f}, Macro ECE={od_cal[name]['macro_ece']:.4f}, "
              f"Pooled Brier={od_cal[name]['pooled_brier']:.4f}, Macro Brier={od_cal[name]['macro_brier']:.4f}")

    plot_reliability_grid(rf_cal, "Reliability Diagrams — RFMiD Internal Test (n = 640, 15 Bins)",
                          CAL_FIG_DIR / "reliability_rfmid_test.png")
    plot_reliability_grid(od_cal, "Reliability Diagrams — External Zero-Shot ODIR-5K (n = 6,392, 15 Bins)",
                          CAL_FIG_DIR / "reliability_odir_external.png")
    save_json_update("calibration_224", {"rfmid_test": rf_cal, "odir_external": od_cal})
    print("Saved calibration metrics & reliability diagrams.")


# ── Training Loop for Ablation & 380x380 ─────────────────────────────────────
def train_variant(label: str, slug: str, img_size: int, batch_size: int, grad_accum: int,
                  use_cbam: bool, use_corr_head: bool, epochs: int = EPOCHS):
    set_seed(SEED)
    df_tr, dl_tr, dl_vl, dl_te = build_rfmid_loaders(img_size=img_size, batch_size=batch_size)
    dl_od = build_odir_loader(img_size=img_size, batch_size=max(batch_size, 16) if img_size == 224 else 8)

    model = EfficientNetB4Ablation(n_classes=len(DISEASE_COLS), use_cbam=use_cbam,
                                  use_corr_head=use_corr_head, pretrained=True).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    pos_w = compute_pos_weights(df_tr, DISEASE_COLS).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler("cuda")

    best_auc, best_ep, best_state = -1.0, 0, None
    history = {"train_loss": [], "val_auc": []}
    t0 = time.time()
    print(f"\n--- Training: {label} | {n_params:.2f}M params | {img_size}x{img_size} | bs={batch_size}x{grad_accum} ---")
    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss, n_batches = 0.0, 0
        for step, (imgs, labels) in enumerate(dl_tr, 1):
            imgs = imgs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            with autocast("cuda"):
                logits = model(imgs)
                loss = criterion(logits, labels) / grad_accum
            scaler.scale(loss).backward()
            if step % grad_accum == 0 or step == len(dl_tr):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            run_loss += float(loss.item()) * grad_accum
            n_batches += 1
        scheduler.step()
        tr_loss = run_loss / max(n_batches, 1)

        y_vl, p_vl = predict_fp32(model, dl_vl)
        vl_metrics = compute_cls_metrics(y_vl, p_vl, DISEASE_COLS, 0.5)
        vl_auc = vl_metrics["mean_auc"]
        history["train_loss"].append(round(tr_loss, 4))
        history["val_auc"].append(vl_auc)
        marker = ""
        if vl_auc > best_auc:
            best_auc, best_ep = vl_auc, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            marker = " *"
        print(f"  Ep {ep:02d}/{epochs} | loss={tr_loss:.4f} | val_auc={vl_auc:.4f}{marker} | elapsed={time.time()-t0:.0f}s")

    ckpt_path = MODELS_DIR / f"{slug}.pt"
    torch.save(best_state, ckpt_path)
    model.load_state_dict(best_state)

    y_vl, p_vl = predict_fp32(model, dl_vl)
    best_t, val_f1 = find_best_threshold(y_vl, p_vl)
    y_te, p_te = predict_fp32(model, dl_te)
    y_od, p_od = predict_fp32(model, dl_od)
    p_od_sub = p_od[:, ODIR_COL_IDX]

    rf_metrics = compute_cls_metrics(y_te, p_te, DISEASE_COLS, best_t)
    od_metrics = compute_cls_metrics(y_od, p_od_sub, ODIR_DIRECT_COLS, best_t)
    rf_cal = compute_calibration_summary(y_te, p_te, DISEASE_COLS, n_bins=15)
    od_cal = compute_calibration_summary(y_od, p_od_sub, ODIR_DIRECT_COLS, n_bins=15)
    elapsed_min = round((time.time() - t0) / 60.0, 2)
    print(f"  DONE {label} ({elapsed_min} min) | best_ep={best_ep} | t*={best_t:.3f} | "
          f"RFMiD AUC={rf_metrics['mean_auc']:.4f}, F1={rf_metrics['macro_f1']:.4f}, ECE={rf_cal['pooled_ece']:.4f} | "
          f"ODIR AUC={od_metrics['mean_auc']:.4f}, F1={od_metrics['macro_f1']:.4f}, ECE={od_cal['pooled_ece']:.4f}")
    return {
        "label": label,
        "slug": slug,
        "img_size": img_size,
        "use_cbam": use_cbam,
        "use_corr_head": use_corr_head,
        "params_millions": round(n_params, 2),
        "best_epoch": best_ep,
        "best_val_auc": best_auc,
        "best_threshold": best_t,
        "runtime_min": elapsed_min,
        "history": history,
        "rfmid_test": rf_metrics,
        "odir_external": od_metrics,
        "calibration": {"rfmid_test": rf_cal, "odir_external": od_cal},
    }


def plot_ablation_chart(ablation_results: dict, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(ablation_results.keys())
    rf_auc = [ablation_results[k]["rfmid_test"]["mean_auc"] for k in labels]
    rf_f1 = [ablation_results[k]["rfmid_test"]["macro_f1"] for k in labels]
    od_auc = [ablation_results[k]["odir_external"]["mean_auc"] for k in labels]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=180)
    b1 = ax.bar(x - w, rf_auc, w, label="RFMiD Mean AUC", color="#1f77b4")
    b2 = ax.bar(x, rf_f1, w, label="RFMiD Macro-F1 (t*)", color="#2ca02c")
    b3 = ax.bar(x + w, od_auc, w, label="ODIR-5K Mean AUC (4-cls)", color="#ff7f0e")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("EfficientNet-B4 Ablation Study: CBAM & LabelCorrelationHead (224×224 vs. 380×380)",
                 fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ── Stage 2: 224x224 Ablation Study ──────────────────────────────────────────
def run_ablation():
    print("\n================ STAGE 2: EFFICIENTNET-B4 ABLATION (224x224) ================")
    existing = {}
    if OUT_JSON.exists():
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            existing = json.load(f)
    ablation = existing.get("ablation", {})

    variants = [
        ("EffNet-B4 (Plain)", "effnet_b4_plain_224", False, False),
        ("EffNet-B4 + CBAM", "effnet_b4_cbam_only_224", True, False),
        ("EffNet-B4 + CorrHead", "effnet_b4_corr_only_224", False, True),
    ]
    for label, slug, use_cbam, use_corr in variants:
        res = train_variant(label, slug, img_size=224, batch_size=16, grad_accum=1,
                            use_cbam=use_cbam, use_corr_head=use_corr, epochs=EPOCHS)
        ablation[label] = res
        save_json_update("ablation", ablation)

    # Add already-trained full model (224x224) from models/efficientnet_b4_cbam.pt & metrics.json
    with open(RESULTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        main_m = json.load(f)["models"]["EfficientNet-B4+CBAM"]
    cal_full = existing.get("calibration_224", {})
    ablation["EffNet-B4 + CBAM + Corr (224)"] = {
        "label": "EffNet-B4 + CBAM + Corr (224)",
        "slug": "efficientnet_b4_cbam",
        "img_size": 224,
        "use_cbam": True,
        "use_corr_head": True,
        "params_millions": main_m["params_millions"],
        "best_epoch": main_m["best_epoch"],
        "best_val_auc": main_m["best_val_auc"],
        "best_threshold": main_m["best_threshold"],
        "runtime_min": None,
        "rfmid_test": {
            "mean_auc": main_m["rfmid_test_at_opt"]["mean_auc"],
            "mean_ap": main_m["rfmid_test_at_opt"]["mean_ap"],
            "macro_f1": main_m["rfmid_test_at_opt"]["macro_f1"],
            "label_acc": main_m["rfmid_test_at_opt"]["mean_label_accuracy"],
            "auc_per_class": main_m["rfmid_test_at_opt"]["auc_per_class"],
            "ap_per_class": main_m["rfmid_test_at_opt"]["ap_per_class"],
        },
        "odir_external": {
            "mean_auc": main_m["odir_external_at_opt"]["mean_auc"],
            "mean_ap": main_m["odir_external_at_opt"]["mean_ap"],
            "macro_f1": main_m["odir_external_at_opt"]["macro_f1"],
            "label_acc": main_m["odir_external_at_opt"]["mean_label_accuracy"],
            "auc_per_class": main_m["odir_external_at_opt"]["auc_per_class"],
            "ap_per_class": main_m["odir_external_at_opt"]["ap_per_class"],
        },
        "calibration": {
            "rfmid_test": cal_full.get("rfmid_test", {}).get("EfficientNet-B4+CBAM"),
            "odir_external": cal_full.get("odir_external", {}).get("EfficientNet-B4+CBAM"),
        },
    }
    save_json_update("ablation", ablation)
    plot_ablation_chart(ablation, ABL_FIG_DIR / "efficientnet_b4_ablation.png")
    print("Saved ablation results & chart.")


# ── Stage 3: Native 380x380 EfficientNet-B4+CBAM+CorrHead ────────────────────
def run_effnet380():
    print("\n================ STAGE 3: EFFICIENTNET-B4+CBAM+CORR (NATIVE 380x380) ================")
    ensure_cache_380()
    res = train_variant("EffNet-B4 + CBAM + Corr (380)", "efficientnet_b4_cbam_380",
                        img_size=380, batch_size=8, grad_accum=2,
                        use_cbam=True, use_corr_head=True, epochs=EPOCHS)
    existing = {}
    if OUT_JSON.exists():
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            existing = json.load(f)
    ablation = existing.get("ablation", {})
    ablation["EffNet-B4 + CBAM + Corr (380)"] = res
    save_json_update("ablation", ablation)
    plot_ablation_chart(ablation, ABL_FIG_DIR / "efficientnet_b4_ablation.png")
    print("Saved native 380x380 results & updated ablation chart.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["calibration", "ablation", "effnet380", "all"], required=True)
    args = ap.parse_args()
    if args.stage in ("calibration", "all"):
        run_calibration()
    if args.stage in ("ablation", "all"):
        run_ablation()
    if args.stage in ("effnet380", "all"):
        run_effnet380()

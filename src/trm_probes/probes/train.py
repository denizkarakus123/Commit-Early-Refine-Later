import argparse
import os
import random
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset


from trm_probes.data.groups import load_task_ids


def parse_hidden_dims(hidden_dims):
    if not hidden_dims:
        return []
    return [int(dim.strip()) for dim in hidden_dims.split(",") if dim.strip()]


class FlattenLatentsMixin:
    def _flatten_latents(self, zl, zh, feature_source):
        batch_size = zl.shape[0]
        if feature_source == "zl":
            return zl.reshape(batch_size, -1)
        if feature_source == "zh":
            return zh.reshape(batch_size, -1)
        return torch.cat([zl.reshape(batch_size, -1), zh.reshape(batch_size, -1)], dim=-1)

    def _step_latents(self, zl, zh, step_only, feature_source, zh_step_only=None):
        zh_step = step_only if zh_step_only is None else zh_step_only
        if feature_source != "zh" and (step_only < 0 or step_only >= zl.shape[1]):
            raise ValueError(f"step_only={step_only} is outside zl range [0, {zl.shape[1] - 1}]")
        if feature_source == "zh" and (zh_step < 0 or zh_step >= zh.shape[1]):
            raise ValueError(f"zh_step_only={zh_step} is outside zh range [0, {zh.shape[1] - 1}]")
        if feature_source == "both" and zh_step_only is not None and (zh_step < 0 or zh_step >= zh.shape[1]):
            raise ValueError(f"zh_step_only={zh_step} is outside zh range [0, {zh.shape[1] - 1}]")

        x_l = zl[:, step_only, :] if feature_source != "zh" else None
        if feature_source == "zl":
            return x_l
        if feature_source == "zh":
            return zh[:, zh_step, :]
        if zh_step >= zh.shape[1]:
            return x_l
        return torch.cat([x_l, zh[:, zh_step, :]], dim=-1)


class LatentLogisticProbe(nn.Module, FlattenLatentsMixin):
    """Linear solvability probe: p(s=1|x)=sigmoid(w^T x + b)."""

    def __init__(self, d_latent=512, T=16, T_h=16, step_only=None, zh_step_only=None, feature_source="both"):
        super().__init__()
        self.step_only = step_only
        self.zh_step_only = zh_step_only
        self.feature_source = feature_source
        if step_only is None:
            if feature_source == "zl":
                self.in_dim = d_latent * T
            elif feature_source == "zh":
                self.in_dim = d_latent * T_h
            else:
                self.in_dim = d_latent * (T + T_h)
        else:
            has_zh = zh_step_only is not None or step_only < T_h
            self.in_dim = d_latent * (2 if feature_source == "both" and has_zh else 1)
        self.head = nn.Linear(self.in_dim, 1)

    def forward(self, zl, zh):
        x = self._step_latents(zl, zh, self.step_only, self.feature_source, self.zh_step_only) if self.step_only is not None else self._flatten_latents(zl, zh, self.feature_source)
        return self.head(x).squeeze(-1)


class LatentProbeMLP(nn.Module, FlattenLatentsMixin):
    def __init__(self, d_latent=512, T=16, T_h=16, hidden_dims=(112,), dropout=0.1, step_only=None, zh_step_only=None, feature_source="both"):
        super().__init__()
        self.step_only = step_only
        self.zh_step_only = zh_step_only
        self.feature_source = feature_source
        if step_only is None:
            if feature_source == "zl":
                self.in_dim = d_latent * T
            elif feature_source == "zh":
                self.in_dim = d_latent * T_h
            else:
                self.in_dim = d_latent * (T + T_h)
        else:
            has_zh = zh_step_only is not None or step_only < T_h
            self.in_dim = d_latent * (2 if feature_source == "both" and has_zh else 1)

        layers = []
        prev_dim = self.in_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, zl, zh):
        x = self._step_latents(zl, zh, self.step_only, self.feature_source, self.zh_step_only) if self.step_only is not None else self._flatten_latents(zl, zh, self.feature_source)
        return self.mlp(x).squeeze(-1)


class LatentProbeTransformer(nn.Module):
    def __init__(
        self,
        d_latent=512,
        T=16,
        d_model=256,
        nhead=8,
        num_layers=2,
        dropout=0.1,
        use_deltas=False,
        feature_source="both",
    ):
        super().__init__()
        self.T = T
        self.use_deltas = use_deltas
        self.feature_source = feature_source

        token_in_dim = d_latent * (2 if use_deltas else 1)
        self.proj = nn.Sequential(
            nn.Linear(token_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.step_embed = nn.Embedding(T, d_model)
        self.type_embed = nn.Embedding(2, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, zl, zh):
        batch_size, T_l, dim = zl.shape
        T_h = zh.shape[1]
        assert T_l == self.T, f"Expected T={self.T}, got {T_l}"

        if self.feature_source == "zl":
            z = zl
            step_idx = torch.arange(T_l, device=zl.device)
            type_idx = torch.zeros(T_l, dtype=torch.long, device=zl.device)
        elif self.feature_source == "zh":
            z = zh
            step_idx = torch.arange(T_h, device=zl.device)
            type_idx = torch.ones(T_h, dtype=torch.long, device=zl.device)
        elif T_l == T_h:
            z = torch.stack([zl, zh], dim=2).reshape(batch_size, 2 * T_l, dim)
            step_idx = torch.arange(T_l, device=zl.device).repeat_interleave(2)
            type_idx = torch.arange(2, device=zl.device).repeat(T_l)
        else:
            z = torch.cat([zl, zh], dim=1)
            step_idx = torch.cat([torch.arange(T_l), torch.arange(T_h)]).to(zl.device)
            type_idx = torch.cat([
                torch.zeros(T_l, dtype=torch.long),
                torch.ones(T_h, dtype=torch.long),
            ]).to(zl.device)

        if self.use_deltas:
            dz_l = zl - torch.cat([zl[:, :1, :], zl[:, :-1, :]], dim=1)
            dz_h = zh - torch.cat([zh[:, :1, :], zh[:, :-1, :]], dim=1)
            if self.feature_source == "zl":
                dz = dz_l
            elif self.feature_source == "zh":
                dz = dz_h
            elif T_l == T_h:
                dz = torch.stack([dz_l, dz_h], dim=2).reshape(batch_size, 2 * T_l, dim)
            else:
                dz = torch.cat([dz_l, dz_h], dim=1)
            z = torch.cat([z, dz], dim=-1)

        h = self.proj(z)
        h = h + self.step_embed(step_idx)[None, :, :] + self.type_embed(type_idx)[None, :, :]
        h = torch.cat([self.cls.expand(batch_size, -1, -1), h], dim=1)
        h = self.encoder(h)
        return self.head(h[:, 0, :]).squeeze(-1)


class LatentDataset(Dataset):
    def __init__(self, zl, zh, y):
        self.zl = zl
        self.zh = zh
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (
            torch.from_numpy(self.zl[i]).float(),
            torch.from_numpy(self.zh[i]).float(),
            torch.tensor(self.y[i]).float(),
        )


def build_model(args, d_latent, T_loaded, Th_loaded):
    if args.model_type == "logistic":
        return LatentLogisticProbe(d_latent=d_latent, T=T_loaded, T_h=Th_loaded, step_only=args.step_only, zh_step_only=getattr(args, "zh_step_only", None), feature_source=args.feature_source)
    if args.model_type == "mlp":
        hidden_dims = parse_hidden_dims(args.mlp_hidden_dims)
        if not hidden_dims:
            raise ValueError("--mlp-hidden-dims must include at least one hidden size")
        return LatentProbeMLP(
            d_latent=d_latent,
            T=T_loaded,
            T_h=Th_loaded,
            hidden_dims=hidden_dims,
            dropout=args.dropout,
            step_only=args.step_only,
            zh_step_only=getattr(args, "zh_step_only", None),
            feature_source=args.feature_source,
        )
    return LatentProbeTransformer(
        d_latent=d_latent,
        T=T_loaded,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout,
        use_deltas=args.use_deltas,
        feature_source=args.feature_source,
    )


def model_tag(args):
    step_suffix = f"_step{args.step_only}" if getattr(args, "step_only", None) is not None else ""
    zh_step = getattr(args, "zh_step_only", None)
    zh_step_suffix = f"_zhstep{zh_step}" if zh_step is not None and zh_step != getattr(args, "step_only", None) else ""
    source_suffix = "" if getattr(args, "feature_source", "both") == "both" else f"_{args.feature_source}"
    if args.model_type == "logistic":
        return f"logistic_flat{step_suffix}{zh_step_suffix}{source_suffix}"
    if args.model_type == "mlp":
        dims = "-".join(str(dim) for dim in parse_hidden_dims(args.mlp_hidden_dims))
        return f"mlp_flat_{dims}{step_suffix}{zh_step_suffix}{source_suffix}"
    deltas = "deltas" if args.use_deltas else "zonly"
    return f"transformer_{args.d_model}d_{args.num_layers}l_{args.nhead}h_{deltas}{source_suffix}"


def eval_metrics(model, loader, device):
    model.eval()
    all_y, all_p = [], []
    with torch.no_grad():
        for zl, zh, y in loader:
            logits = model(zl.to(device), zh.to(device))
            all_p.append(torch.sigmoid(logits).detach().cpu().numpy())
            all_y.append(y.cpu().numpy())

    if not all_y:
        return 0.0, 0.0, 0.0

    y = np.concatenate(all_y)
    p = np.concatenate(all_p)
    auprc = average_precision_score(y, p)
    auroc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan")
    acc = accuracy_score(y, (p >= 0.5).astype(int))
    return auprc, auroc, acc


def load_state_dict(path, device):
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def load_split_indices(path, num_samples):
    with np.load(path) as split:
        train_idx = np.asarray(split["train_idx"], dtype=np.int64)
        val_idx = np.asarray(split["val_idx"], dtype=np.int64)

    for name, indices in (("train_idx", train_idx), ("val_idx", val_idx)):
        if indices.ndim != 1 or len(indices) == 0:
            raise ValueError(f"{name} in {path} must be a non-empty 1D array")
        if indices.min() < 0 or indices.max() >= num_samples:
            raise ValueError(f"{name} in {path} contains indices outside [0, {num_samples - 1}]")
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"{name} in {path} contains duplicate indices")

    if np.intersect1d(train_idx, val_idx).size:
        raise ValueError(f"Train and validation indices overlap in {path}")
    if len(train_idx) + len(val_idx) != num_samples:
        raise ValueError(f"Split in {path} does not cover all {num_samples} samples")
    return train_idx, val_idx


def main():
    parser = argparse.ArgumentParser(description="Train ARC solvability probes on saved TRM latents.")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--npz-path", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model-type", type=str, choices=["logistic", "mlp", "transformer"], default="transformer")
    parser.add_argument("--feature-source", type=str, choices=["both", "zl", "zh"], default="both", help="Use both z_L/z_H, z_L only, or z_H only")
    parser.add_argument("--step-only", type=int, default=None, help="For logistic/MLP probes, use only this outer zl step and matching zh step if present")
    parser.add_argument("--zh-step-only", type=int, default=None, help="Optional independent z_H index paired with --step-only")
    parser.add_argument("--mlp-hidden-dims", type=str, default="112", help="Comma-separated MLP hidden sizes, e.g. 112 or 256,128")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--use-deltas", action="store_true", help="Use local latent deltas for transformer tokens")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--init-ckpt", type=str, default=None)
    parser.add_argument("--ckpt-prefix", type=str, default=None)
    parser.add_argument("--split-indices", type=str, default=None, help="NPZ containing explicit train_idx and val_idx arrays")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--shuffle-labels", action="store_true", help="Negative-control run: deterministically permute labels before splitting")
    args = parser.parse_args()

    if args.step_only is not None and args.model_type == "transformer":
        parser.error("--step-only is only supported for --model-type logistic or mlp")
    if args.zh_step_only is not None and args.step_only is None:
        parser.error("--zh-step-only requires --step-only")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"Loading latents from {args.npz_path}...")
    data = np.load(args.npz_path, allow_pickle=True)
    print("Available keys:", data.files)

    zl = data["raw_latents_L"]
    zh = data["raw_latents_H"]
    raw_accs = data["raw_accuracies"]
    y = raw_accs.max(axis=1).astype(np.int64)
    if args.shuffle_labels:
        print("WARNING: shuffling labels for negative-control training.")
        y = np.random.default_rng(args.seed).permutation(y)

    num_samples = zl.shape[0]
    print(f"Loaded {num_samples} samples. Class distribution: {y.sum()} solvable / {num_samples} total.")

    if args.eval_only:
        print(f"EVAL ONLY MODE: Using all {num_samples} samples for evaluation.")
        zl_tr, zh_tr, y_tr = zl[:1], zh[:1], y[:1]
        zl_va, zh_va, y_va = zl, zh, y
    elif args.split_indices:
        train_idx, val_idx = load_split_indices(args.split_indices, num_samples)
        print(
            f"Using explicit split from {args.split_indices}: "
            f"{len(train_idx)} train / {len(val_idx)} validation samples."
        )
        zl_tr, zh_tr, y_tr = zl[train_idx], zh[train_idx], y[train_idx]
        zl_va, zh_va, y_va = zl[val_idx], zh[val_idx], y[val_idx]
    else:
        task_id = load_task_ids(args.data_dir, num_samples)
        print(f"Splitting data into 90/10 train/val, grouping by {len(np.unique(task_id))} base task IDs...")
        gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=args.seed)
        train_idx, val_idx = next(gss.split(zl, y, groups=task_id))
        zl_tr, zh_tr, y_tr = zl[train_idx], zh[train_idx], y[train_idx]
        zl_va, zh_va, y_va = zl[val_idx], zh[val_idx], y[val_idx]

    train_loader = DataLoader(LatentDataset(zl_tr, zh_tr, y_tr), batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(LatentDataset(zl_va, zh_va, y_va), batch_size=args.batch_size * 2, shuffle=False, num_workers=0, pin_memory=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    T_loaded = zl.shape[1]
    Th_loaded = zh.shape[1]
    tag = model_tag(args)
    ckpt_prefix = args.ckpt_prefix or f"best_{tag}"
    ckpt_dir = os.path.dirname(ckpt_prefix)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)

    print(f"Building {args.model_type} probe (tag={tag}, T={T_loaded}, Th={Th_loaded}) on {device}...")
    model = build_model(args, d_latent=zl.shape[-1], T_loaded=T_loaded, Th_loaded=Th_loaded).to(device)

    if args.init_ckpt and os.path.exists(args.init_ckpt):
        print(f"Loading weights from {args.init_ckpt}...")
        model.load_state_dict(load_state_dict(args.init_ckpt, device))

    if args.eval_only:
        auprc, auroc, acc = eval_metrics(model, val_loader, device)
        print(f"Final Evaluation | Acc: {acc:.4f} | AUPRC: {auprc:.4f} | AUROC: {auroc:.4f}")
        return

    pos = y_tr.sum()
    neg = len(y_tr) - pos
    pos_weight = torch.tensor([neg / max(pos, 1)], dtype=torch.float32, device=device)
    print(f"Training distribution - Pos: {pos}, Neg: {neg}, Weight: {pos_weight.item():.2f}")

    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_auprc = -1.0
    best_val_auroc = -1.0
    best_val_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for zl_b, zh_b, y_b in train_loader:
            zl_b = zl_b.to(device)
            zh_b = zh_b.to(device)
            y_b = y_b.to(device)

            opt.zero_grad(set_to_none=True)
            amp_context = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()
            with amp_context:
                logits = model(zl_b, zh_b)
                loss = crit(logits, y_b)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(len(train_loader), 1)
        auprc, auroc, acc = eval_metrics(model, val_loader, device)
        print(f"Epoch {epoch:02d}/{args.epochs} | Train CE {avg_loss:.4f} | val Acc {acc:.4f} | val AUPRC {auprc:.4f} | val AUROC {auroc:.4f}")

        if auprc > best_val_auprc:
            best_val_auprc = auprc
            torch.save(model.state_dict(), f"{ckpt_prefix}_auprc.pt")

        if auroc > best_val_auroc:
            best_val_auroc = auroc
            torch.save(model.state_dict(), f"{ckpt_prefix}_auroc.pt")

        if acc > best_val_acc:
            best_val_acc = acc
            torch.save(model.state_dict(), f"{ckpt_prefix}_acc.pt")

    print(f"\nBest val Accuracy achieved: {best_val_acc:.4f}. Saved to {ckpt_prefix}_acc.pt")
    print(f"Best val AUPRC achieved: {best_val_auprc:.4f}. Saved to {ckpt_prefix}_auprc.pt")
    print(f"Best val AUROC achieved: {best_val_auroc:.4f}. Saved to {ckpt_prefix}_auroc.pt")


if __name__ == "__main__":
    main()

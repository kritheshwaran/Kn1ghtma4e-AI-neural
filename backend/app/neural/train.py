"""Train the neural Krith 700.

  1) PRETRAIN on many public human games (built by app.neural.lichess):
       python -m app.neural.train pretrain --data /content/pretrain --out /content/drive/MyDrive/krith/pretrained.pt
  2) FINE-TUNE on YOUR games only (train games of the 70/15/15 split; validation games choose the
     stopping point and the sampling temperature; TEST games are never read):
       python -m app.neural.train finetune --init pretrained.pt --split-file splits_70_15_15.json \\
           --positions data/processed/krithesh_007_positions.jsonl --out models/krith_700/experiments/neural_ft/model.pt
  Ablation without pretraining: add --from-scratch (and no --init).

Labels are the moves you really played; nothing is filtered, no engine, no tactical rules.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from app.neural import encoding as enc

TEMPERATURES = (0.6, 0.8, 1.0, 1.25, 1.5, 2.0)


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        raise SystemExit("PyTorch is required: pip install -r requirements-neural.txt")


def device_name():
    t = _torch()
    return "cuda" if t.cuda.is_available() else "cpu"


def save_artifact(path, model, stage, temperature=1.0, meta=None):
    t = _torch()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    t.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": model.config, "encoding": enc.ENCODING_VERSION, "stage": stage,
            "temperature": temperature, "meta": meta or {}}, path)


def make_model(channels, blocks, init=None, device="cpu"):
    from app.neural.model import ResNetPolicy
    t = _torch()
    if init:
        art = t.load(init, map_location="cpu", weights_only=False)
        model = ResNetPolicy(art["config"]["channels"], art["config"]["blocks"])
        model.load_state_dict(art["state_dict"])
    else:
        model = ResNetPolicy(channels, blocks)
    return model.to(device)


def batches(n, batch, rng):
    order = rng.permutation(n)
    for i in range(0, n, batch):
        yield order[i:i + batch]


def to_tensor(packed, device):
    t = _torch()
    return t.from_numpy(enc.unpack_planes(packed)).to(device)


# ------------------------------------------------------------------ pretraining ----------
def load_shards(data_dir):
    planes, moves = [], []
    for f in sorted(Path(data_dir).glob("shard_*.npz")):
        z = np.load(f)
        planes.append(z["planes"]); moves.append(z["moves"])
    if not planes:
        raise SystemExit(f"No shard_*.npz files in {data_dir}. Run app.neural.lichess first.")
    return np.concatenate(planes), np.concatenate(moves).astype(np.int64)


def pretrain(a):
    t, dev = _torch(), device_name()
    X, y = load_shards(a.data)
    rng = np.random.RandomState(a.seed)
    perm = rng.permutation(len(y))
    n_val = min(20000, max(1000, len(y) // 100))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    print(f"device={dev}  train {len(tr_idx):,}  validation {n_val:,} positions")
    model = make_model(a.channels, a.blocks, a.resume, dev)
    opt = t.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(tr_idx) + a.batch - 1) // a.batch)
    sched = t.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    scaler = t.amp.GradScaler(enabled=(dev == "cuda"))
    t0, step = time.time(), 0
    for epoch in range(a.epochs):
        model.train()
        for b in batches(len(tr_idx), a.batch, rng):
            ids = tr_idx[b]
            xb, yb = to_tensor(X[ids], dev), t.from_numpy(y[ids]).to(dev)
            with t.autocast(device_type=dev, enabled=(dev == "cuda")):
                loss = t.nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            step += 1
            if step % 200 == 0:
                print(f"  epoch {epoch + 1} step {step}/{steps} loss {loss.item():.3f} ({time.time() - t0:.0f}s)")
        v_loss, v_top1 = evaluate_unmasked(model, X[val_idx], y[val_idx], dev)
        print(f"epoch {epoch + 1}/{a.epochs}: validation loss {v_loss:.3f}, top-1 {v_top1:.1%}")
        save_artifact(a.out, model, "pretrained", meta={"data": str(a.data), "epoch": epoch + 1,
                      "val_top1": v_top1, "positions": int(len(tr_idx))})
        print(f"  checkpoint saved -> {a.out}")
    return 0


def evaluate_unmasked(model, X, y, dev, batch=2048):
    t = _torch()
    model.eval()
    loss = hit = 0.0
    with t.no_grad():
        for i in range(0, len(y), batch):
            xb, yb = to_tensor(X[i:i + batch], dev), t.from_numpy(y[i:i + batch]).to(dev)
            lg = model(xb)
            loss += t.nn.functional.cross_entropy(lg, yb, reduction="sum").item()
            hit += (lg.argmax(1) == yb).sum().item()
    return loss / len(y), hit / len(y)


# ------------------------------------------------------------------- fine-tuning ---------
class UserSet:
    """Your positions as (packed planes, move index, legal mask, weight)."""

    def __init__(self, positions, weights=None):
        from app.ai.perspective import to_white_perspective
        n = len(positions)
        self.X = np.zeros((n, enc.N_PLANES, 8), dtype=np.uint8)
        self.y = np.zeros(n, dtype=np.int64)
        self.mask = np.zeros((n, enc.POLICY_SIZE), dtype=bool)
        for i, p in enumerate(positions):
            self.X[i], self.y[i] = enc.encode_position(p.board, p.move)
            for idx in enc.legal_index_map(to_white_perspective(p.board)):
                self.mask[i, idx] = True
        self.w = np.ones(n, dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)

    def __len__(self):
        return len(self.y)


def masked_logits(logits, mask):
    t = _torch()
    return logits.masked_fill(~mask, -1e9)


def evaluate_masked(model, ds, dev, temperature=1.0, batch=1024):
    t = _torch()
    model.eval()
    nll = hit = 0.0
    with t.no_grad():
        for i in range(0, len(ds), batch):
            sl = slice(i, i + batch)
            xb = to_tensor(ds.X[sl], dev)
            yb = t.from_numpy(ds.y[sl]).to(dev)
            mk = t.from_numpy(ds.mask[sl]).to(dev)
            lg = masked_logits(model(xb), mk) / temperature
            nll += t.nn.functional.cross_entropy(lg, yb, reduction="sum").item()
            hit += (lg.argmax(1) == yb).sum().item()
    return nll / len(ds), hit / len(ds)


def game_dates(positions_path):
    p = Path(positions_path)
    games = p.with_name(p.name.replace("_positions", "_games"))
    out = {}
    if games.exists():
        for line in games.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[int(r["game_id"])] = r.get("date") or ""
    return out


def finetune(a):
    t, dev = _torch(), device_name()
    from app.training import dataset, splits
    positions, _ = dataset.load_user_positions(a.positions)
    split = splits.load_split(a.split_file)
    idx = splits.indices_for(positions, split)
    fit_idx = idx["train"] + (idx["validation"] if a.refit_trainval else [])
    train_pos = [positions[i] for i in idx["train"]]
    weights = None
    if a.recent_weight > 0:
        dates = game_dates(a.positions)
        order = {g: r for r, g in enumerate(sorted({p.game_id for p in train_pos}, key=lambda g: (dates.get(g, ""), g)))}
        top = max(len(order) - 1, 1)
        weights = [1.0 + a.recent_weight * order[p.game_id] / top for p in train_pos]
    train = UserSet(train_pos, weights)
    val = UserSet([positions[i] for i in idx["validation"]])
    print(f"device={dev}  fine-tune on {len(train)} positions / {len(split['games']['train'])} games; "
          f"validation {len(val)} / {len(split['games']['validation'])} (TEST games untouched)")
    if a.refit_trainval:
        extra = UserSet([positions[i] for i in idx["validation"]])
        train = merge(train, extra)
    model = make_model(a.channels, a.blocks, None if a.from_scratch else a.init, dev)
    opt = t.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    rng = np.random.RandomState(a.seed)
    best = (np.inf, None, 0)
    v0 = evaluate_masked(model, val, dev)
    print(f"before fine-tuning: validation NLL {v0[0]:.3f}, top-1 {v0[1]:.1%}")
    epochs = a.epochs if not a.refit_trainval else a.fixed_epochs
    for epoch in range(epochs):
        model.train()
        for b in batches(len(train), a.batch, rng):
            xb, yb = to_tensor(train.X[b], dev), t.from_numpy(train.y[b]).to(dev)
            mk, wb = t.from_numpy(train.mask[b]).to(dev), t.from_numpy(train.w[b]).to(dev)
            loss = (t.nn.functional.cross_entropy(masked_logits(model(xb), mk), yb, reduction="none") * wb).sum() / wb.sum()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        nll, top1 = evaluate_masked(model, val, dev)
        print(f"epoch {epoch + 1}/{epochs}: train loss {loss.item():.3f} | validation NLL {nll:.3f}, top-1 {top1:.1%}")
        if nll < best[0]:
            best = (nll, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch + 1)
    if not a.refit_trainval:
        model.load_state_dict(best[1])
        print(f"best epoch {best[2]} (validation NLL {best[0]:.3f})")
    temps = [{"temperature": tt, "val_nll": evaluate_masked(model, val, dev, tt)[0]} for tt in TEMPERATURES]
    temperature = a.temperature if a.temperature else min(temps, key=lambda d: d["val_nll"])["temperature"]
    save_artifact(a.out, model, "finetuned", temperature, meta={
        "uses_history": False, "refit_all": False, "split_version": split["version"],
        "trained_game_ids": sorted(split["games"]["train"] + (split["games"]["validation"] if a.refit_trainval else [])),
        "pretrained_from": None if a.from_scratch else str(a.init), "best_epoch": best[2],
        "recent_weight": a.recent_weight, "lr": a.lr, "epochs": epochs, "temperature_trials": temps})
    print(f"temperature {temperature}; saved {a.out}")
    print("RESULT " + json.dumps({"out": str(a.out), "best_epoch": best[2], "val_nll": round(float(best[0]), 4),
                                  "lr": a.lr, "recent_weight": a.recent_weight, "temperature": temperature}))
    return 0


def merge(a, b):
    out = UserSet.__new__(UserSet)
    out.X, out.y = np.concatenate([a.X, b.X]), np.concatenate([a.y, b.y])
    out.mask, out.w = np.concatenate([a.mask, b.mask]), np.concatenate([a.w, b.w])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pretrain")
    p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=4); p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-3); p.add_argument("--channels", type=int, default=64)
    p.add_argument("--blocks", type=int, default=6); p.add_argument("--resume", default=None)
    p.add_argument("--seed", type=int, default=0)
    f = sub.add_parser("finetune")
    f.add_argument("--init", default=None); f.add_argument("--from-scratch", action="store_true")
    f.add_argument("--positions", required=True); f.add_argument("--split-file", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--epochs", type=int, default=12); f.add_argument("--batch", type=int, default=128)
    f.add_argument("--lr", type=float, default=2e-4); f.add_argument("--weight-decay", type=float, default=1e-2)
    f.add_argument("--channels", type=int, default=32); f.add_argument("--blocks", type=int, default=4)
    f.add_argument("--recent-weight", type=float, default=0.0,
                   help="extra weight (0..N) for your more recent games; 0 = all games equal")
    f.add_argument("--temperature", type=float, default=None, help="skip calibration and use this")
    f.add_argument("--refit-trainval", action="store_true",
                   help="final model: train on train+validation for --fixed-epochs (chosen earlier on validation)")
    f.add_argument("--fixed-epochs", type=int, default=6)
    f.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "finetune" and not a.init and not a.from_scratch:
        raise SystemExit("finetune needs --init pretrained.pt (or --from-scratch for the no-pretraining ablation)")
    if Path(a.out).exists():
        raise SystemExit(f"Refusing to overwrite {a.out}")
    return pretrain(a) if a.cmd == "pretrain" else finetune(a)


if __name__ == "__main__":
    sys.exit(main())

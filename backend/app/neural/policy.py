"""NeuralPolicy: loads a ResNetPolicy artifact (.pt) and returns probabilities over the LEGAL moves."""

import json
from pathlib import Path
from typing import Dict

import chess
import numpy as np

from app.ai.perspective import move_from_white_perspective, to_white_perspective
from app.neural import encoding as enc


class NeuralLoadError(RuntimeError):
    pass


def load_artifact(path):
    try:
        import torch
    except ImportError as exc:
        raise NeuralLoadError("PyTorch is not installed. Run: pip install -r requirements-neural.txt") from exc
    path = Path(path)
    if not path.exists():
        raise NeuralLoadError(f"Neural model not found: {path}")
    try:
        art = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise NeuralLoadError(f"Neural model could not be loaded: {exc}") from exc
    if art.get("encoding") != enc.ENCODING_VERSION:
        raise NeuralLoadError(f"Neural model uses encoding {art.get('encoding')!r}, code expects {enc.ENCODING_VERSION!r}.")
    return art


class NeuralPolicy:
    """probabilities(board) -> {legal move: probability}; never returns an illegal move."""

    uses_history = False

    def __init__(self, path, name: str = "neural", temperature=None, device: str = "cpu"):
        import torch
        from app.neural.model import ResNetPolicy
        art = load_artifact(path)
        self.metadata = dict(art.get("meta", {}))
        self.metadata["refit_all"] = bool(self.metadata.get("refit_all", False))
        cfg = art["config"]
        self.model = ResNetPolicy(cfg["channels"], cfg["blocks"])
        self.model.load_state_dict(art["state_dict"])
        self.model.eval().to(device)
        self.device = device
        self.temperature = float(temperature if temperature is not None else art.get("temperature", 1.0))
        self.name = name
        self._torch = torch

    def probabilities(self, board: chess.Board) -> Dict[chess.Move, float]:
        torch = self._torch
        color = board.turn
        norm = to_white_perspective(board)
        legal = enc.legal_index_map(norm)
        if not legal:
            return {}
        x = torch.from_numpy(enc.unpack_planes(enc.planes_bitboards(norm)[None])).to(self.device)
        with torch.no_grad():
            logits = self.model(x)[0].cpu().numpy().astype(np.float64)
        idx = np.fromiter(legal.keys(), dtype=np.int64)
        z = logits[idx] / self.temperature
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        return {move_from_white_perspective(legal[int(i)], color): float(pi) for i, pi in zip(idx, p)}

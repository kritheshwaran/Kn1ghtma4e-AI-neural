"""Neural pretrain -> fine-tune -> play pipeline (synthetic data). Skipped without PyTorch."""

import json

import chess
import numpy as np
import pytest

from app.neural import encoding as enc
from app.training import splits

torch = pytest.importorskip("torch")


def test_pretrain_then_finetune_then_play_end_to_end(world, tmp_path):
    from app.neural import train
    from app.neural.policy import NeuralPolicy
    # 1) tiny pretraining set from the synthetic games (stand-in for Lichess shards)
    shards = tmp_path / "shards"
    shards.mkdir()
    ex = [enc.encode_position(p.board, p.move) for p in world.positions]
    np.savez_compressed(shards / "shard_0000.npz", planes=np.stack([e[0] for e in ex]),
                        moves=np.asarray([e[1] for e in ex], dtype=np.int16))
    pre = tmp_path / "pre.pt"
    assert train.main(["pretrain", "--data", str(shards), "--out", str(pre), "--epochs", "1",
                       "--batch", "256", "--channels", "8", "--blocks", "1"]) == 0
    # 2) fine-tune on the split's TRAIN games only
    split = splits.build_split(world.positions)
    split_file = tmp_path / "split.json"
    split_file.write_text(json.dumps(split))
    out = tmp_path / "ft.pt"
    assert train.main(["finetune", "--init", str(pre), "--positions", str(world.positions_file),
                       "--split-file", str(split_file), "--out", str(out), "--epochs", "2", "--batch", "64"]) == 0
    with pytest.raises(SystemExit):
        train.main(["finetune", "--init", str(pre), "--positions", str(world.positions_file),
                    "--split-file", str(split_file), "--out", str(out)])                # refuses to overwrite
    policy = NeuralPolicy(out)
    assert policy.metadata["pretrained_from"] == str(pre)
    ids = set(policy.metadata["trained_game_ids"])
    assert ids == set(split["games"]["train"]) and not ids & set(split["games"]["test"])
    # 3) legal, normalised probabilities for White AND Black positions
    for colour in (chess.WHITE, chess.BLACK):
        pos = next(p for p in world.positions if p.color == colour)
        probs = policy.probabilities(pos.board)
        assert set(probs) == set(pos.board.legal_moves) and sum(probs.values()) == pytest.approx(1.0)
    # 4) the evaluator accepts it and it is leak-free
    from app.evaluation import imitation
    assert imitation.check_no_leak(policy, set(split["games"]["test"])) is None
    # 5) the API can serve it
    from fastapi.testclient import TestClient
    from app.main import app
    import os
    os.environ["KRITH_700_ENGINE"], os.environ["KRITH_700_NEURAL_FILE"] = "neural", str(out)
    try:
        r = TestClient(app).post("/api/moves/predict", json={"fen": chess.STARTING_FEN, "top_k": 3}).json()
    finally:
        os.environ["KRITH_700_ENGINE"] = "classifier"
        os.environ.pop("KRITH_700_NEURAL_FILE")
    assert r["engine"] == "neural" and r["predictions"][0]["source"] == "neural" and not r["tactics_applied"]


def test_finetune_without_init_or_scratch_flag_is_refused(world, tmp_path):
    from app.neural import train
    with pytest.raises(SystemExit):
        train.main(["finetune", "--positions", "x", "--split-file", "y", "--out", str(tmp_path / "a.pt")])

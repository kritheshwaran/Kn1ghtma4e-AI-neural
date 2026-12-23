"""Stream the PUBLIC Lichess game database into a compact training set.

No account is needed: https://database.lichess.org/ files are free downloads. The stream is
read directly from the URL and we STOP after --max-positions, so you never download a whole
(30 GB) monthly file. Games are filtered by BOTH players' rating band, time control and
termination; every ply of a kept game becomes one (position, human move) example.

    python -m app.neural.lichess --source https://database.lichess.org/standard/lichess_db_standard_rated_2024-01.pgn.zst \\
        --out /content/pretrain --min-rating 1500 --max-rating 1800 --time-controls 600+0,600+5 --max-positions 2000000
"""

import argparse
import io
import sys
import time
from pathlib import Path
from typing import Iterator, Optional, Sequence

import chess
import chess.pgn
import numpy as np

from app.neural.encoding import encode_position


def open_text_stream(source: str):
    """Open a local .pgn / .pgn.zst file or an http(s) URL as a text stream."""
    zst = source.endswith(".zst")
    if source.startswith(("http://", "https://")):
        import requests
        raw = requests.get(source, stream=True, timeout=60)
        raw.raise_for_status()
        raw = raw.raw
        raw.decode_content = False
    else:
        raw = open(source, "rb")
    if zst:
        import zstandard
        raw = zstandard.ZstdDecompressor().stream_reader(raw)
    return io.TextIOWrapper(raw, encoding="utf-8", errors="replace")


def header_ok(h, lo: int, hi: int, time_controls: Optional[Sequence[str]], min_moves_unknown=True) -> bool:
    try:
        w, b = int(h.get("WhiteElo", "0")), int(h.get("BlackElo", "0"))
    except ValueError:
        return False
    if not (lo <= w <= hi and lo <= b <= hi):
        return False
    if time_controls and h.get("TimeControl") not in time_controls:
        return False
    if h.get("Termination") in ("Abandoned", "Rules infraction"):
        return False
    if h.get("Variant", "Standard") != "Standard":
        return False
    return True


def iter_game_texts(stream) -> Iterator[tuple]:
    """Split a PGN text stream into (headers dict, full game text) without parsing moves."""
    headers, lines, in_moves = {}, [], False
    for line in stream:
        if line.startswith("[") and in_moves:
            yield headers, "".join(lines)
            headers, lines, in_moves = {}, [], False
        if line.startswith("["):
            try:
                key, rest = line[1:].split(" ", 1)
                headers[key] = rest.strip().rstrip("]").strip('"')
            except ValueError:
                pass
        elif line.strip():
            in_moves = True
        lines.append(line)
    if lines and headers:
        yield headers, "".join(lines)


def iter_examples(stream, lo, hi, time_controls, skip_first_plies=0, min_plies=10) -> Iterator[tuple]:
    """Yield (packed_planes, move_index) for every ply of every matching game.
    Only games that pass the header filter are parsed, which keeps streaming fast."""
    for headers, text in iter_game_texts(stream):
        if not header_ok(headers, lo, hi, time_controls):
            continue
        game = chess.pgn.read_game(io.StringIO(text))
        if game is None:
            continue
        board = game.board()
        moves = list(game.mainline_moves())
        if len(moves) < min_plies:
            continue
        for ply, move in enumerate(moves):
            if ply >= skip_first_plies:
                yield encode_position(board, move)
            board.push(move)


def build(source, out_dir, lo, hi, time_controls, max_positions, shard_size=250_000, log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    planes, moves, shard, total, t0 = [], [], 0, 0, time.time()

    def flush():
        nonlocal planes, moves, shard
        if planes:
            np.savez_compressed(out / f"shard_{shard:04d}.npz", planes=np.stack(planes), moves=np.asarray(moves, dtype=np.int16))
            shard += 1
            planes, moves = [], []

    with open_text_stream(source) as stream:
        for p, m in iter_examples(stream, lo, hi, time_controls):
            planes.append(p); moves.append(m); total += 1
            if len(planes) >= shard_size:
                flush()
                log(f"  {total:,} positions ({time.time() - t0:.0f}s)")
            if total >= max_positions:
                break
    flush()
    meta = {"source": source, "min_rating": lo, "max_rating": hi, "time_controls": time_controls,
            "positions": total, "shards": shard, "seconds": round(time.time() - t0)}
    import json
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"Done: {total:,} positions in {shard} shards -> {out}")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", required=True, help="Lichess .pgn.zst URL or local file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-rating", type=int, default=1500)
    ap.add_argument("--max-rating", type=int, default=1800)
    ap.add_argument("--time-controls", default="600+0,600+5", help="comma list, e.g. 600+0,600+5,900+10")
    ap.add_argument("--max-positions", type=int, default=2_000_000)
    a = ap.parse_args(argv)
    build(a.source, a.out, a.min_rating, a.max_rating, [t for t in a.time_controls.split(",") if t], a.max_positions)
    return 0


if __name__ == "__main__":
    sys.exit(main())

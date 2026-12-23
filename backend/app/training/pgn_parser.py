
import chess
import chess.pgn
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

USERNAME = "krithesh_007"

PGN_FILE = PROJECT_ROOT / "data" / "raw" / f"{USERNAME}.pgn"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

POSITIONS_FILE = OUTPUT_DIR / f"{USERNAME}_positions.jsonl"
GAMES_FILE = OUTPUT_DIR / f"{USERNAME}_games.jsonl"


def parse_pgn():

    if not PGN_FILE.exists():
        print("PGN file not found:", PGN_FILE)
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_games = 0
    skipped_games = 0
    unmatched_games = 0
    total_positions = 0
    user_positions = 0

    with open(PGN_FILE, "r", encoding="utf-8", errors="replace") as pgn, \
         open(POSITIONS_FILE, "w", encoding="utf-8") as positions_out, \
         open(GAMES_FILE, "w", encoding="utf-8") as games_out:

        game_number = 0

        while True:

            game = chess.pgn.read_game(pgn)

            if game is None:
                break

            game_number += 1

            if game.errors:
                skipped_games += 1
                continue

            white = game.headers.get("White", "").strip()
            black = game.headers.get("Black", "").strip()

            white_match = white.lower() == USERNAME.lower()
            black_match = black.lower() == USERNAME.lower()

            if white_match and not black_match:
                user_color = "white"
            elif black_match and not white_match:
                user_color = "black"
            else:
                user_color = None
                unmatched_games += 1

            board = game.board()

            if board.chess960 or not board.is_valid():
                skipped_games += 1
                continue

            game_positions = []
            move_count = 0
            invalid_game = False

            for ply, move in enumerate(game.mainline_moves(), start=1):

                if not board.is_legal(move):
                    invalid_game = True
                    break

                fen = board.fen()
                san = board.san(move)
                uci = move.uci()

                current_turn = (
                    "white" if board.turn == chess.WHITE else "black"
                )

                is_user_move = current_turn == user_color

                position_data = {
                    "game_id": game_number,
                    "ply": ply,
                    "turn": current_turn,
                    "user_color": user_color,
                    "is_user_move": is_user_move,
                    "fen": fen,
                    "move_uci": uci,
                    "move_san": san,
                    "result": game.headers.get("Result", "*")
                }

                game_positions.append(position_data)

                if is_user_move:
                    user_positions += 1

                board.push(move)
                move_count += 1

            if invalid_game:
                skipped_games += 1
                continue

            for position in game_positions:
                positions_out.write(json.dumps(position) + "\n")

            game_data = {
                "game_id": game_number,
                "white": white or "Unknown",
                "black": black or "Unknown",
                "user_color": user_color,
                "white_elo": game.headers.get("WhiteElo"),
                "black_elo": game.headers.get("BlackElo"),
                "date": game.headers.get("Date"),
                "event": game.headers.get("Event"),
                "link": game.headers.get("Link"),
                "time_control": game.headers.get("TimeControl"),
                "result": game.headers.get("Result", "*"),
                "total_moves": move_count
            }

            games_out.write(json.dumps(game_data) + "\n")

            total_games += 1
            total_positions += move_count

    print("\n========== PGN PARSING COMPLETE ==========")
    print("Username:", USERNAME)
    print("Games processed:", total_games)
    print("Games skipped:", skipped_games)
    print("Games where username was not matched:", unmatched_games)
    print("All positions extracted:", total_positions)
    print("Your positions extracted:", user_positions)
    print("Games saved at:", GAMES_FILE)
    print("Positions saved at:", POSITIONS_FILE)


if __name__ == "__main__":
    parse_pgn()

"""DEPRECATED: not used by the application.

Command-line prediction helper from early development. The application uses
``app.ai.predictor`` (model + tactical safety layer). This file is kept
unchanged so nothing is lost, but it does not apply the tactical layer and
returns a different result shape.
"""
import chess
import numpy as np
import joblib

from pathlib import Path
from scipy.sparse import csr_matrix

from app.training.train_model import fen_to_features


# --------------------------------
# 1. PROJECT PATHS
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

USERNAME = "krith_700"

MODEL_DIR = PROJECT_ROOT / "models" / USERNAME

MODEL_FILE = MODEL_DIR / "move_model.joblib"


# --------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------

def load_model():

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_FILE}"
        )

    saved_data = joblib.load(MODEL_FILE)

    model = saved_data["model"]

    if saved_data["feature_size"] != 781:
        raise ValueError("Unexpected feature size!")

    print("Kn1ghtma4e AI model loaded successfully.")

    return model


# --------------------------------
# 3. PREDICT MOVES
# --------------------------------

def predict_moves(fen, top_k=5):

    model = load_model()

    # Original chess position
    board = chess.Board(fen)

    # Check whether it is Black's turn
    is_black = board.turn == chess.BLACK

    # Normalize Black positions
    if is_black:
        normalized_board = board.mirror()
    else:
        normalized_board = board.copy()

    # Extract features
    features = fen_to_features(
        normalized_board.fen()
    )

    # Convert into sparse matrix
    X = csr_matrix(
        features.reshape(1, -1)
    )

    # Get move probabilities
    probabilities = model.predict_proba(X)[0]

    classes = model.classes_

    # Sort moves by probability (highest first)
    sorted_indices = np.argsort(probabilities)[::-1]

    predictions = []

    # --------------------------------
    # 4. FILTER LEGAL MOVES
    # --------------------------------

    for index in sorted_indices:

        if len(predictions) >= top_k:
            break

        move_uci = classes[index]

        try:

            move = chess.Move.from_uci(move_uci)

            # Check legality on normalized board
            if move not in normalized_board.legal_moves:
                continue

            # Convert Black prediction back
            # to original board coordinates
            if is_black:

                move = chess.Move(
                    chess.square_mirror(move.from_square),
                    chess.square_mirror(move.to_square),
                    promotion=move.promotion
                )

            # Final legality check
            if move not in board.legal_moves:
                continue

            predictions.append({
                "move": move.uci(),
                "probability": round(
                    float(probabilities[index]) * 100,
                    2
                )
            })

        except (ValueError, TypeError):
            continue

    return predictions


# --------------------------------
# 5. ENTRY POINT
# --------------------------------

if __name__ == "__main__":

    model = load_model()

    print("\nKn1ghtma4e AI - Move Prediction")

    fen = input("\nEnter chess FEN: ")

    predictions = predict_moves(fen)

    print("\n========== TOP PREDICTED MOVES ==========")

    if not predictions:
        print("No legal predictions found.")

    else:

        for rank, prediction in enumerate(
            predictions, start=1
        ):

            print(
                f"{rank}. {prediction['move']} "
                f"- {prediction['probability']}%"
            )

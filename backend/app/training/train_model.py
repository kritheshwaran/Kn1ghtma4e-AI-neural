
import json
import chess
import numpy as np
import joblib

from pathlib import Path
from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score


# --------------------------------
# 1. PROJECT PATHS
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

USERNAME = "krithesh_007"

DATA_FILE = (
    PROJECT_ROOT / "data" / "processed" /
    f"{USERNAME}_positions.jsonl"
)

MODEL_DIR = PROJECT_ROOT / "models" / "krith_700"

MODEL_FILE = MODEL_DIR / "move_model.joblib"


# --------------------------------
# 2. FEN FEATURE EXTRACTION
# --------------------------------

def fen_to_features(fen):

    board = chess.Board(fen)

    features = np.zeros(781, dtype=np.uint8)

    # 768 piece-square features
    for square, piece in board.piece_map().items():

        piece_index = (
            piece.piece_type - 1
            if piece.color == chess.WHITE
            else piece.piece_type + 5
        )

        features[square * 12 + piece_index] = 1

    # Side to move
    features[768] = int(board.turn == chess.WHITE)

    # Castling rights
    features[769] = int(
        board.has_kingside_castling_rights(chess.WHITE)
    )

    features[770] = int(
        board.has_queenside_castling_rights(chess.WHITE)
    )

    features[771] = int(
        board.has_kingside_castling_rights(chess.BLACK)
    )

    features[772] = int(
        board.has_queenside_castling_rights(chess.BLACK)
    )

    # En passant file
    if board.ep_square is not None:

        file_index = chess.square_file(board.ep_square)

        features[773 + file_index] = 1

    return features


# --------------------------------
# 3. LOAD AND FILTER DATASET
# --------------------------------


def load_dataset():

    X = []
    y = []
    groups = []

    total_records = 0
    opponent_moves = 0
    invalid_records = 0

    print("Reading positions dataset...")

    with open(DATA_FILE, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            total_records += 1

            try:

                record = json.loads(line)

                # Keep only your moves
                if record.get("is_user_move") is not True:

                    opponent_moves += 1
                    continue

                # Validate required fields
                fen = record["fen"]
                move_uci = record["move_uci"]
                game_id = record["game_id"]
                user_color = record["user_color"]

                board = chess.Board(fen)

                # Check whether it is your turn
                expected_color = (
                    chess.WHITE
                    if user_color == "white"
                    else chess.BLACK
                    if user_color == "black"
                    else None
                )

                if expected_color is None:
                    raise ValueError("Invalid user color")

                if board.turn != expected_color:
                    raise ValueError(
                        "FEN turn does not match user color"
                    )

                # Convert UCI move
                move = chess.Move.from_uci(move_uci)

                # Validate original move before transformation
                if move not in board.legal_moves:
                    raise ValueError("Illegal recorded move")

                # Normalize Black positions to White's perspective
                if user_color == "black":

                    board = board.mirror()

                    move = chess.Move(
                        chess.square_mirror(move.from_square),
                        chess.square_mirror(move.to_square),
                        promotion=move.promotion
                    )

                # Extract features from normalized board
                features = fen_to_features(board.fen())

                X.append(features)

                # Target: normalized user move
                y.append(move.uci())

                # Game ID for grouped splitting
                groups.append(game_id)

            except Exception as error:

                invalid_records += 1

                print(
                    f"Invalid record at line {line_number}: {error}"
                )

    print("\n========== DATASET SUMMARY ==========")

    print("Total records:", total_records)
    print("Opponent moves filtered:", opponent_moves)
    print("Invalid user records:", invalid_records)
    print("Your valid positions:", len(X))
    print("Unique moves:", len(set(y)))
    print("Unique games:", len(set(groups)))

    if not X:
        raise ValueError("No valid user positions found!")

    if len(set(groups)) < 2:
        raise ValueError(
            "At least two games are required for splitting."
        )

    # Convert features into sparse matrix
    X = csr_matrix(
        np.asarray(X, dtype=np.uint8)
    )

    return (
        X,
        np.asarray(y),
        np.asarray(groups)
    )

# --------------------------------
# 4. MODEL EVALUATION
# --------------------------------


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    classes = model.classes_

    # Check which actual moves exist in training classes
    known_mask = np.isin(y_test, classes)

    known_count = np.sum(known_mask)
    unseen_count = len(y_test) - known_count

    print("\n========== MODEL EVALUATION ==========")

    print("Total testing positions:", len(y_test))
    print("Moves known to model:", known_count)
    print("Moves never seen in training:", unseen_count)

    # Overall accuracy
    accuracy = accuracy_score(y_test, predictions)

    print(
        "Overall Top-1 Accuracy:",
        round(accuracy * 100, 2), "%"
    )

    if known_count == 0:
        print("No known test moves available.")
        return

    # Accuracy only among moves the model has learned
    known_accuracy = accuracy_score(
        y_test[known_mask],
        predictions[known_mask]
    )

    print(
        "Known-move Top-1 Accuracy:",
        round(known_accuracy * 100, 2), "%"
    )

    # Top-K evaluation
    known_probabilities = probabilities[known_mask]
    known_targets = y_test[known_mask]

    for k in [3, 5]:

        k = min(k, len(classes))

        top_indices = np.argsort(
            known_probabilities,
            axis=1
        )[:, -k:]

        top_moves = classes[top_indices]

        correct = np.any(
            top_moves == known_targets[:, None],
            axis=1
        )

        top_accuracy = np.mean(correct)

        print(
            f"Known-move Top-{k} Accuracy:",
            round(top_accuracy * 100, 2), "%"
        )


# --------------------------------
# 5. TRAIN MODEL
# --------------------------------

def train():

    print("Loading chess dataset...")

    X, y, groups = load_dataset()

    print("\nPreparing train/test split...")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups)
    )

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    print("Training positions:", X_train.shape[0])
    print("Testing positions:", X_test.shape[0])

    print("Training games:", len(set(groups[train_indices])))
    print("Testing games:", len(set(groups[test_indices])))

    # Create classifier
    model = SGDClassifier(
        loss="log_loss",
        alpha=0.0001,
        max_iter=1000,
        tol=0.001,
        random_state=42,
        n_jobs=-1
    )

    print("\nTraining Kn1ghtma4e AI...")

    model.fit(X_train, y_train)

    print("\nTraining complete!")

    # Evaluate
    train_accuracy = model.score(X_train, y_train)

    print(
        "Training Accuracy:",
        round(train_accuracy * 100, 2),
        "%"
    )

    evaluate_model(model, X_test, y_test)

    # Save model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "feature_size": 781,
            "username": USERNAME,
            "model_name": "Kn1ghtma4e AI",
            "classes": model.classes_
        },
        MODEL_FILE
    )

    print("\n========== MODEL SAVED ==========")

    print("Location:", MODEL_FILE)
    print("Learned move classes:", len(model.classes_))


# --------------------------------
# 6. ENTRY POINT
# --------------------------------

if __name__ == "__main__":
    train()


import requests
import time
from pathlib import Path

USERNAME = "krithesh_007"

BASE_URL = f"https://api.chess.com/pub/player/{USERNAME}"

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def download_games():

    headers = {
        "User-Agent": "Kn1ghtma4eAI/1.0"
    }

    print("Fetching game archives...")

    response = requests.get(
        f"{BASE_URL}/games/archives",
        headers=headers,
        timeout=30
    )

    response.raise_for_status()

    archives = response.json().get("archives", [])

    print("Total monthly archives:", len(archives))

    output_file = OUTPUT_DIR / f"{USERNAME}.pgn"

    total_games = 0

    with open(output_file, "w", encoding="utf-8") as file:

        for index, archive in enumerate(archives, start=1):

            print(f"Downloading archive {index}/{len(archives)}")

            pgn_url = archive + "/pgn"

            response = requests.get(
                pgn_url,
                headers=headers,
                timeout=60
            )

            response.raise_for_status()

            pgn_data = response.text.strip()

            if pgn_data:
                file.write(pgn_data + "\n\n")
                total_games += pgn_data.count("[Event ")

            time.sleep(1)

    print("Download completed!")
    print("Games collected:", total_games)
    print("Saved at:", output_file)


if __name__ == "__main__":
    download_games()

"""Data sample for the paper's submission package.

Takes the first 1000 ratings of u.data in file order and adds the user's age,
gender and occupation (u.user) and the movie title and genre names (u.item,
genres joined with '|'). u.item is Latin-1; the sample is written as UTF-8.

Usage (from the repository root):
    python -m scripts.make_data_sample
    python -m scripts.make_data_sample --rows 500 --out sample.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from ghrs.data import GENRE_COLS
from ghrs.paths import DATA_DIR

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "paper" / "submission" / "movielens_100k_sample.csv"


def build_sample(rows: int, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    ratings = pd.read_csv(data_dir / "u.data", sep="\t", names=["user_id", "item_id", "rating", "timestamp"],
                          nrows=rows)
    users = pd.read_csv(data_dir / "u.user", sep="|",
                        names=["user_id", "user_age", "user_gender", "user_occupation", "zip"]).drop(columns="zip")
    genre_names = pd.read_csv(data_dir / "u.genre", sep="|", names=["name", "id"]).sort_values("id")["name"].tolist()
    items = pd.read_csv(data_dir / "u.item", sep="|", encoding="latin-1",
                        names=["item_id", "movie_title", "release", "video_release", "url", *GENRE_COLS])
    flags = items[GENRE_COLS].to_numpy(bool)
    items["genres"] = ["|".join(n for n, on in zip(genre_names, row) if on) for row in flags]
    sample = (ratings.merge(users, on="user_id", how="left", validate="many_to_one")
              .merge(items[["item_id", "movie_title", "genres"]], on="item_id", how="left", validate="many_to_one"))
    if len(sample) != rows or sample.isna().any().any() or (sample["genres"] == "").any():
        raise ValueError("the join left missing values")
    return sample


def main() -> None:
    ap = argparse.ArgumentParser(description="Write the joined MovieLens 100K sample of the submission package")
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    sample = build_sample(args.rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(args.out, index=False, encoding="utf-8", lineterminator="\n")
    print(f"Saved: {args.out} ({len(sample)} rows)")


if __name__ == "__main__":
    main()

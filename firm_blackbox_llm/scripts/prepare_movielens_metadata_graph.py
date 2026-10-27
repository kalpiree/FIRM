#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import zipfile
from pathlib import Path


MOVIELENS_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
DEFAULT_FALLBACK_MOVIES_DAT = (
    "eser/experiments/recommendation_eser/data/raw/movielens1m/ml-1m/movies.dat"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item-map", default="firm_blackbox_llm/data/kcore5/movielens1m_item_map.csv")
    parser.add_argument("--movies-dat", default="firm_blackbox_llm/data/raw/movielens1m/ml-1m/movies.dat")
    parser.add_argument("--fallback-movies-dat", default=DEFAULT_FALLBACK_MOVIES_DAT)
    parser.add_argument("--raw-dir", default="firm_blackbox_llm/data/raw/movielens1m")
    parser.add_argument("--items-output", default="firm_blackbox_llm/data/metadata/movielens1m_items.csv")
    parser.add_argument("--features-output", default="firm_blackbox_llm/data/metadata/movielens1m_item_features.json")
    parser.add_argument("--edges-output", default="firm_blackbox_llm/data/metadata/movielens1m_item_graph_edges.csv")
    parser.add_argument("--stats-output", default="firm_blackbox_llm/outputs/movielens1m_metadata_stats.json")
    parser.add_argument(
        "--movie-id-offset",
        type=int,
        default=1,
        help="MovieLens-1M source ids are 1-based; CARE item_idx values are 0-based.",
    )
    return parser.parse_args()


def ensure_movies_dat(movies_dat: Path, fallback: Path, raw_dir: Path) -> Path:
    if movies_dat.exists():
        return movies_dat
    if fallback.exists():
        return fallback

    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "ml-1m.zip"
    if not archive.exists():
        print(f"[movielens-metadata] downloading {MOVIELENS_1M_URL}", flush=True)
        subprocess.run(["curl", "-L", "--fail", "--output", str(archive), MOVIELENS_1M_URL], check=True)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(raw_dir)
    if not movies_dat.exists():
        raise FileNotFoundError(f"movies.dat not found after extraction: {movies_dat}")
    return movies_dat


def parse_title_year(title: str) -> tuple[str, str]:
    match = re.search(r"\((\d{4})\)\s*$", title)
    if not match:
        return title, ""
    clean_title = title[: match.start()].strip()
    return clean_title, match.group(1)


def decade_from_year(year: str) -> str:
    if not year:
        return ""
    decade = int(year) // 10 * 10
    return f"{decade}s"


def load_movies(path: Path) -> dict[int, dict[str, object]]:
    movies = {}
    with path.open(encoding="latin-1") as handle:
        for line in handle:
            movie_id, title, genres = line.rstrip("\n").split("::")
            clean_title, year = parse_title_year(title)
            genre_list = [genre for genre in genres.split("|") if genre and genre != "(no genres listed)"]
            movies[int(movie_id)] = {
                "movie_id": int(movie_id),
                "title": clean_title,
                "raw_title": title,
                "year": year,
                "decade": decade_from_year(year),
                "genres": genre_list,
            }
    return movies


def load_item_map(path: Path) -> list[dict[str, int]]:
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"item_idx", "old_item_idx"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        for row in reader:
            rows.append({"item_idx": int(row["item_idx"]), "old_item_idx": int(row["old_item_idx"])})
    rows.sort(key=lambda row: row["item_idx"])
    return rows


def feature_list(movie: dict[str, object]) -> list[str]:
    features = []
    for genre in movie["genres"]:
        features.append(f"genre:{genre}")
    if movie["year"]:
        features.append(f"year:{movie['year']}")
    if movie["decade"]:
        features.append(f"decade:{movie['decade']}")
    return features


def label_for(movie: dict[str, object], fallback: str) -> str:
    if not movie:
        return fallback
    details = []
    if movie["year"]:
        details.append(str(movie["year"]))
    genres = movie.get("genres") or []
    if genres:
        details.append("/".join(str(genre) for genre in genres[:3]))
    suffix = f" ({'; '.join(details)})" if details else ""
    return f"{movie['title']}{suffix}"


def main() -> None:
    args = parse_args()
    movies_dat = ensure_movies_dat(Path(args.movies_dat), Path(args.fallback_movies_dat), Path(args.raw_dir))
    movies = load_movies(movies_dat)
    item_map = load_item_map(Path(args.item_map))

    items_output = Path(args.items_output)
    features_output = Path(args.features_output)
    edges_output = Path(args.edges_output)
    stats_output = Path(args.stats_output)
    items_output.parent.mkdir(parents=True, exist_ok=True)
    features_output.parent.mkdir(parents=True, exist_ok=True)
    edges_output.parent.mkdir(parents=True, exist_ok=True)
    stats_output.parent.mkdir(parents=True, exist_ok=True)

    feature_payload = {}
    matched = 0
    missing = 0
    feature_entities = set()
    with items_output.open("w", newline="", encoding="utf-8") as item_handle, edges_output.open(
        "w", newline="", encoding="utf-8"
    ) as edge_handle:
        item_writer = csv.DictWriter(
            item_handle,
            fieldnames=[
                "item_idx",
                "old_item_idx",
                "movie_id",
                "title",
                "year",
                "decade",
                "genres",
                "label",
                "matched_metadata",
            ],
        )
        edge_writer = csv.DictWriter(edge_handle, fieldnames=["item_idx", "relation", "feature"])
        item_writer.writeheader()
        edge_writer.writeheader()

        for row in item_map:
            item_idx = row["item_idx"]
            old_item_idx = row["old_item_idx"]
            movie_id = old_item_idx + args.movie_id_offset
            movie = movies.get(movie_id)
            if movie:
                matched += 1
                features = feature_list(movie)
                label = label_for(movie, f"Movie {old_item_idx}")
                title = str(movie["title"])
                year = str(movie["year"])
                decade = str(movie["decade"])
                genres = [str(genre) for genre in movie["genres"]]
            else:
                missing += 1
                features = [f"source_item:{old_item_idx}"]
                label = f"Movie {old_item_idx}"
                title = label
                year = ""
                decade = ""
                genres = []

            item_writer.writerow(
                {
                    "item_idx": item_idx,
                    "old_item_idx": old_item_idx,
                    "movie_id": movie_id,
                    "title": title,
                    "year": year,
                    "decade": decade,
                    "genres": "|".join(genres),
                    "label": label,
                    "matched_metadata": int(movie is not None),
                }
            )
            feature_payload[str(item_idx)] = {
                "item_idx": item_idx,
                "old_item_idx": old_item_idx,
                "movie_id": movie_id,
                "title": title,
                "year": year,
                "decade": decade,
                "genres": genres,
                "label": label,
                "features": features,
                "matched_metadata": bool(movie),
            }
            for feature in features:
                feature_entities.add(feature)
                if feature.startswith("genre:"):
                    relation = "has_genre"
                elif feature.startswith("year:"):
                    relation = "released_in_year"
                elif feature.startswith("decade:"):
                    relation = "released_in_decade"
                else:
                    relation = "has_source_item_feature"
                edge_writer.writerow({"item_idx": item_idx, "relation": relation, "feature": feature})

    features_output.write_text(json.dumps(feature_payload, indent=2), encoding="utf-8")
    relations = {"has_genre", "released_in_year", "released_in_decade", "has_source_item_feature"}
    stats = {
        "movies_dat": str(movies_dat),
        "item_map": args.item_map,
        "items": len(item_map),
        "matched_metadata": matched,
        "missing_metadata": missing,
        "metadata_match_rate": round(matched / len(item_map), 6) if item_map else 0.0,
        "kg_entities": len(item_map) + len(feature_entities),
        "kg_relations": len(relations),
        "items_output": str(items_output),
        "features_output": str(features_output),
        "edges_output": str(edges_output),
    }
    stats_output.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()

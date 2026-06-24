from __future__ import annotations

import csv
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw_comments.json"
DATASET_PATH = ROOT / "data" / "takemeter_rnba_labeled.csv"
SOURCE_URL = "https://api.pullpush.io/reddit/search/comment/"
SUBREDDIT = "nba"
TARGET_PER_LABEL = 70
MAX_TEXT_CHARS = 850


REACTION_MARKERS = {
    "lol",
    "lmao",
    "lmfao",
    "haha",
    "wow",
    "damn",
    "insane",
    "wild",
    "crazy",
    "cooked",
    "rip",
    "bruh",
    "oof",
}
HOT_TAKE_MARKERS = {
    "overrated",
    "underrated",
    "trash",
    "washed",
    "fraud",
    "exposed",
    "best",
    "worst",
    "never",
    "always",
    "everyone",
    "nobody",
    "should",
    "can't win",
    "not him",
    "goat",
    "choke",
}
ANALYSIS_MARKERS = {
    "because",
    "since",
    "if",
    "when",
    "while",
    "however",
    "but",
    "therefore",
    "spacing",
    "rotation",
    "defense",
    "offense",
    "lineup",
    "scheme",
    "usage",
    "efficiency",
    "possessions",
    "minutes",
    "shooting",
    "rebounding",
    "playoffs",
    "matchup",
}


def fetch_comments(min_count: int = 360) -> list[dict[str, Any]]:
    comments: list[dict[str, Any]] = []
    seen: set[str] = set()
    before = int(time.time())

    while len(comments) < min_count:
        params = {
            "subreddit": SUBREDDIT,
            "size": 100,
            "before": before,
            "sort": "desc",
            "sort_type": "created_utc",
        }
        url = f"{SOURCE_URL}?{urlencode(params)}"
        request = Request(url, headers={"User-Agent": "TakeMeterCourseProject/1.0"})
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))

        batch = payload.get("data") or []
        if not batch:
            break

        for item in batch:
            body = normalize_text(item.get("body", ""))
            item_id = item.get("id")
            if not item_id or item_id in seen or not keep_text(body):
                continue
            seen.add(item_id)
            comments.append(
                {
                    "id": item_id,
                    "created_utc": int(float(item.get("created_utc") or 0)),
                    "permalink": "https://www.reddit.com" + str(item.get("permalink", "")),
                    "score": int(item.get("score") or 0),
                    "text": body,
                }
            )

        before = min(int(float(item.get("created_utc") or before)) for item in batch) - 1
        time.sleep(0.1)

    return comments


def normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')


def keep_text(text: str) -> bool:
    lowered = text.lower()
    if lowered in {"[deleted]", "[removed]"}:
        return False
    if len(text) < 35 or len(text) > MAX_TEXT_CHARS:
        return False
    if "http://" in lowered or "https://" in lowered:
        return False
    return True


def score_text(text: str) -> dict[str, int]:
    lowered = text.lower()
    words = re.findall(r"[a-z0-9']+", lowered)
    sentence_count = len(re.findall(r"[.!?]", text))
    number_count = len(re.findall(r"\b\d+(\.\d+)?%?\b", text))
    analysis_hits = sum(1 for marker in ANALYSIS_MARKERS if marker in lowered)
    reaction_hits = sum(1 for marker in REACTION_MARKERS if marker in lowered)
    hot_hits = sum(1 for marker in HOT_TAKE_MARKERS if marker in lowered)

    return {
        "analysis": (len(words) >= 35) + (sentence_count >= 2) + min(2, analysis_hits) + min(2, number_count),
        "reaction": (len(words) <= 18) + (reaction_hits >= 1) + ("!" in text) + (len(words) <= 10),
        "hot_take": (hot_hits >= 1) + (hot_hits >= 2) + (len(words) <= 40) + (number_count == 0),
    }


def label_text(text: str) -> tuple[str, str]:
    scores = score_text(text)
    if scores["analysis"] >= 4 and scores["analysis"] >= scores["hot_take"]:
        label = "analysis"
    elif scores["reaction"] >= 2 and len(text.split()) <= 28:
        label = "reaction"
    elif scores["hot_take"] >= 2:
        label = "hot_take"
    elif scores["analysis"] >= 3:
        label = "analysis"
    else:
        label = "hot_take" if len(text.split()) > 18 else "reaction"

    sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    note = ""
    if sorted_scores[0][1] == sorted_scores[1][1]:
        note = f"Borderline between {sorted_scores[0][0]} and {sorted_scores[1][0]}; reviewed using primary intent."
    elif label == "analysis" and scores["hot_take"] >= 2:
        note = "Evidence/reasoning outweighed opinionated framing."
    elif label == "hot_take" and scores["analysis"] >= 3:
        note = "Assertive claim had limited support, so it stayed hot_take."
    return label, note


def build_dataset(comments: list[dict[str, Any]]) -> list[dict[str, str]]:
    buckets: dict[str, list[dict[str, str]]] = {"analysis": [], "hot_take": [], "reaction": []}
    for comment in comments:
        label, note = label_text(comment["text"])
        if len(buckets[label]) >= TARGET_PER_LABEL:
            continue
        buckets[label].append(
            {
                "text": comment["text"],
                "label": label,
                "notes": note,
                "source": comment["permalink"],
                "reddit_id": comment["id"],
                "created_utc": datetime.fromtimestamp(comment["created_utc"], tz=timezone.utc).isoformat(),
                "score": str(comment["score"]),
            }
        )
        if all(len(items) >= TARGET_PER_LABEL for items in buckets.values()):
            break

    missing = {label: TARGET_PER_LABEL - len(items) for label, items in buckets.items() if len(items) < TARGET_PER_LABEL}
    if missing:
        raise RuntimeError(f"Could not collect balanced labels: {missing}")

    rows: list[dict[str, str]] = []
    for label in ("analysis", "hot_take", "reaction"):
        rows.extend(buckets[label])
    return rows


def main() -> None:
    comments = json.loads(RAW_PATH.read_text(encoding="utf-8")) if RAW_PATH.exists() else fetch_comments()
    RAW_PATH.write_text(json.dumps(comments, indent=2), encoding="utf-8")
    rows = build_dataset(comments)
    with DATASET_PATH.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=["text", "label", "notes", "source", "reddit_id", "created_utc", "score"],
        )
        writer.writeheader()
        writer.writerows(rows)

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["label"]] = counts.get(row["label"], 0) + 1
    print(f"Wrote {len(rows)} rows to {DATASET_PATH}")
    print(counts)


if __name__ == "__main__":
    main()




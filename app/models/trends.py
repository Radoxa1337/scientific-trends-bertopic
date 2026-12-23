import json
from pathlib import Path


DATA = Path(__file__).resolve().parents[2] / "data" / "topics.json"
STATUSES = ("Растёт", "Снижается", "Стабильна", "Мало данных")


def load_report():
    return json.loads(DATA.read_text(encoding="utf-8"))


def add_counts(report, articles):
    topics = {topic["id"]: topic for topic in report["topics"]}
    for article in articles:
        year, topic_id = article["year"], article["topic"]
        counts = report["years"].setdefault(year, {"total": 0, "unassigned": 0})
        counts["total"] += 1
        if topic_id == -1:
            counts["unassigned"] += 1
        else:
            topic = topics[topic_id]["counts"]
            topic[year] = topic.get(year, 0) + 1


def compare(report, base, current):
    base_total = report["years"][base]["total"]
    current_total = report["years"][current]["total"]
    result = []
    for topic in report["topics"]:
        before = topic["counts"].get(base, 0)
        after = topic["counts"].get(current, 0)
        if before + after == 0:
            continue
        base_share = 100 * before / base_total
        current_share = 100 * after / current_total
        difference = current_share - base_share
        if before + after < 10:
            status = "Мало данных"
        elif difference >= 0.1:
            status = "Растёт"
        elif difference <= -0.1:
            status = "Снижается"
        else:
            status = "Стабильна"
        result.append({
            **topic,
            "before": before,
            "after": after,
            "base_share": base_share,
            "current_share": current_share,
            "difference": difference,
            "relative": 100 * difference / base_share if base_share else None,
            "status": status,
        })
    return sorted(result, key=lambda row: (row["status"] == "Мало данных", -abs(row["difference"])))

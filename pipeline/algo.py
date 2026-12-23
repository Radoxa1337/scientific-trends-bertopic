"""Build the small report used by the web application."""
from collections import Counter
import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
DATASET = "https://huggingface.co/datasets/mlsa-iai-msu-lab/ru_sci_bench_mteb"
DATA_REVISION = "b4de062efa0dc59434db4b089f76f46b9fe15eb9"
MODEL = "https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
YEARS = (2018, 2019, 2020, 2021)
MODEL_PATH = ROOT / "data" / "models" / "paraphrase-multilingual-MiniLM-L12-v2"
IMPORT_MODEL = ROOT / "data" / "models" / "article-topics.joblib"
REPORT = ROOT / "data" / "topics.json"
STOP_WORDS = """
а без более был была были было быть в вам вас весь во вот все всего вы где да даже для до
его ее ещё если есть же за здесь и из или им их к как ко когда кто ли либо лишь мы на над не него
нее нет ни но ну о об от по под при про раз с сам себя со так также там те тем то того тоже только
том тот тут ты у уже чем что чтобы эта эти это этой этом этот я цель статье статьи работы работа
результате результатов исследование исследования исследований автор авторы основе рамках
""".split()


def download(base, revision, remote, destination):
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".part")
    print(f"Загрузка {remote}", flush=True)
    with urlopen(f"{base}/resolve/{revision}/{remote}", timeout=60) as response:
        with temporary.open("wb") as target:
            copyfileobj(response, target)
    temporary.replace(destination)


def load_papers():
    import pyarrow.parquet as pq

    def rows(config, split, columns):
        name = f"{split}-00000-of-00001.parquet"
        path = ROOT / "data" / "raw" / "ruscibench" / f"{config}-{name}"
        download(DATASET, DATA_REVISION, f"{config}/{name}", path)
        return pq.read_table(path, columns=columns).to_pylist()

    years = {
        row["paper_id"]: row["value"]
        for split in ("train", "test")
        for row in rows("yearpubl_ru", split, ["paper_id", "value"])
    }
    papers = []
    seen = set()
    for row in rows("grnti_ru", "test", ["paper_id", "text"]):
        year = years.get(row["paper_id"])
        title, _, abstract = row["text"].partition("\n")
        title, abstract = (" ".join(part.split()) for part in (title, abstract))
        key = (title.casefold(), abstract.casefold())
        if year and year <= YEARS[-1] and title and abstract and key not in seen:
            papers.append((year, str(row["paper_id"]), title, abstract))
            seen.add(key)
    return sorted(papers)


def report_id(report):
    content = json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(content.encode("utf-8")).hexdigest()


def article_id(title, abstract):
    return sha256(f"{title.casefold()}\n{abstract.casefold()}".encode("utf-8")).hexdigest()


def embed_articles(texts):
    from .encoding import encode_minilm

    return encode_minilm(texts, MODEL_PATH, ROOT / "data" / "cache", max_length=128)


def build_report(papers, *, prepare_imports=False):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    for filename in ("tokenizer.json", "onnx/model_quint8_avx2.onnx"):
        download(MODEL, MODEL_REVISION, filename, MODEL_PATH / filename)
    texts = [f"{title}\n{abstract}" for _, _, title, abstract in papers]
    embeddings = embed_articles(texts)
    train_size = sum(year < YEARS[0] for year, _, _, _ in papers)

    model = BERTopic(
        language="multilingual",
        umap_model=UMAP(n_neighbors=15, n_components=5, metric="cosine", random_state=42),
        hdbscan_model=HDBSCAN(min_cluster_size=15, min_samples=5, prediction_data=True),
        vectorizer_model=CountVectorizer(
            ngram_range=(1, 2), token_pattern=r"(?u)\b[а-яё]{3,}\b", stop_words=STOP_WORDS,
        ),
        verbose=True,
    )
    labels, _ = model.fit_transform(texts[:train_size], embeddings[:train_size])
    predicted, _ = model.transform(texts[train_size:], embeddings[train_size:])
    by_year = {year: Counter() for year in YEARS}
    for (year, _, _, _), label in zip(papers[train_size:], predicted, strict=True):
        by_year[year][int(label)] += 1

    topics = []
    for label in sorted(set(labels) - {-1}):
        words = [word for word, weight in model.get_topic(label) if word and weight > 0]
        examples = model.get_representative_docs(label) or []
        topics.append({
            "id": int(label),
            "words": words[:6],
            "examples": [text.split("\n", 1)[0] for text in examples[:2]],
            "counts": {year: by_year[year][label] for year in YEARS},
        })
    report = {
        "source": "RuSciBench",
        "training_period": [papers[0][0], YEARS[0] - 1],
        "training_papers": train_size,
        "years": {year: {"total": sum(counts.values()), "unassigned": counts[-1]}
                  for year, counts in by_year.items()},
        "topics": topics,
    }
    if prepare_imports:
        import joblib

        # Use the same topic IDs in the statistics and in subsequent imports.
        original_ids = {article_id(title, abstract) for _, _, title, abstract in papers}
        temporary = IMPORT_MODEL.with_suffix(".part")
        joblib.dump((report_id(report), original_ids, model), temporary)
        temporary.replace(IMPORT_MODEL)
    return report


def main():
    parser = argparse.ArgumentParser(description="Сравнение тем RuSciBench")
    parser.add_argument("--prepare-imports", action="store_true", help="сохранить модель для загрузки CSV")
    args = parser.parse_args()
    papers = load_papers()
    print(f"В корпусе {len(papers)} статей", flush=True)
    report = build_report(papers, prepare_imports=args.prepare_imports)
    temporary = REPORT.with_suffix(".part")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    print(f"Готово: {REPORT}", flush=True)


if __name__ == "__main__":
    main()

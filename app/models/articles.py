import csv
from contextlib import closing
from datetime import date
from functools import lru_cache
from io import StringIO
import sqlite3

from pipeline.algo import IMPORT_MODEL, article_id, embed_articles


class UploadError(ValueError):
    pass


def read_csv(file):
    if not file or not file.filename:
        raise UploadError("Выберите CSV-файл.")
    content = file.read(1_000_001)
    if len(content) > 1_000_000:
        raise UploadError("Максимальный размер файла — 1 МБ.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise UploadError("Сохраните CSV в кодировке UTF-8.") from error

    header = text.splitlines()[0] if text else ""
    delimiter = ";" if ";" in header else ","
    reader = csv.DictReader(StringIO(text, newline=""), delimiter=delimiter, strict=True)
    articles = {}
    try:
        fields = reader.fieldnames or []
        if len(fields) != 3 or set(fields) != {"year", "title", "abstract"}:
            raise UploadError("В первой строке CSV должны быть три столбца: year, title, abstract.")
        for number, row in enumerate(reader, 2):
            if number > 201:
                raise UploadError("В одном файле может быть не более 200 статей.")
            if None in row or None in row.values():
                raise UploadError(f"Строка {number} должна содержать три поля.")
            year = row["year"].strip()
            title = " ".join(row["title"].split())
            abstract = " ".join(row["abstract"].split())
            valid_year = len(year) == 4 and year.isascii() and year.isdecimal()
            if not valid_year or not 1900 <= int(year) <= date.today().year:
                raise UploadError(f"Укажите корректный год публикации в строке {number}.")
            if not title or not abstract or len(title) > 500 or len(abstract) > 10_000:
                raise UploadError(f"Проверьте заголовок и аннотацию в строке {number}.")
            articles[article_id(title, abstract)] = (year, title, abstract)
    except csv.Error as error:
        raise UploadError("Ошибка формата CSV. Проверьте разделители и кавычки.") from error
    if not articles:
        raise UploadError("В CSV нет статей.")
    return articles, number - 1


def load_articles(database, version):
    if not database.is_file():
        return []
    with closing(sqlite3.connect(database)) as connection:
        connection.row_factory = sqlite3.Row
        if not connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'articles'"
        ).fetchone():
            return []
        rows = connection.execute(
            "SELECT article_key, year, title, topic FROM articles WHERE version = ? ORDER BY year DESC, title",
            (version,),
        )
        return [dict(row) for row in rows]


@lru_cache(maxsize=1)
def load_import_model(modified_at):
    import joblib

    return joblib.load(IMPORT_MODEL)


def import_articles(database, version, articles):
    if not IMPORT_MODEL.is_file():
        raise UploadError("Подготовьте модель командой python -m pipeline.algo --prepare-imports.")
    saved_version, original_keys, model = load_import_model(IMPORT_MODEL.stat().st_mtime_ns)
    if saved_version != version:
        raise UploadError("Модель и таблица тем относятся к разным расчётам. Подготовьте модель заново.")

    known_keys = original_keys | {row["article_key"] for row in load_articles(database, version)}
    new_articles = {key: item for key, item in articles.items() if key not in known_keys}
    if not new_articles:
        return 0

    texts = [f"{title}\n{abstract}" for year, title, abstract in new_articles.values()]
    assignments, _ = model.transform(texts, embeddings=embed_articles(texts))
    records = [
        (version, key, year, title, abstract, int(topic))
        for (key, (year, title, abstract)), topic in zip(new_articles.items(), assignments, strict=True)
    ]
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS articles (
            version TEXT NOT NULL, article_key TEXT NOT NULL, year TEXT NOT NULL,
            title TEXT NOT NULL, abstract TEXT NOT NULL, topic INTEGER NOT NULL,
            PRIMARY KEY (version, article_key)
        )""")
        before = connection.total_changes
        connection.executemany("INSERT OR IGNORE INTO articles VALUES (?, ?, ?, ?, ?, ?)", records)
        return connection.total_changes - before

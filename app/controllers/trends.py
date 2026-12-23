from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from werkzeug.exceptions import RequestEntityTooLarge

from pipeline.algo import IMPORT_MODEL, report_id

from ..models.articles import UploadError, import_articles, load_articles, read_csv
from ..models.trends import STATUSES, add_counts, compare, load_report


trends = Blueprint("trends", __name__)


@trends.get("/")
def index():
    report = load_report()
    articles = load_articles(current_app.config["ARTICLES_DB"], report_id(report))
    add_counts(report, articles)
    years = sorted(report["years"])
    base = request.args.get("base", years[-2])
    current = request.args.get("current", years[-1])
    status = request.args.get("status", "")
    article_status = request.args.get("article_status", "")
    names = {topic["id"]: " / ".join(topic["words"][:3]) for topic in report["topics"]}
    visible_articles = [row for row in articles if
                        article_status not in {"assigned", "unassigned"}
                        or (row["topic"] != -1) == (article_status == "assigned")]
    context = dict(
        years=years, base=base, current=current, report=report,
        statuses=STATUSES, status=status, import_ready=IMPORT_MODEL.is_file(),
        articles=visible_articles, total_imported=len(articles), article_status=article_status,
        topic_names=names, show_uploads="article_status" in request.args,
    )
    if base not in report["years"] or current not in report["years"] or base >= current:
        return render_template(
            "trends/index.html", **context,
            error="Выберите два разных года. Базовый год должен быть раньше года сравнения.",
        ), 400
    rows = compare(report, base, current)
    if status in STATUSES:
        rows = [row for row in rows if row["status"] == status]
    return render_template("trends/index.html", **context, rows=rows)


@trends.post("/articles/import")
def upload():
    try:
        articles, total = read_csv(request.files.get("articles"))
        count = import_articles(current_app.config["ARTICLES_DB"], report_id(load_report()), articles)
    except UploadError as error:
        flash(str(error), "error")
    except RequestEntityTooLarge:
        flash("Максимальный размер файла — 1 МБ.", "error")
    except Exception:
        current_app.logger.exception("CSV import failed")
        flash("Не удалось обработать файл. Проверьте зависимости и модель BERTopic.", "error")
    else:
        flash(f"Добавлено статей: {count}. Пропущено повторов: {total - count}.")
    return redirect(url_for("trends.index"), code=303)

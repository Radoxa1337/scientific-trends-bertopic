from pathlib import Path
from secrets import token_hex

from flask import Flask


def create_app():
    from .controllers.trends import trends

    app = Flask(__name__)
    app.config["SECRET_KEY"] = token_hex(32)
    app.config["ARTICLES_DB"] = Path(app.root_path).parent / "data" / "articles.sqlite"
    app.config["MAX_CONTENT_LENGTH"] = 1_100_000
    app.register_blueprint(trends)
    return app

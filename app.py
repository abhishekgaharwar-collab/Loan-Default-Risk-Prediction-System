"""Loan Default Risk Prediction System: Flask web application.

Start with:  python app.py   then open http://127.0.0.1:5000
"""
import csv
import io
import json
import os
import secrets
import sqlite3
from functools import wraps
from pathlib import Path

from flask import (Flask, Response, abort, flash, g, jsonify, redirect,
                   render_template, request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

import database
from ml.config import CATEGORICAL_FIELDS, FEATURES, METRICS_PATH, NUMERIC_FIELDS
from ml.predict import classify, get_bundle, predict_one, probabilities, validate

MAX_BATCH_ROWS = 1000


def csv_safe(value):
    """Stop spreadsheet programs from treating user text as a formula."""
    text = str(value)
    return "'" + text if text.startswith(("=", "+", "-", "@")) else text


def csv_response(rows, filename):
    out = io.StringIO()
    csv.writer(out).writerows(rows)
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={filename}"})


def create_app(db_path=None):
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
        DATABASE=str(db_path or Path(__file__).parent / "loan_app.db"),
        MAX_CONTENT_LENGTH=2 * 1024 * 1024,
        SESSION_COOKIE_SAMESITE="Lax",
    )
    database.init(app.config["DATABASE"])
    get_bundle()

    def db(sql, args=()):
        return database.query(app.config["DATABASE"], sql, args)

    @app.before_request
    def load_user_and_check_csrf():
        g.user = None
        if "user_id" in session:
            rows = db("SELECT id, username FROM users WHERE id = ?", (session["user_id"],))
            g.user = rows[0] if rows else None
        # Every form post must carry the token; the JSON API needs a login anyway.
        if request.method == "POST" and not request.is_json:
            token = session.get("csrf")
            if not token or request.form.get("csrf") != token:
                abort(400, "Form expired. Go back, reload the page and try again.")

    @app.context_processor
    def csrf_helper():
        session.setdefault("csrf", secrets.token_hex(16))
        return {"csrf_token": session["csrf"]}

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if g.user is None:
                if request.is_json:
                    return jsonify(error="Login required"), 401
                return redirect(url_for("login"))
            return view(*args, **kwargs)
        return wrapped

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            if len(username) < 3 or len(password) < 6:
                flash("Username needs 3+ characters and password 6+ characters.")
            else:
                try:
                    db("INSERT INTO users (username, password_hash) VALUES (?, ?)",
                       (username, generate_password_hash(password)))
                    flash("Account created. Please log in.")
                    return redirect(url_for("login"))
                except sqlite3.IntegrityError:
                    flash("That username is already taken.")
        return render_template("auth.html", mode="register")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            rows = db("SELECT * FROM users WHERE username = ?",
                      (request.form.get("username", "").strip(),))
            if rows and check_password_hash(rows[0]["password_hash"],
                                            request.form.get("password", "")):
                session.clear()
                session["user_id"] = rows[0]["id"]
                return redirect(url_for("index"))
            flash("Wrong username or password.")
        return render_template("auth.html", mode="login")

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.route("/", methods=["GET", "POST"])
    @login_required
    def index():
        values = {f: spec[1] for f, spec in NUMERIC_FIELDS.items()}
        values.update(get_bundle()["typical"])
        values.update({f: int(values[f]) for f in NUMERIC_FIELDS})
        result, errors = None, []
        if request.method == "POST":
            values = request.form.to_dict()
            name = values.get("applicant_name", "").strip()[:80] or "Unnamed applicant"
            clean, errors = validate(values)
            if not errors:
                result = predict_one(clean)
                result["name"] = name
                database.save_prediction(app.config["DATABASE"], g.user["id"], name, clean, result)
        return render_template("index.html", values=values, result=result, errors=errors,
                               numeric=NUMERIC_FIELDS, categorical=CATEGORICAL_FIELDS,
                               options=get_bundle()["options"])

    @app.route("/dashboard")
    @login_required
    def dashboard():
        counts = {r["level"]: r["n"] for r in db(
            "SELECT level, COUNT(*) AS n FROM predictions WHERE user_id = ? GROUP BY level",
            (g.user["id"],))}
        return render_template("dashboard.html", counts=counts,
                               metrics=json.loads(METRICS_PATH.read_text()))

    def my_predictions():
        return db("SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC", (g.user["id"],))

    @app.route("/history")
    @login_required
    def history():
        return render_template("history.html", rows=my_predictions())

    @app.route("/history.csv")
    @login_required
    def history_csv():
        rows = [["date", "applicant", "default_probability_%", "risk", "decision"]]
        rows += [[r["created_at"], csv_safe(r["applicant_name"]), r["probability"],
                  r["level"], r["decision"]] for r in my_predictions()]
        return csv_response(rows, "prediction_history.csv")

    @app.route("/batch", methods=["GET", "POST"])
    @login_required
    def batch():
        results, errors = [], []
        if request.method == "POST":
            upload = request.files.get("file")
            try:
                text = upload.read().decode("utf-8-sig")
                records = list(csv.DictReader(io.StringIO(text)))
            except (AttributeError, UnicodeDecodeError, csv.Error):
                records = []
            if not records:
                errors.append("Upload a CSV file with a header row and at least one applicant.")
            elif len(records) > MAX_BATCH_ROWS:
                errors.append(f"Upload at most {MAX_BATCH_ROWS} rows at a time.")
            elif missing := [f for f in FEATURES if f not in records[0]]:
                errors.append("Missing columns: " + ", ".join(missing))
            else:
                valid = []
                for number, record in enumerate(records, start=2):
                    clean, problems = validate(record)
                    if problems:
                        errors.append(f"Row {number} skipped. {problems[0]}")
                    else:
                        valid.append((record.get("applicant_name") or f"Row {number}", clean))
                if valid:
                    for (name, _), p in zip(valid, probabilities([v for _, v in valid])):
                        level, decision = classify(float(p))
                        results.append({"name": name, "probability": round(float(p) * 100, 1),
                                        "level": level, "decision": decision})
        return render_template("batch.html", results=results, errors=errors[:20])

    @app.route("/sample.csv")
    @login_required
    def sample_csv():
        lines = (Path(__file__).parent / "data" / "sample_batch.csv").read_text()
        return Response(lines, mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=sample_batch.csv"})

    @app.post("/api/predict")
    @login_required
    def api_predict():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(errors=["Send a JSON object."]), 400
        clean, errors = validate(data)
        if errors:
            return jsonify(errors=errors), 400
        return jsonify(predict_one(clean))

    return app


if __name__ == "__main__":
    create_app().run(debug=False)

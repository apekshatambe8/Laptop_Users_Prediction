"""
NEXORA AI - Machine Learning web application (Flask).

Predicts whether a person has a laptop from Age, Gender, Region, Occupation and
Income, using the "Dataset of Laptop Users" (Laptop-Users.csv, 20 rows).

Two models are available and can be compared side by side in the app:
  * Improved  - Logistic Regression with scaled/one-hot features, fitted when the
                app starts from the 20 dataset rows embedded below.
  * Original  - your saved model.pickle (an SVC), loaded as-is and never modified.

Run locally:   python app.py            -> http://localhost:5000
Production:    gunicorn app:app         (Render provides $PORT)
"""
from __future__ import annotations

import csv
import hashlib
import io
import logging
import math
import os
import pickle
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template_string, request, session
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, RepeatedStratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# =========================================================================== #
#  SETTINGS
# =========================================================================== #
APP_NAME = "NEXORA AI"
TARGET_NAME = "Laptop ownership"
CLASS_LABELS: dict[int, str] = {0: "Does not have a laptop", 1: "Has a laptop"}
UNITS = {"Age": "years", "Income": ""}   # the dataset does not state the Income unit

BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [os.environ.get("MODEL_PATH"), BASE_DIR / "model.pickle", BASE_DIR / "model_1.pickle"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("nexora")

# Exact input features, in the exact order the original model was trained on.
FEATURES = ["Age", "Gender", "Region", "Occupation", "Income"]
NUMERIC = ["Age", "Income"]
CATEGORICAL = ["Gender", "Region", "Occupation"]
# Generic sanity limits only (not taken from the dataset).
HARD_LIMITS = {"Age": (0, 120), "Income": (0, 1_000_000_000)}
MAX_HISTORY = 20

# Dataset text -> numeric codes. These are the codes the original model was
# trained with (alphabetical order, as produced by LabelEncoder), verified by
# matching the rows stored inside model.pickle against Laptop-Users.csv.
RAW_CODES = {
    "Gender": {"female": 0, "male": 1},
    "Region": {"city": 0, "countryside": 1},
    "Occupation": {"banker": 0, "officer": 1, "student": 2, "teacher": 3},
}
TARGET_CODES = {"no": 0, "yes": 1}
CATEGORY_LABELS = {n: {c: raw.capitalize() for raw, c in m.items()} for n, m in RAW_CODES.items()}

# Laptop-Users.csv (Kaggle: alyeasin/dataset-of-laptop-users), embedded as-is.
DATASET_CSV = """Age,Gender,Region,Occupation,Income,Has Laptop
14,male,city,student,0,no
34,female,city,teacher,22000,no
42,male,countryside,banker,24000,yes
30,male,countryside,teacher,25000,no
16,male,city,student,0,no
33,female,city,banker,20000,yes
26,female,city,student,8000,yes
22,male,city,student,4000,yes
28,female,countryside,teacher,12000,no
27,female,city,student,7000,yes
19,male,city,student,10000,no
26,female,city,student,11000,yes
29,female,countryside,banker,18000,yes
36,male,countryside,banker,26000,no
35,male,city,student,8000,yes
54,male,city,officer,30000,yes
15,male,city,student,2000,yes
49,female,countryside,officer,25000,yes
26,male,city,teacher,14000,no
43,male,city,banker,27000,no
"""


# =========================================================================== #
#  DATA AND MODELS
# =========================================================================== #
def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(io.StringIO(DATASET_CSV))
    X = pd.DataFrame({
        "Age": df["Age"], "Gender": df["Gender"].map(RAW_CODES["Gender"]),
        "Region": df["Region"].map(RAW_CODES["Region"]), "Occupation": df["Occupation"].map(RAW_CODES["Occupation"]),
        "Income": df["Income"],
    })[FEATURES].astype(float)
    y = df["Has Laptop"].map(TARGET_CODES)
    if X.isna().any().any() or y.isna().any():
        raise ValueError("Dataset contains values that are not in the code tables.")
    return X, y.astype(int)


def load_original():
    """Load the user's saved model. Returns (model, path, error). Never modifies it."""
    path = next((Path(c) for c in MODEL_CANDIDATES if c and Path(c).is_file()), None)
    if path is None:
        return None, None, "model.pickle was not found next to app.py."
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with open(path, "rb") as fh:
                mdl = pickle.load(fh)
        for w in caught:
            if "version" in str(w.message).lower():
                log.warning("Model load warning: %s", str(w.message).splitlines()[0])
    except Exception as exc:  # corrupt file, missing packages, version problems
        log.exception("Failed to load model")
        return None, path, f"model.pickle could not be loaded ({type(exc).__name__}: {exc})."
    names = getattr(mdl, "feature_names_in_", None)
    if not hasattr(mdl, "predict") or (names is not None and list(names) != FEATURES):
        return None, path, f"model.pickle does not match the expected inputs {FEATURES}."
    return mdl, path, None


def build_improved() -> Pipeline:
    """Standardise Age/Income, one-hot encode the categories, then Logistic Regression."""
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("clf", LogisticRegression(C=10, max_iter=1000))])


def evaluate(est, X, y) -> dict | None:
    """Honest accuracy estimates: every row is predicted by a model that never saw it."""
    try:
        loo = (cross_val_predict(clone(est), X, y, cv=LeaveOneOut()) == y).mean()
        rep = cross_val_score(clone(est), X, y, cv=RepeatedStratifiedKFold(n_splits=4, n_repeats=10, random_state=0)).mean()
        return {"loo": round(float(loo), 3), "repeated": round(float(rep), 3)}
    except Exception:
        log.exception("Could not evaluate model")
        return None


def pos_index(est) -> int:
    return list(est.classes_).index(1)


def score_fn(est, frame: pd.DataFrame) -> np.ndarray:
    """Probability of class 1 if the model has one, otherwise its decision score."""
    if hasattr(est, "predict_proba"):
        return est.predict_proba(frame)[:, pos_index(est)]
    return np.asarray(est.decision_function(frame), dtype=float).ravel()


def sensitivity(est, X) -> list[dict] | None:
    """How far each input alone can move the model's output across its range in the data."""
    try:
        base = pd.Series({n: (X[n].mode()[0] if n in CATEGORICAL else X[n].median()) for n in FEATURES})
        spans = {}
        for name in FEATURES:
            vals = np.unique(X[name]) if name in CATEGORICAL else np.linspace(X[name].min(), X[name].max(), 25)
            grid = pd.DataFrame([base.values] * len(vals), columns=FEATURES)
            grid[name] = vals
            s = score_fn(est, grid)
            spans[name] = float(s.max() - s.min())
        total = sum(spans.values()) or 1.0
        return [{"name": n, "share": round(spans[n] / total * 100, 1)} for n in sorted(spans, key=spans.get, reverse=True)]
    except Exception:
        log.exception("Could not compute input sensitivity")
        return None


def original_spec(mdl) -> list[list]:
    p = mdl.get_params() if hasattr(mdl, "get_params") else {}
    fit_shape = getattr(mdl, "shape_fit_", None)
    n_sv = getattr(mdl, "n_support_", None)
    gamma_eff = getattr(mdl, "_gamma", None)
    spec = [["Algorithm", type(mdl).__name__ + (f" ({p['kernel']} kernel)" if p.get("kernel") else "")],
            ["Regularisation (C)", p.get("C")]]
    if p.get("gamma") is not None:
        spec.append(["Gamma", f"{p['gamma']}" + (f" (effective {float(gamma_eff):.3g})" if gamma_eff is not None else "")])
    if fit_shape is not None:
        spec.append(["Training rows", int(fit_shape[0])])
    if n_sv is not None:
        spec.append(["Support vectors", " + ".join(str(int(x)) for x in n_sv)])
    spec += [["Preprocessing", "None stored in model.pickle; inputs are used exactly as entered"],
             ["Probabilities", "Supported" if hasattr(mdl, "predict_proba") else "Not supported by this model"]]
    return [r for r in spec if r[1] not in (None, "")]


X_ALL, Y_ALL = load_dataset()
ORIGINAL, MODEL_PATH, ORIGINAL_ERROR = load_original()
IMPROVED = build_improved().fit(X_ALL, Y_ALL)
BASELINE = round(float(max(Y_ALL.mean(), 1 - Y_ALL.mean())), 3)

MODELS: dict[str, dict] = {
    "improved": {
        "estimator": IMPROVED, "label": "Improved", "algorithm": "Logistic Regression",
        "description": f"Retrained on all {len(X_ALL)} dataset rows with scaled Age and Income and one-hot Gender, Region and Occupation.",
        "spec": [["Algorithm", "Logistic Regression (C=10)"],
                 ["Preprocessing", "Age and Income standardised; Gender, Region and Occupation one-hot encoded"],
                 ["Training rows", len(X_ALL)], ["Probabilities", "Supported"]],
    }
}
if ORIGINAL is not None:
    MODELS["original"] = {
        "estimator": ORIGINAL, "label": "Original", "algorithm": type(ORIGINAL).__name__,
        "description": "Your saved model.pickle, used exactly as it was trained (unscaled features).",
        "spec": original_spec(ORIGINAL),
    }
for _m in MODELS.values():
    _m["metrics"] = evaluate(_m["estimator"], X_ALL, Y_ALL)
    _m["sensitivity"] = sensitivity(_m["estimator"], X_ALL)
    _m["has_proba"] = hasattr(_m["estimator"], "predict_proba")
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "improved")
if DEFAULT_MODEL not in MODELS:
    DEFAULT_MODEL = "improved"
MODEL_ERROR = None
log.info("Models ready: %s (default %s, majority baseline %.2f)",
         {k: v["metrics"] for k, v in MODELS.items()}, DEFAULT_MODEL, BASELINE)
if ORIGINAL_ERROR:
    log.warning("Original model unavailable: %s", ORIGINAL_ERROR)


def _label(name: str, code: int) -> str:
    return CATEGORY_LABELS.get(name, {}).get(code) or f"Code {code}"


def _class_label(code: int) -> str:
    return CLASS_LABELS.get(code) or f"Class {code}"


def _fmt(v: float):
    return int(v) if float(v).is_integer() else round(float(v), 2)


def build_feature_config() -> list[dict]:
    feats = []
    for name in FEATURES:
        col = X_ALL[name]
        if name in CATEGORICAL:
            codes = sorted(RAW_CODES[name].values())
            feats.append({
                "name": name, "label": name, "type": "choice",
                "options": [{"value": c, "label": _label(name, c)} for c in codes],
                "seen": sorted(int(v) for v in col.unique()), "default": codes[0], "hint": "",
            })
        else:
            lo, hi = float(col.min()), float(col.max())
            feats.append({
                "name": name, "label": name, "type": "number", "unit": UNITS.get(name, ""),
                "min": HARD_LIMITS[name][0], "max": HARD_LIMITS[name][1], "step": 1,
                "train_min": _fmt(lo), "train_max": _fmt(hi), "default": int(round(float(col.median()))),
                "hint": f"The dataset ranges from {_fmt(lo)} to {_fmt(hi)}.",
            })
    return feats


FEATURE_CONFIG = build_feature_config()


def build_notes() -> list[str]:
    notes = [f"Only {len(X_ALL)} people are in the dataset, so accuracy figures are rough estimates "
             "and can easily be 15 to 20 points off in either direction.",
             f"Always answering \"{CLASS_LABELS[1]}\" would be right {BASELINE * 100:.0f}% of the time, "
             "which is the bar a useful model has to beat."]
    for key, m in MODELS.items():
        top = (m.get("sensitivity") or [None])[0]
        if top and top["share"] >= 90:
            notes.append(f"{m['label']} model: {top['name']} accounts for about {top['share']:.0f}% of the result, "
                         "so the other inputs have very little effect.")
    notes.append("The Improved model's regularisation strength was picked using these same rows, so its tested accuracy is "
                 "slightly optimistic. Its percentages can look very sure of themselves; do not take them literally.")
    notes.append("Predictions come from a statistical model and must not be used for real-world decisions.")
    return notes


NOTES = build_notes()


def client_config() -> dict:
    return {
        "appName": APP_NAME, "targetName": TARGET_NAME, "features": FEATURE_CONFIG,
        "classes": [{"value": c, "label": _class_label(c)} for c in (0, 1)],
        "default": DEFAULT_MODEL, "baseline": BASELINE, "rows": len(X_ALL), "notes": NOTES,
        "originalError": ORIGINAL_ERROR, "maxHistory": MAX_HISTORY,
        "models": {k: {"label": m["label"], "algorithm": m["algorithm"], "description": m["description"],
                       "spec": m["spec"], "metrics": m["metrics"], "sensitivity": m["sensitivity"],
                       "hasProba": m["has_proba"]} for k, m in MODELS.items()},
    }


# --------------------------------------------------------------------------- #
# Validation + prediction
# --------------------------------------------------------------------------- #
class ValidationError(ValueError):
    def __init__(self, errors: dict[str, str]):
        super().__init__("Invalid input")
        self.errors = errors


def parse_inputs(payload) -> dict[str, float]:
    if not isinstance(payload, dict):
        raise ValidationError({"_": "Request body must be a JSON object."})
    cfg = {f["name"]: f for f in FEATURE_CONFIG}
    errors, values = {}, {}
    for name in FEATURES:
        raw = payload.get(name)
        if raw is None or isinstance(raw, bool) or (isinstance(raw, str) and not raw.strip()):
            errors[name] = "This field is required."
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            errors[name] = "Enter a valid number."
            continue
        if not math.isfinite(v):
            errors[name] = "Enter a finite number."
            continue
        if name in CATEGORICAL:
            allowed = {o["value"] for o in cfg[name]["options"]}
            if v != int(v) or int(v) not in allowed:
                errors[name] = "Choose one of the available options."
                continue
            v = int(v)
        else:
            lo, hi = HARD_LIMITS[name]
            if not lo <= v <= hi:
                errors[name] = f"Must be between {lo:,} and {hi:,}."
                continue
        values[name] = v
    if errors:
        raise ValidationError(errors)
    return values


def range_warnings(values: dict[str, float]) -> list[str]:
    out = []
    for f in FEATURE_CONFIG:
        v = values[f["name"]]
        if f["type"] == "choice" and int(v) not in f["seen"]:
            out.append(f"{f['label']} \"{_label(f['name'], int(v))}\" does not appear in the dataset, so the model has no evidence about it.")
        elif f["type"] == "number" and (v < f["train_min"] or v > f["train_max"]):
            out.append(f"{f['label']} {_fmt(v)} is outside the range in the dataset ({f['train_min']} to {f['train_max']}), "
                       "so the model is extrapolating.")
    return out


def run_model(est, values: dict[str, float]) -> dict:
    # A DataFrame keeps the exact feature names, order and dtype the models were fitted with.
    df = pd.DataFrame([[float(values[n]) for n in FEATURES]], columns=FEATURES)
    pred = int(est.predict(df)[0])
    result = {"prediction": pred, "label": _class_label(pred)}
    if hasattr(est, "decision_function"):
        result["score"] = round(float(np.asarray(est.decision_function(df)).ravel()[0]), 4)
    if hasattr(est, "predict_proba"):
        proba = est.predict_proba(df)[0]
        result["probability"] = round(float(proba[pos_index(est)]), 4)
        result["probabilities"] = [{"class": int(c), "label": _class_label(int(c)), "value": round(float(p), 4)}
                                   for c, p in zip(est.classes_, proba)]
    return result


def describe_inputs(values: dict[str, float]) -> list[dict]:
    rows = []
    for name in FEATURES:
        v = values[name]
        if name in CATEGORICAL:
            shown = _label(name, int(v))
        else:
            unit = UNITS.get(name, "")
            shown = f"{_fmt(v):,}" + (f" {unit}" if unit else "")
        rows.append({"name": name, "value": shown})
    return rows


# --------------------------------------------------------------------------- #
# Session history (signed cookie; compact so it stays well under 4 KB)
# --------------------------------------------------------------------------- #
def get_history() -> list[dict]:
    h = session.get("h", [])
    return h if isinstance(h, list) else []


def entry_view(e: dict) -> dict:
    values = dict(zip(FEATURES, e["x"]))
    key = e.get("m", DEFAULT_MODEL)
    return {
        "id": e["i"], "time": e["t"], "prediction": e["p"], "label": _class_label(e["p"]),
        "score": e.get("s"), "probability": e.get("q"), "inputs": describe_inputs(values),
        "model": MODELS.get(key, {}).get("label", key),
    }


# --------------------------------------------------------------------------- #
# Flask app
# --------------------------------------------------------------------------- #
app = Flask(__name__)
_secret = os.environ.get("SECRET_KEY")
if not _secret:
    # Stable across gunicorn workers/restarts so sessions keep working. Set SECRET_KEY on Render for stronger security.
    seed = MODEL_PATH.read_bytes() if MODEL_PATH and MODEL_PATH.exists() else DATASET_CSV.encode()
    _secret = hashlib.sha256(b"nexora-ai:" + seed).hexdigest()
    log.warning("SECRET_KEY is not set; using a derived key. Set SECRET_KEY in production.")
app.config.update(
    SECRET_KEY=_secret,
    MAX_CONTENT_LENGTH=16 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=bool(os.environ.get("RENDER")),
    PERMANENT_SESSION_LIFETIME=60 * 60 * 24 * 7,
)
app.json.sort_keys = False


@app.after_request
def add_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "same-origin")
    resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    if request.path.startswith(("/api/", "/report", "/history")):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.errorhandler(ValidationError)
def on_validation(err: ValidationError):
    return jsonify(error="Please correct the highlighted fields.", fields=err.errors), 400


@app.errorhandler(Exception)
def on_error(err):
    from werkzeug.exceptions import HTTPException

    if isinstance(err, HTTPException):
        return jsonify(error=err.description), err.code
    log.exception("Unhandled error")
    return jsonify(error="Something went wrong on the server. Please try again."), 500


def pick_model():
    key = request.args.get("model", DEFAULT_MODEL)
    if key not in MODELS:
        raise ValidationError({"model": f"Unknown model. Choose one of {list(MODELS)}."})
    return key, MODELS[key]


@app.get("/")
def index():
    return render_template_string(PAGE, cfg=client_config(), app_name=APP_NAME)


@app.get("/health")
def health():
    return jsonify(status="ok", models=list(MODELS), original_loaded=ORIGINAL is not None)


@app.post("/api/predict")
def api_predict():
    key, info = pick_model()
    values = parse_inputs(request.get_json(silent=True))
    try:
        result = run_model(info["estimator"], values)
    except Exception:
        log.exception("Prediction failed")
        return jsonify(error="The model could not produce a prediction for these inputs."), 500

    others = []
    for okey, oinfo in MODELS.items():
        if okey == key:
            continue
        try:
            o = run_model(oinfo["estimator"], values)
            others.append({"key": okey, "label": oinfo["label"], "prediction": o["prediction"], "result": o["label"],
                           "probability": o.get("probability"), "score": o.get("score")})
        except Exception:
            log.exception("Comparison model %s failed", okey)

    hist = get_history()
    rid = int(session.get("n", 0)) + 1
    entry = {"i": rid, "t": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "x": [_fmt(values[n]) for n in FEATURES], "p": result["prediction"], "m": key}
    if "score" in result:
        entry["s"] = result["score"]
    if "probability" in result:
        entry["q"] = result["probability"]
    hist.append(entry)
    session["h"] = hist[-MAX_HISTORY:]
    session["n"] = rid
    session.permanent = True

    return jsonify(id=rid, time=entry["t"], model=key, model_label=info["label"], inputs=describe_inputs(values),
                   warnings=range_warnings(values), others=others, history_count=len(session["h"]), **result)


@app.get("/api/history")
def api_history():
    return jsonify(history=[entry_view(e) for e in reversed(get_history())])


@app.post("/api/history/clear")
def api_history_clear():
    session.pop("h", None)
    return jsonify(ok=True)


@app.get("/history.csv")
def history_csv():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "time_utc", *FEATURES, "predicted_class", "predicted_label", "probability_has_laptop", "decision_score", "model"])
    for e in get_history():
        w.writerow([e["i"], e["t"], *e["x"], e["p"], _class_label(e["p"]), e.get("q", ""), e.get("s", ""),
                    MODELS.get(e.get("m", ""), {}).get("label", e.get("m", ""))])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=nexora-ai-history.csv"})


@app.get("/report/<int:rid>")
def report(rid: int):
    entry = next((e for e in get_history() if e["i"] == rid), None)
    if entry is None:
        return jsonify(error="That prediction is no longer in your session history."), 404
    view = entry_view(entry)
    info = MODELS.get(entry.get("m", DEFAULT_MODEL), MODELS[DEFAULT_MODEL])
    html = render_template_string(REPORT, app_name=APP_NAME, target=TARGET_NAME, e=view, m=info, baseline=BASELINE,
                                  rows=len(X_ALL), generated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    return Response(html, mimetype="text/html",
                    headers={"Content-Disposition": f"attachment; filename=nexora-ai-report-{rid}.html"})


# --------------------------------------------------------------------------- #
# Downloadable report (standalone HTML; print to PDF from any browser)
# --------------------------------------------------------------------------- #
REPORT = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ app_name }} - Prediction report #{{ e.id }}</title>
<style>
body{margin:0;background:#12101C;color:#fff;font-family:Inter,'Segoe UI',system-ui,sans-serif;line-height:1.55}
.wrap{max-width:760px;margin:0 auto;padding:40px 20px}
.head{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;border-bottom:1px solid rgba(167,139,250,.3);padding-bottom:18px;margin-bottom:24px}
h1{margin:0;font-size:28px;letter-spacing:.04em}h1 span{color:#A78BFA}
.sub{color:#D4D0E0;font-size:14px}
.card{background:#1B1730;border:1px solid rgba(167,139,250,.18);border-radius:16px;padding:22px;margin-bottom:18px}
.card h2{margin:0 0 12px;font-size:13px;text-transform:uppercase;letter-spacing:.14em;color:#A78BFA}
.big{font-size:34px;font-weight:800;margin:0}
table{width:100%;border-collapse:collapse}td{padding:9px 0;border-bottom:1px solid rgba(167,139,250,.14)}td:last-child{text-align:right;font-weight:600}
tr:last-child td{border-bottom:0}
.note{font-size:13px;color:#D4D0E0}
@media print{body{background:#fff;color:#111}.card{background:#fff;border-color:#ccc}.sub,.note{color:#444}h1 span,.card h2{color:#6D28D9}}
</style></head><body><div class="wrap">
<div class="head"><div><h1>NEXORA <span>AI</span></h1><div class="sub">Prediction report #{{ e.id }}</div></div>
<div class="sub">Predicted {{ e.time }}<br>Generated {{ generated }}</div></div>
<div class="card"><h2>{{ target }}</h2><p class="big">{{ e.label }}</p>
<div class="sub">{% if e.probability is not none %}Estimated probability of "Has a laptop": {{ '%.0f' % (e.probability * 100) }}%{% elif e.score is not none %}Decision score {{ '%.3f' % e.score }} (not a probability){% endif %}</div></div>
<div class="card"><h2>Inputs</h2><table>{% for r in e.inputs %}<tr><td>{{ r.name }}</td><td>{{ r.value }}</td></tr>{% endfor %}</table></div>
<div class="card"><h2>Model</h2><table>
<tr><td>Model used</td><td>{{ m.label }} ({{ m.algorithm }})</td></tr>
{% if m.metrics %}<tr><td>Cross-validated accuracy</td><td>{{ '%.0f' % (m.metrics.loo * 100) }}% (always guessing the majority: {{ '%.0f' % (baseline * 100) }}%)</td></tr>{% endif %}
<tr><td>Dataset size</td><td>{{ rows }} rows</td></tr></table></div>
<p class="note">With so few rows, accuracy figures are rough estimates. Predictions must not be used for real-world decisions.</p>
</div></body></html>"""


# --------------------------------------------------------------------------- #
# Web page (HTML + CSS + JavaScript, embedded)
# --------------------------------------------------------------------------- #
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>{{ app_name }} | Laptop Ownership Predictor</title>
<meta name="description" content="NEXORA AI is a machine learning prediction platform that predicts laptop ownership and compares an improved model with your original one.">
<meta name="theme-color" content="#12101C">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='9' fill='%237C3AED'/%3E%3Cpath d='M9 23V9l14 14V9' fill='none' stroke='white' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Sora:wght@600;700;800&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#12101C; --surface:#1B1730; --surface-2:#231D3D; --surface-3:#2D2650;
  --primary:#7C3AED; --primary-2:#9255F5; --secondary:#A78BFA; --accent:#C4B5FD;
  --text:#FFFFFF; --muted:#D4D0E0; --faint:#A59FBA;
  --border:rgba(167,139,250,.16); --border-strong:rgba(196,181,253,.38);
  --danger:#FF7A90; --warn:#F5C26B;
  --radius:20px; --shadow:0 22px 46px -22px rgba(0,0,0,.8),0 2px 6px rgba(0,0,0,.3);
  --glow:0 0 0 1px rgba(167,139,250,.28),0 14px 38px -12px rgba(124,58,237,.65);
  --font:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif; --display:'Sora','Inter',system-ui,sans-serif;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth;-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--text);font-family:var(--font);line-height:1.6;-webkit-font-smoothing:antialiased;
  background-image:radial-gradient(900px 540px at 88% -6%,rgba(124,58,237,.30),transparent 62%),radial-gradient(760px 520px at -8% 38%,rgba(167,139,250,.12),transparent 60%);background-repeat:no-repeat}
button,input{font:inherit;color:inherit}
a{color:var(--secondary)}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
[hidden]{display:none!important}
svg.i{width:20px;height:20px;fill:none;stroke:currentColor;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round;flex:none}
.wrap{max-width:1180px;margin:0 auto;padding:0 22px}
section{scroll-margin-top:84px}

/* header */
header.top{position:sticky;top:0;z-index:50;background:rgba(18,16,28,.78);backdrop-filter:blur(14px);border-bottom:1px solid var(--border)}
.bar{display:flex;align-items:center;gap:20px;height:70px}
.brand{display:flex;align-items:center;gap:12px;text-decoration:none;color:#fff}
.logo{width:42px;height:42px;border-radius:13px;background:linear-gradient(135deg,var(--primary),var(--secondary));display:grid;place-items:center;box-shadow:var(--glow)}
.logo svg{width:22px;height:22px;fill:none;stroke:#fff;stroke-width:3;stroke-linecap:round;stroke-linejoin:round}
.brand b{font-family:var(--display);font-size:19px;letter-spacing:.07em;display:block;line-height:1.1}
.brand b span{color:var(--secondary)}
.brand small{display:block;color:var(--faint);font-size:11.5px;letter-spacing:.03em}
nav.menu{display:flex;gap:4px;margin-left:auto;align-items:center}
nav.menu a{color:var(--muted);text-decoration:none;font-weight:600;font-size:14.5px;padding:9px 15px;border-radius:999px;transition:.18s}
nav.menu a:hover{background:rgba(167,139,250,.12);color:#fff}
nav.menu a.active{background:rgba(124,58,237,.28);color:#fff}
.burger{display:none;margin-left:auto;width:44px;height:44px;border-radius:12px;border:1px solid var(--border);background:var(--surface);cursor:pointer;place-items:center}

/* buttons */
.btn{display:inline-flex;align-items:center;justify-content:center;gap:10px;border:0;cursor:pointer;border-radius:14px;padding:14px 24px;font-weight:700;font-size:15px;transition:.2s;text-decoration:none;color:#fff}
.btn.primary{background:linear-gradient(135deg,var(--primary),var(--primary-2));box-shadow:0 16px 32px -14px rgba(124,58,237,1)}
.btn.primary:hover{transform:translateY(-2px);box-shadow:0 20px 38px -14px rgba(124,58,237,1)}
.btn.primary:active{transform:none}
.btn.ghost{background:rgba(167,139,250,.1);border:1px solid var(--border-strong)}
.btn.ghost:hover{background:rgba(167,139,250,.2);transform:translateY(-1px)}
.btn.danger{background:rgba(255,122,144,.1);border:1px solid rgba(255,122,144,.4);color:var(--danger)}
.btn.danger:hover{background:rgba(255,122,144,.2)}
.btn.sm{padding:10px 16px;font-size:14px}
.btn[disabled]{opacity:.55;cursor:not-allowed;transform:none}
.spin{width:18px;height:18px;border-radius:50%;border:2.5px solid rgba(255,255,255,.35);border-top-color:#fff;animation:sp .7s linear infinite}
@keyframes sp{to{transform:rotate(360deg)}}

/* hero */
.hero{padding:56px 0 30px}
.hero-grid{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(0,.95fr);gap:40px;align-items:center}
.eyebrow{display:inline-flex;align-items:center;gap:8px;font-size:12px;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:var(--accent);padding:7px 15px;border-radius:999px;border:1px solid var(--border-strong);background:rgba(124,58,237,.16)}
.hero h1{font-family:var(--display);font-size:clamp(36px,5.6vw,66px);line-height:1.03;margin:20px 0 16px;letter-spacing:-.025em}
.grad{background:linear-gradient(90deg,#fff 0%,var(--accent) 45%,var(--secondary) 100%);-webkit-background-clip:text;background-clip:text;color:transparent}
.lead{color:var(--muted);font-size:clamp(16px,1.5vw,19px);max-width:54ch;margin:0}
.cta{display:flex;gap:12px;flex-wrap:wrap;margin-top:30px}
.trust{display:flex;gap:10px 22px;flex-wrap:wrap;margin-top:28px;color:var(--faint);font-size:13.5px;font-weight:500}
.trust span{display:inline-flex;align-items:center;gap:8px}.trust svg{color:var(--accent);width:18px;height:18px}
.art{position:relative}
.art svg{width:100%;height:auto;display:block;filter:drop-shadow(0 30px 50px rgba(0,0,0,.55))}
.art .pulse{animation:pulse 3.4s ease-in-out infinite}
@keyframes pulse{0%,100%{opacity:.5}50%{opacity:1}}
.art .float{animation:floaty 6s ease-in-out infinite}
@keyframes floaty{0%,100%{transform:translateY(0)}50%{transform:translateY(-9px)}}

/* feature strip */
.strip{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px;margin:34px 0 10px}
.card{background:linear-gradient(180deg,var(--surface),#171329);border:1px solid var(--border);border-radius:var(--radius);box-shadow:var(--shadow)}
.pad{padding:26px}
.fcard{padding:22px;display:flex;gap:16px;align-items:flex-start;transition:.22s}
.fcard:hover{transform:translateY(-4px);border-color:var(--border-strong)}
.fcard .pic{width:64px;height:64px;flex:none;border-radius:18px;background:linear-gradient(135deg,rgba(124,58,237,.4),rgba(196,181,253,.12));display:grid;place-items:center;border:1px solid var(--border-strong)}
.fcard .pic svg{width:34px;height:34px;fill:none;stroke:var(--accent);stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
.fcard h3{margin:0 0 4px;font-size:16px;font-family:var(--display)}.fcard p{margin:0;color:var(--faint);font-size:14px}

/* sections */
.sec{padding:48px 0 10px}
.sec-head{margin-bottom:22px}
.sec-head h2{font-family:var(--display);font-size:clamp(26px,3.4vw,36px);margin:12px 0 6px;letter-spacing:-.015em}
.sec-head p{margin:0;color:var(--muted);max-width:62ch}
.banner{display:flex;gap:12px;align-items:flex-start;padding:14px 16px;border-radius:14px;margin:18px 0;font-size:14px;border:1px solid}
.banner.err{background:rgba(255,122,144,.1);border-color:rgba(255,122,144,.4);color:#ffd0d8}

/* predict */
.predict-grid{display:grid;grid-template-columns:minmax(0,1.08fr) minmax(0,.92fr);gap:22px;align-items:start}
.form-head{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:22px}
.form-head h3{margin:0;font-family:var(--display);font-size:20px}.form-head p{margin:4px 0 0;color:var(--faint);font-size:14px}
.fields{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px}
.field.wide{grid-column:1/-1}
.field label,.field .lbl{display:flex;justify-content:space-between;align-items:baseline;gap:8px;font-weight:600;font-size:14px;margin-bottom:8px}
.field label em,.field .lbl em{font-style:normal;color:var(--faint);font-size:12px;font-weight:500}
.input{position:relative}
.input input{width:100%;padding:15px 16px;border-radius:14px;border:1px solid var(--border);background:rgba(18,16,28,.75);font-size:16px;font-weight:600;transition:.18s;-moz-appearance:textfield}
.input input::-webkit-inner-spin-button,.input input::-webkit-outer-spin-button{-webkit-appearance:none}
.input input:hover{border-color:var(--border-strong)}
.input input:focus{outline:none;border-color:var(--secondary);box-shadow:0 0 0 4px rgba(167,139,250,.2)}
.input input.bad{border-color:var(--danger);box-shadow:0 0 0 4px rgba(255,122,144,.12)}
.input .unit{position:absolute;right:14px;top:50%;transform:translateY(-50%);color:var(--faint);font-size:12.5px;pointer-events:none}
.input select{width:100%;padding:15px 46px 15px 16px;border-radius:14px;border:1px solid var(--border);color:#fff;font-size:16px;font-weight:600;cursor:pointer;transition:.18s;-webkit-appearance:none;appearance:none;
  background:rgba(18,16,28,.75) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23C4B5FD' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m6 9 6 6 6-6'/%3E%3C/svg%3E") no-repeat right 16px center/18px}
.input select:hover{border-color:var(--border-strong)}
.input select:focus{outline:none;border-color:var(--secondary);box-shadow:0 0 0 4px rgba(167,139,250,.2)}
.input select.bad{border-color:var(--danger);box-shadow:0 0 0 4px rgba(255,122,144,.12)}
.input select option{background:#1B1730;color:#fff}
.hint{font-size:12.5px;color:var(--faint);margin:7px 0 0}
.err-msg{font-size:12.5px;color:var(--danger);margin:6px 0 0}
.form-actions{display:flex;gap:12px;flex-wrap:wrap;margin-top:28px}
.form-actions .btn.primary{flex:1;min-width:190px}
.result{position:sticky;top:90px;min-height:430px;display:flex;flex-direction:column}
.empty{margin:auto;text-align:center;padding:26px 8px;color:var(--faint);font-size:14px}
.empty svg{width:170px;height:auto;margin-bottom:8px}
.empty b{display:block;color:#fff;font-family:var(--display);font-size:18px;margin-bottom:4px}
.res-top{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:14px}
.res-label{font-size:12px;letter-spacing:.16em;text-transform:uppercase;color:var(--accent);font-weight:700}
.chip{display:inline-flex;align-items:center;padding:6px 13px;border-radius:999px;background:rgba(167,139,250,.12);border:1px solid var(--border);color:var(--accent);font-size:12.5px;font-weight:700}
.verdict{border-radius:20px;padding:24px;background:linear-gradient(135deg,rgba(124,58,237,.62),rgba(167,139,250,.2));border:1px solid var(--border-strong);box-shadow:var(--glow);animation:pop .5s cubic-bezier(.2,.9,.3,1.2)}
.verdict.c0{background:linear-gradient(135deg,rgba(167,139,250,.24),rgba(27,23,48,.5))}
@keyframes pop{from{opacity:0;transform:scale(.94)}to{opacity:1;transform:none}}
.verdict .big{font-family:var(--display);font-size:clamp(28px,3.4vw,40px);font-weight:700;line-height:1.1;margin:6px 0 4px;word-break:break-word}
.verdict .meta{color:var(--muted);font-size:13.5px}
.meter{margin:22px 0 4px}
.meter-bar{position:relative;height:12px;border-radius:999px;background:linear-gradient(90deg,rgba(196,181,253,.35),var(--primary))}
.meter-bar::after{content:"";position:absolute;left:50%;top:-4px;bottom:-4px;width:2px;background:rgba(255,255,255,.55)}
.meter-knob{position:absolute;top:50%;width:22px;height:22px;border-radius:50%;background:#fff;border:4px solid var(--primary);transform:translate(-50%,-50%);box-shadow:0 4px 14px rgba(0,0,0,.55);transition:left .7s cubic-bezier(.2,.8,.2,1);z-index:2}
.meter-ends{display:flex;justify-content:space-between;font-size:12px;color:var(--muted);margin-top:11px;gap:10px}
.meter-ends span:last-child{text-align:right}
.note-box{margin:10px 0 0;font-size:12.5px;color:var(--faint)}
.kv{list-style:none;margin:16px 0 0;padding:0;border-radius:14px;border:1px solid var(--border);overflow:hidden}
.kv li{display:flex;justify-content:space-between;gap:12px;padding:10px 14px;font-size:14px;background:rgba(18,16,28,.35)}
.kv li:nth-child(even){background:rgba(18,16,28,.6)}
.kv li span:first-child{color:var(--muted)}.kv li b{text-align:right}
.proba{display:grid;gap:8px;margin-top:14px}
.proba div{display:grid;grid-template-columns:110px 1fr 54px;gap:10px;align-items:center;font-size:13px}
.proba i{display:block;height:9px;border-radius:99px;background:var(--surface-3);overflow:hidden}.proba i b{display:block;height:100%;background:linear-gradient(90deg,var(--primary),var(--secondary))}
.warns{display:grid;gap:8px;margin-top:14px}
.warns p{margin:0;padding:10px 12px;border-radius:12px;background:rgba(245,194,107,.1);border:1px solid rgba(245,194,107,.35);color:#fbe3b4;font-size:13px}
.res-actions{display:flex;gap:10px;flex-wrap:wrap;margin-top:18px}
.res-actions .btn{flex:1;min-width:150px;padding:12px 16px;font-size:14px}

/* model switch */
.modelpick{display:flex;align-items:center;gap:12px 14px;flex-wrap:wrap;margin:0 0 22px;padding:12px 14px;border-radius:16px;background:rgba(124,58,237,.1);border:1px solid var(--border)}
.modelpick .lbl{font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--accent);font-weight:700}
.seg{display:inline-flex;padding:4px;border-radius:12px;background:rgba(18,16,28,.8);border:1px solid var(--border);gap:4px}
.seg button{border:0;background:transparent;color:var(--muted);font-weight:700;font-size:14px;padding:9px 16px;border-radius:9px;cursor:pointer;transition:.18s}
.seg button:hover{color:#fff;background:rgba(167,139,250,.14)}
.seg button[aria-pressed="true"]{background:linear-gradient(135deg,var(--primary),var(--primary-2));color:#fff;box-shadow:0 8px 18px -10px rgba(124,58,237,1)}
.modelpick .acc{font-size:13px;color:var(--muted);margin-left:auto}
.modelpick .acc b{color:#fff}
.vs{margin-top:14px;padding:12px 14px;border-radius:14px;border:1px solid var(--border);background:rgba(18,16,28,.5);font-size:13.5px;color:var(--muted)}
.vs b{color:#fff}
.vs.diff{border-color:rgba(245,194,107,.45);background:rgba(245,194,107,.08)}
.acc-row{display:grid;grid-template-columns:150px 1fr 58px;gap:12px;align-items:center;font-size:14px}
.acc-row i{display:block;height:12px;border-radius:99px;background:var(--surface-3);overflow:hidden;position:relative}
.acc-row i b{display:block;height:100%;width:0;border-radius:99px;background:linear-gradient(90deg,var(--primary),var(--secondary));transition:width .9s cubic-bezier(.2,.8,.2,1)}
.acc-row.base i b{background:linear-gradient(90deg,#6b6483,#8d86a6)}
.acc-row em{font-style:normal;text-align:right;font-weight:700}
.about-head{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap}
/* history + about */
.toolbar{display:flex;gap:12px;flex-wrap:wrap;align-items:center;justify-content:space-between;margin-bottom:14px}
.toolbar h3{margin:0;font-family:var(--display);font-size:20px}.toolbar p{margin:4px 0 0;color:var(--faint);font-size:14px}
.table-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{padding:13px 14px;text-align:left;white-space:nowrap;border-bottom:1px solid var(--border)}
th{font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:var(--faint);font-weight:700}
tbody tr{transition:.15s}tbody tr:hover{background:rgba(167,139,250,.07)}
.tag{display:inline-block;padding:4px 12px;border-radius:999px;font-weight:700;font-size:12.5px;background:rgba(124,58,237,.34);border:1px solid var(--border-strong)}
.tag.c0{background:rgba(167,139,250,.12)}
.icon-link{color:var(--accent);display:inline-flex;align-items:center;gap:6px;font-weight:600;text-decoration:none;font-size:13px}
.icon-link:hover{color:#fff}
.hist-empty{text-align:center;padding:42px 10px;color:var(--faint)}
.hist-empty b{display:block;color:#fff;font-family:var(--display);font-size:18px}
.about-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px}
.about-grid h3{margin:0;font-family:var(--display);font-size:19px}.about-grid .sub{margin:4px 0 0;color:var(--faint);font-size:14px}
.spec{display:grid;margin-top:14px}
.spec div{display:flex;justify-content:space-between;gap:16px;padding:12px 0;border-bottom:1px solid var(--border);font-size:14px}
.spec div:last-child{border:0}.spec span{color:var(--muted)}.spec b{text-align:right;word-break:break-word}
.bars{display:grid;gap:14px;margin-top:16px}
.bar-row{display:grid;grid-template-columns:100px 1fr 54px;gap:12px;align-items:center;font-size:14px}
.bar-row i{display:block;height:11px;border-radius:99px;background:var(--surface-3);overflow:hidden}
.bar-row i b{display:block;height:100%;width:0;border-radius:99px;background:linear-gradient(90deg,var(--primary),var(--secondary));transition:width .9s cubic-bezier(.2,.8,.2,1)}
.bar-row em{font-style:normal;text-align:right;font-weight:700}
.notes{margin:14px 0 0;padding:0;list-style:none;display:grid;gap:10px}
.notes li{padding:12px 14px;border-radius:12px;background:rgba(245,194,107,.08);border:1px solid rgba(245,194,107,.28);color:#f5e2bd;font-size:13.5px}

/* footer */
footer.foot{margin-top:64px;border-top:1px solid var(--border);background:linear-gradient(180deg,transparent,rgba(27,23,48,.7))}
.foot-grid{display:grid;grid-template-columns:minmax(0,1.4fr) repeat(2,minmax(0,.8fr));gap:30px;padding:40px 0 26px}
.foot p{color:var(--faint);font-size:14px;margin:12px 0 0;max-width:46ch}
.foot h4{margin:0 0 12px;font-size:12px;letter-spacing:.16em;text-transform:uppercase;color:var(--secondary)}
.foot a.l{display:block;color:var(--muted);text-decoration:none;font-size:14px;padding:4px 0}.foot a.l:hover{color:#fff}
.foot-bottom{border-top:1px solid var(--border);padding:18px 0 30px;color:var(--faint);font-size:12.5px;display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}
.toast{position:fixed;left:50%;bottom:26px;transform:translate(-50%,24px);background:var(--surface-3);border:1px solid var(--border-strong);color:#fff;padding:12px 18px;border-radius:14px;font-weight:600;font-size:14px;box-shadow:var(--shadow);opacity:0;pointer-events:none;transition:.28s;z-index:99;max-width:calc(100vw - 32px)}
.toast.show{opacity:1;transform:translate(-50%,0)}

@media (max-width:960px){
  .burger{display:grid}
  nav.menu{position:absolute;top:70px;left:0;right:0;flex-direction:column;align-items:stretch;gap:4px;padding:12px 22px 18px;background:rgba(18,16,28,.97);border-bottom:1px solid var(--border);display:none;margin:0}
  nav.menu.open{display:flex}
  nav.menu a{padding:13px 14px}
  .hero-grid,.predict-grid,.about-grid{grid-template-columns:1fr}
  .art{max-width:520px}
  .strip{grid-template-columns:1fr}
  .result{position:static;min-height:0}
  .foot-grid{grid-template-columns:1fr 1fr}.foot-grid>div:first-child{grid-column:1/-1}
}
@media (max-width:560px){
  .wrap{padding:0 16px}.hero{padding-top:34px}
  .fields{grid-template-columns:1fr}.pad{padding:20px}
  .acc-row{grid-template-columns:96px 1fr 52px}.modelpick .acc{margin-left:0;width:100%}
  .cta .btn{flex:1}.brand small{display:none}
  .foot-grid{grid-template-columns:1fr}
}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}html{scroll-behavior:auto}}
</style>
</head>
<body>
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <defs>
    <symbol id="i-bolt" viewBox="0 0 24 24"><path d="M13 2 4 14h7l-1 8 9-12h-7z"/></symbol>
    <symbol id="i-down" viewBox="0 0 24 24"><path d="M12 3v12"/><path d="m7 11 5 5 5-5"/><path d="M5 20h14"/></symbol>
    <symbol id="i-reset" viewBox="0 0 24 24"><path d="M3.5 12a8.5 8.5 0 1 0 2.7-6.2"/><path d="M3.5 4.5v4.8h4.8"/></symbol>
    <symbol id="i-trash" viewBox="0 0 24 24"><path d="M4 7h16M10 11v6M14 11v6"/><path d="M6 7l1 13h10l1-13M9 7V4h6v3"/></symbol>
    <symbol id="i-layers" viewBox="0 0 24 24"><path d="m12 3 9 5-9 5-9-5z"/><path d="m3 13 9 5 9-5"/></symbol>
    <symbol id="i-menu" viewBox="0 0 24 24"><path d="M4 7h16M4 12h16M4 17h16"/></symbol>
    <symbol id="i-check" viewBox="0 0 24 24"><path d="M5 12.5 10 17.5 19 7"/></symbol>
    <symbol id="i-table" viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="3"/><path d="M3 10h18M9 10v10"/></symbol>
    <symbol id="i-warn" viewBox="0 0 24 24"><path d="M12 4 2.8 19.5h18.4z"/><path d="M12 10v4.5M12 17.6v.1"/></symbol>
  </defs>
</svg>

<header class="top">
  <div class="wrap bar">
    <a class="brand" href="#home" aria-label="NEXORA AI home">
      <span class="logo" aria-hidden="true"><svg viewBox="0 0 32 32"><path d="M9 23V9l14 14V9"/></svg></span>
      <span><b>NEXORA <span>AI</span></b><small>Machine learning prediction platform</small></span>
    </a>
    <button class="burger" id="burger" type="button" aria-label="Toggle menu" aria-expanded="false" aria-controls="menu"><svg class="i"><use href="#i-menu"/></svg></button>
    <nav class="menu" id="menu" aria-label="Main">
      <a href="#home" data-s="home">Home</a>
      <a href="#predict" data-s="predict">Predict</a>
      <a href="#history" data-s="history">History</a>
      <a href="#about" data-s="about">About model</a>
    </nav>
  </div>
</header>

<main>
<div class="wrap">

  <!-- HERO -->
  <section class="hero" id="home">
    <div class="hero-grid">
      <div>
        <span class="eyebrow"><svg class="i" style="width:16px;height:16px"><use href="#i-bolt"/></svg>Powered by machine learning</span>
        <h1><span class="grad">Smarter predictions,</span><br>in a single click.</h1>
        <p class="lead" id="homeLead"></p>
        <div class="cta">
          <a class="btn primary" href="#predict">Start predicting <svg class="i"><use href="#i-bolt"/></svg></a>
          <a class="btn ghost" href="#about">Explore the model</a>
        </div>
        <div class="trust">
          <span><svg class="i"><use href="#i-check"/></svg>Validated inputs</span>
          <span><svg class="i"><use href="#i-check"/></svg>Instant results</span>
          <span><svg class="i"><use href="#i-check"/></svg>Downloadable reports</span>
        </div>
      </div>
      <div class="art" aria-hidden="true">
        <svg viewBox="0 0 480 380" role="img">
          <defs>
            <linearGradient id="g1" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#7C3AED"/><stop offset="1" stop-color="#C4B5FD"/></linearGradient>
            <radialGradient id="g2" cx=".5" cy=".5" r=".5"><stop offset="0" stop-color="#7C3AED" stop-opacity=".6"/><stop offset="1" stop-color="#7C3AED" stop-opacity="0"/></radialGradient>
            <linearGradient id="g3" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2D2650"/><stop offset="1" stop-color="#1B1730"/></linearGradient>
          </defs>
          <rect x="6" y="6" width="468" height="368" rx="32" fill="#161227" stroke="rgba(196,181,253,.3)"/>
          <circle cx="250" cy="190" r="170" fill="url(#g2)" class="pulse"/>
          <g stroke="rgba(167,139,250,.13)"><path d="M36 80H444M36 150H444M36 220H444M36 290H444"/><path d="M80 30V350M170 30V350M260 30V350M350 30V350M430 30V350"/></g>
          <rect x="70" y="62" width="340" height="226" rx="22" fill="url(#g3)" stroke="rgba(196,181,253,.35)"/>
          <rect x="70" y="62" width="340" height="38" rx="22" fill="rgba(124,58,237,.3)"/>
          <g fill="#C4B5FD"><circle cx="94" cy="81" r="5"/><circle cx="112" cy="81" r="5" opacity=".6"/><circle cx="130" cy="81" r="5" opacity=".35"/></g>
          <path d="M96 262C160 244 180 160 244 176S330 118 384 112" fill="none" stroke="rgba(167,139,250,.28)" stroke-width="20" stroke-linecap="round"/>
          <path d="M96 262C160 244 180 160 244 176S330 118 384 112" fill="none" stroke="url(#g1)" stroke-width="4.5" stroke-linecap="round"/>
          <g fill="#A78BFA"><circle cx="114" cy="236" r="7"/><circle cx="150" cy="258" r="6"/><circle cx="176" cy="214" r="7"/><circle cx="140" cy="204" r="5"/><circle cx="214" cy="228" r="6"/><circle cx="196" cy="256" r="5"/><circle cx="262" cy="212" r="6"/></g>
          <g fill="#7C3AED" stroke="#fff" stroke-width="2"><circle cx="232" cy="144" r="7"/><circle cx="282" cy="150" r="8"/><circle cx="326" cy="132" r="7"/><circle cx="364" cy="150" r="6"/><circle cx="312" cy="170" r="6"/><circle cx="378" cy="128" r="7"/><circle cx="262" cy="124" r="5"/></g>
          <g class="float"><rect x="22" y="300" width="164" height="52" rx="16" fill="#241E3F" stroke="rgba(196,181,253,.4)"/><circle cx="48" cy="326" r="9" fill="#A78BFA"/><text x="66" y="322" font-size="10" fill="#D4D0E0" font-family="Inter,sans-serif" font-weight="600">INPUTS</text><text x="66" y="340" font-size="14" fill="#fff" font-family="Inter,sans-serif" font-weight="700">Validated</text></g>
          <g class="float" style="animation-delay:-3s"><rect x="296" y="24" width="160" height="52" rx="16" fill="#241E3F" stroke="rgba(196,181,253,.4)"/><circle cx="322" cy="50" r="9" fill="#7C3AED"/><text x="340" y="46" font-size="10" fill="#D4D0E0" font-family="Inter,sans-serif" font-weight="600">MODEL</text><text id="artModel" x="340" y="64" font-size="14" fill="#fff" font-family="Inter,sans-serif" font-weight="700">Machine learning</text></g>
        </svg>
      </div>
    </div>

    <div class="strip">
      <div class="card fcard"><div class="pic"><svg viewBox="0 0 24 24"><path d="M12 3 4 6v6c0 4.5 3.2 7.6 8 9 4.8-1.4 8-4.5 8-9V6z"/><path d="m8.8 12.2 2.4 2.4 4.2-4.6"/></svg></div><div><h3>Reliable inputs</h3><p>Every field is checked on the page and again on the server before the model runs.</p></div></div>
      <div class="card fcard"><div class="pic"><svg viewBox="0 0 24 24"><path d="M13 2 4 14h7l-1 8 9-12h-7z"/></svg></div><div><h3>Two models, compared</h3><p>Switch between an improved model trained on your dataset and your original saved model, and see where they disagree.</p></div></div>
      <div class="card fcard"><div class="pic"><svg viewBox="0 0 24 24"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg></div><div><h3>Honest accuracy</h3><p>Accuracy is tested on rows the model has not seen and shown next to a plain \"always guess yes\" baseline.</p></div></div>
    </div>
  </section>

  <!-- PREDICT -->
  <section class="sec" id="predict">
    <div class="sec-head"><span class="eyebrow">Prediction</span><h2>Run a prediction</h2><p>Enter the inputs the model was trained on, then press Predict.</p></div>
    <div class="predict-grid">
      <form class="card pad" id="form" novalidate autocomplete="off">
        <div class="form-head">
          <div><h3>Input details</h3><p>All fields are required.</p></div>
          <button class="btn ghost sm" type="button" id="exampleBtn"><svg class="i" style="width:16px;height:16px"><use href="#i-layers"/></svg>Load example</button>
        </div>
        <div class="modelpick" id="modelPick" hidden>
          <span class="lbl">Model</span>
          <div class="seg" id="seg" role="group" aria-label="Choose model"></div>
          <span class="acc" id="accChip"></span>
        </div>
        <div class="fields" id="fields"></div>
        <div class="form-actions">
          <button class="btn primary" type="submit" id="predictBtn"><svg class="i"><use href="#i-bolt"/></svg><span>Predict</span></button>
          <button class="btn ghost" type="button" id="resetBtn"><svg class="i"><use href="#i-reset"/></svg>Reset</button>
        </div>
        <div class="banner err" id="formError" role="alert" hidden style="margin:16px 0 0"></div>
      </form>

      <aside class="card pad result" id="result" aria-live="polite">
        <div class="empty" id="empty">
          <svg viewBox="0 0 200 130" aria-hidden="true"><rect x="8" y="8" width="184" height="114" rx="20" fill="#231D3D" stroke="rgba(196,181,253,.35)"/><g stroke="rgba(167,139,250,.15)"><path d="M24 44H176M24 74H176M24 104H176"/></g><path d="M26 98c26-6 30-44 60-38s34-26 66-30 20-6 24-10" fill="none" stroke="#A78BFA" stroke-width="4.5" stroke-linecap="round"/><circle cx="172" cy="24" r="7" fill="#7C3AED"/><circle cx="86" cy="60" r="5" fill="#C4B5FD"/></svg>
          <b>Your result appears here</b>
          Fill in the form and press Predict.
        </div>
        <div id="resultBody" hidden></div>
      </aside>
    </div>
  </section>

  <!-- HISTORY -->
  <section class="sec" id="history">
    <div class="sec-head"><span class="eyebrow">Session</span><h2>Recent predictions</h2><p>Kept for this browser session only.</p></div>
    <div class="card pad">
      <div class="toolbar">
        <div><h3>History</h3><p>Latest {{ cfg.maxHistory }} predictions.</p></div>
        <div style="display:flex;gap:10px;flex-wrap:wrap">
          <a class="btn ghost sm" id="csvBtn" href="/history.csv"><svg class="i"><use href="#i-table"/></svg>Download CSV</a>
          <button class="btn danger sm" id="clearBtn" type="button"><svg class="i"><use href="#i-trash"/></svg>Clear</button>
        </div>
      </div>
      <div class="table-wrap"><table><thead id="histHead"></thead><tbody id="histBody"></tbody></table></div>
      <div class="hist-empty" id="histEmpty"><b>No predictions yet</b>Run a prediction and it will show up here.</div>
    </div>
  </section>

  <!-- ABOUT -->
  <section class="sec" id="about">
    <div class="sec-head"><span class="eyebrow">Model</span><h2>About the models</h2><p>Computed from your dataset and your saved model each time the app starts.</p></div>
    <div class="about-grid">
      <div class="card pad" style="grid-column:1/-1">
        <h3>How accurate is it?</h3>
        <p class="sub" id="accSub"></p>
        <div class="bars" id="accBars"></div>
      </div>
      <div class="card pad" style="grid-column:1/-1">
        <div class="about-head"><div><h3>Model details</h3><p class="sub" id="aboutDesc"></p></div><div class="seg" id="aboutSeg" role="group" aria-label="Choose model to inspect"></div></div>
      </div>
      <div class="card pad"><h3>Overview</h3><p class="sub">Algorithm and settings.</p><div class="spec" id="spec"></div></div>
      <div class="card pad"><h3>Input features</h3><p class="sub">Names and order exactly as the original model was trained.</p><div class="spec" id="featSpec"></div></div>
      <div class="card pad" style="grid-column:1/-1">
        <h3>Which inputs move the result?</h3>
        <p class="sub">How far each input alone can shift the selected model's output across the range in the dataset, with the other inputs held at typical values.</p>
        <div class="bars" id="bars"></div>
      </div>
      <div class="card pad" style="grid-column:1/-1"><h3>Good to know</h3><ul class="notes" id="notes"></ul></div>
    </div>
  </section>
</div>
</main>

<footer class="foot">
  <div class="wrap">
    <div class="foot-grid">
      <div>
        <a class="brand" href="#home"><span class="logo" aria-hidden="true"><svg viewBox="0 0 32 32"><path d="M9 23V9l14 14V9"/></svg></span><span><b>NEXORA <span>AI</span></b></span></a>
        <p>A machine learning platform built with Flask and scikit-learn. Predict laptop ownership, compare two models and keep a record of your session.</p>
      </div>
      <div><h4>Explore</h4><a class="l" href="#home">Home</a><a class="l" href="#predict">Predict</a><a class="l" href="#history">History</a><a class="l" href="#about">About model</a></div>
      <div><h4>Built with</h4><a class="l" href="https://flask.palletsprojects.com" target="_blank" rel="noopener">Flask</a><a class="l" href="https://scikit-learn.org" target="_blank" rel="noopener">scikit-learn</a><a class="l" href="https://render.com" target="_blank" rel="noopener">Render</a></div>
    </div>
    <div class="foot-bottom"><span>&copy; <span id="year"></span> NEXORA AI. All rights reserved.</span><span>For demonstration only. Not for real-world decisions.</span></div>
  </div>
</footer>
<div class="toast" id="toast" role="status"></div>

<script>
const CFG = {{ cfg|tojson }};
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const ico = n => `<svg class="i"><use href="#i-${n}"/></svg>`;

let toastTimer;
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), 2200); }

/* ---------- menu + active section ---------- */
const menu = $("#menu"), burger = $("#burger");
burger.addEventListener("click", () => { const o = menu.classList.toggle("open"); burger.setAttribute("aria-expanded", o); });
menu.addEventListener("click", e => { if (e.target.closest("a")) { menu.classList.remove("open"); burger.setAttribute("aria-expanded", "false"); } });
if ("IntersectionObserver" in window) {
  const io = new IntersectionObserver(es => es.forEach(en => { if (en.isIntersecting) $$("nav.menu a").forEach(a => a.classList.toggle("active", a.dataset.s === en.target.id)); }), { rootMargin: "-45% 0px -50% 0px" });
  ["home", "predict", "history", "about"].forEach(id => io.observe($("#" + id)));
}
$("#year").textContent = new Date().getFullYear();

/* ---------- models ---------- */
const MODEL_KEYS = Object.keys(CFG.models);
let current = CFG.default, aboutKey = CFG.default;
const pct = v => v > 0.995 ? ">99%" : v < 0.005 ? "<1%" : Math.round(v * 100) + "%";
const shortAlgo = a => a === "Logistic Regression" ? "Logistic Reg." : a;

function segHtml(active) { return MODEL_KEYS.map(k => `<button type="button" data-k="${k}" aria-pressed="${k === active}">${esc(CFG.models[k].label)}</button>`).join(""); }
function updateAcc() {
  const m = CFG.models[current];
  $("#accChip").innerHTML = m.metrics ? `Tested accuracy <b>${pct(m.metrics.loo)}</b> &middot; guessing "${esc(CFG.classes[1].label)}" every time: ${pct(CFG.baseline)}` : "";
  $("#artModel").textContent = shortAlgo(m.algorithm);
}
function pickModel(k) {
  current = k; $("#seg").innerHTML = segHtml(k); updateAcc();
  $("#resultBody").hidden = true; $("#empty").hidden = false;
}

function renderAbout() {
  const m = CFG.models[aboutKey];
  $("#aboutSeg").innerHTML = segHtml(aboutKey);
  $("#aboutDesc").textContent = m.description;
  $("#spec").innerHTML = m.spec.map(r => `<div><span>${esc(r[0])}</span><b>${esc(r[1])}</b></div>`).join("");
  $("#bars").innerHTML = m.sensitivity ? m.sensitivity.map(s => `<div class="bar-row"><span>${esc(s.name)}</span><i><b style="width:${s.share}%"></b></i><em>${s.share}%</em></div>`).join("") : '<p class="sub">Not available for this model.</p>';
}
function initContent() {
  const d = CFG.models[CFG.default], names = CFG.features.map(f => f.name);
  $("#homeLead").textContent = `Enter ${names.length} details (${names.join(", ")}) and the model predicts ${CFG.targetName.toLowerCase()} instantly. It learns from the ${CFG.rows}-row Laptop Users dataset, and every result comes with a downloadable report.`;
  $("#featSpec").innerHTML = CFG.features.map((f, i) => `<div><span>${i + 1}. ${esc(f.label)}</span><b>${f.type === "choice" ? f.options.map(o => esc(o.label)).join(" / ") : `number, dataset range ${f.train_min} to ${f.train_max}`}</b></div>`).join("");
  $("#notes").innerHTML = (CFG.notes || []).concat(CFG.originalError ? ["Your original model could not be loaded here: " + CFG.originalError] : []).map(n => `<li>${esc(n)}</li>`).join("");

  const rows = [{ name: `Always guess "${CFG.classes[1].label}"`, v: CFG.baseline, base: true }];
  for (const k of MODEL_KEYS) if (CFG.models[k].metrics) rows.push({ name: CFG.models[k].label + " model", v: CFG.models[k].metrics.loo });
  $("#accSub").textContent = `Each of the ${CFG.rows} people is predicted by a model that never saw them (leave-one-out testing). With so few rows these figures are rough, so treat a few points of difference as noise.`;
  $("#accBars").innerHTML = rows.map(r => `<div class="acc-row ${r.base ? "base" : ""}"><span>${esc(r.name)}</span><i><b data-w="${(r.v * 100).toFixed(0)}"></b></i><em>${pct(r.v)}</em></div>`).join("");
  const grow = () => $$("#accBars b").forEach(b => b.style.width = b.dataset.w + "%");
  if ("IntersectionObserver" in window) new IntersectionObserver((es, ob) => es.forEach(en => { if (en.isIntersecting) { grow(); ob.disconnect(); } }), { threshold: .2 }).observe($("#accBars")); else grow();

  if (MODEL_KEYS.length > 1) { $("#modelPick").hidden = false; $("#seg").innerHTML = segHtml(current); }
  else $("#aboutSeg").hidden = true;
  updateAcc(); renderAbout();
}
$("#seg").addEventListener("click", e => { const b = e.target.closest("button[data-k]"); if (b && b.dataset.k !== current) { pickModel(b.dataset.k); toast(CFG.models[current].label + " model selected"); } });
$("#aboutSeg").addEventListener("click", e => { const b = e.target.closest("button[data-k]"); if (b) { aboutKey = b.dataset.k; renderAbout(); } });

/* ---------- form ---------- */
function buildForm() {
  $("#fields").innerHTML = CFG.features.map(f => {
    if (f.type === "choice") {
      return `<div class="field" data-name="${f.name}"><label for="in-${f.name}">${esc(f.label)}</label>
        <div class="input"><select id="in-${f.name}" name="${f.name}" required>${f.options.map(o => `<option value="${o.value}" ${o.value === f.default ? "selected" : ""}>${esc(o.label)}</option>`).join("")}</select></div>
        ${f.hint ? `<p class="hint">${esc(f.hint)}</p>` : ""}<p class="err-msg" data-err></p></div>`;
    }
    return `<div class="field" data-name="${f.name}"><label for="in-${f.name}">${esc(f.label)}${f.train_min != null ? `<em>dataset: ${f.train_min}–${f.train_max}</em>` : ""}</label>
      <div class="input"><input id="in-${f.name}" name="${f.name}" type="number" inputmode="decimal" step="${f.step}" min="${f.min}" max="${f.max}" value="${f.default}" required>${f.unit ? `<span class="unit">${esc(f.unit)}</span>` : ""}</div>
      <p class="hint">${esc(f.hint)}</p><p class="err-msg" data-err></p></div>`;
  }).join("");
  $$("#form input, #form select").forEach(i => i.addEventListener(i.tagName === "SELECT" ? "change" : "input", () => i.classList.remove("bad")));
}
function readForm() {
  const v = {};
  for (const f of CFG.features) {
    if (f.type === "choice") { const raw = $(`#in-${f.name}`).value; v[f.name] = raw === "" ? null : Number(raw); }
    else { const raw = $(`#in-${f.name}`).value.trim(); v[f.name] = raw === "" ? null : Number(raw); }
  }
  return v;
}
function clearErrors() { $$("[data-err]").forEach(e => e.textContent = ""); $$("input.bad, select.bad").forEach(i => i.classList.remove("bad")); $("#formError").hidden = true; }
function showErrors(fields, message) {
  for (const [name, msg] of Object.entries(fields || {})) {
    const box = $(`.field[data-name="${name}"]`); if (!box) continue;
    $("[data-err]", box).textContent = msg; const i = $("input, select", box); if (i) i.classList.add("bad");
  }
  if (message) { $("#formError").hidden = false; $("#formError").innerHTML = `${ico("warn")}<div>${esc(message)}</div>`; }
}
function resetForm() {
  clearErrors();
  for (const f of CFG.features) {
    $(`#in-${f.name}`).value = f.default;
  }
  $("#resultBody").hidden = true; $("#empty").hidden = false;
}
$("#resetBtn").addEventListener("click", () => { resetForm(); toast("Form reset"); });
$("#exampleBtn").addEventListener("click", () => {
  clearErrors();
  for (const f of CFG.features) {
    if (f.type === "choice") $(`#in-${f.name}`).value = f.options[Math.floor(Math.random() * f.options.length)].value;
    else if (f.train_min != null) $(`#in-${f.name}`).value = Math.round(f.train_min + Math.random() * (f.train_max - f.train_min));
  }
  toast("Example values loaded");
});

/* ---------- predict ---------- */
$("#form").addEventListener("submit", async e => {
  e.preventDefault(); clearErrors();
  const values = readForm(), local = {};
  for (const f of CFG.features) {
    const v = values[f.name];
    if (v === null || Number.isNaN(v)) local[f.name] = "This field is required.";
    else if (f.type === "number" && (v < f.min || v > f.max)) local[f.name] = `Must be between ${f.min.toLocaleString()} and ${f.max.toLocaleString()}.`;
  }
  if (Object.keys(local).length) { showErrors(local, "Please correct the highlighted fields."); return; }
  const btn = $("#predictBtn"), label = $("span", btn);
  btn.disabled = true; label.textContent = "Predicting..."; btn.insertAdjacentHTML("afterbegin", '<span class="spin"></span>');
  try {
    const r = await fetch("/api/predict?model=" + encodeURIComponent(current), { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(values) });
    let d = {}; try { d = await r.json(); } catch (_) {}
    if (!r.ok) { showErrors(d.fields, d.error || `Request failed (${r.status}).`); return; }
    renderResult(d); loadHistory(); toast("Prediction complete");
    if (window.innerWidth <= 960) $("#result").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (_) {
    showErrors({}, "Could not reach the server. Check your connection and try again.");
  } finally { $(".spin", btn)?.remove(); label.textContent = "Predict"; btn.disabled = false; }
});

function renderResult(d) {
  $("#empty").hidden = true;
  const body = $("#resultBody"); body.hidden = false;
  const hasP = d.probability !== undefined;
  const c0 = CFG.classes[0].label, c1 = CFG.classes[1].label;
  const S = 1.5, pos = hasP ? d.probability * 100 : (d.score === undefined ? 50 : Math.max(0, Math.min(100, (d.score + S) / (2 * S) * 100)));
  const conf = hasP ? Math.max(d.probability, 1 - d.probability) : null;
  const other = (d.others || [])[0];
  const vs = other ? `<div class="vs ${other.prediction !== d.prediction ? "diff" : ""}">${other.prediction !== d.prediction
    ? `<b>The models disagree.</b> The ${esc(other.label)} model predicts <b>${esc(other.result)}</b>.`
    : `<b>Both models agree.</b> The ${esc(other.label)} model also predicts <b>${esc(other.result)}</b>.`}</div>` : "";
  body.innerHTML = `
    <div class="res-top"><span class="res-label">${esc(CFG.targetName)}</span><span class="chip">#${d.id} &middot; ${esc(d.model_label)}</span></div>
    <div class="verdict ${d.prediction === 0 ? "c0" : ""}">
      <div class="meta">Predicted outcome</div>
      <div class="big">${esc(d.label)}</div>
      <div class="meta">${hasP ? `Model confidence ${pct(conf)}` : `Predicted class ${d.prediction}`}</div>
    </div>
    <div class="meter"><div class="meter-bar"><div class="meter-knob" id="knob" style="left:50%"></div></div>
      <div class="meter-ends"><span>${esc(c0)}</span><span><b>${hasP ? `Chance of "${esc(c1)}": ${pct(d.probability)}` : `Decision score ${d.score.toFixed(3)}`}</b></span><span>${esc(c1)}</span></div>
      <p class="note-box">${hasP ? "This estimate comes from a model trained on only " + CFG.rows + " people (tested accuracy about " + pct(CFG.models[d.model].metrics.loo) + "), so read it as a rough guide, not a guarantee." : "The decision score shows which side of the model's boundary the inputs fall on, and how far. It is not a probability."}</p></div>
    ${vs}
    ${d.warnings && d.warnings.length ? `<div class="warns">${d.warnings.map(w => `<p>${esc(w)}</p>`).join("")}</div>` : ""}
    <ul class="kv">${d.inputs.map(i => `<li><span>${esc(i.name)}</span><b>${esc(i.value)}</b></li>`).join("")}</ul>
    <div class="res-actions">
      <a class="btn primary" href="/report/${d.id}" download>${ico("down")}Download report</a>
      <button class="btn ghost" type="button" id="againBtn">${ico("reset")}New prediction</button>
    </div>`;
  requestAnimationFrame(() => requestAnimationFrame(() => { const k = $("#knob"); if (k) k.style.left = pos + "%"; }));
  $("#againBtn").addEventListener("click", () => { resetForm(); $("#form").scrollIntoView({ behavior: "smooth", block: "start" }); });
}

/* ---------- history ---------- */
async function loadHistory() {
  try {
    const r = await fetch("/api/history"); const d = await r.json(); const rows = d.history || [];
    $("#histEmpty").hidden = rows.length > 0; $(".table-wrap").hidden = rows.length === 0;
    $("#csvBtn").hidden = rows.length === 0; $("#clearBtn").hidden = rows.length === 0;
    const out = e => e.probability != null ? pct(e.probability) + " yes" : (e.score != null ? e.score.toFixed(3) : "-");
    $("#histHead").innerHTML = rows.length ? `<tr><th>#</th><th>Time</th>${CFG.features.map(f => `<th>${esc(f.label)}</th>`).join("")}<th>Result</th><th>Model</th><th>Output</th><th>Report</th></tr>` : "";
    $("#histBody").innerHTML = rows.map(e => `<tr><td>${e.id}</td><td>${esc(new Date(e.time).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }))}</td>
      ${e.inputs.map(i => `<td>${esc(i.value)}</td>`).join("")}
      <td><span class="tag ${e.prediction === 0 ? "c0" : ""}">${esc(e.label)}</span></td><td>${esc(e.model)}</td><td>${out(e)}</td>
      <td><a class="icon-link" href="/report/${e.id}" download>${ico("down")}Report</a></td></tr>`).join("");
  } catch (_) { /* history is optional */ }
}
$("#clearBtn").addEventListener("click", async () => {
  if (!confirm("Clear all predictions from this session?")) return;
  await fetch("/api/history/clear", { method: "POST" }); await loadHistory(); toast("History cleared");
});

buildForm(); initContent(); loadHistory();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG") == "1")

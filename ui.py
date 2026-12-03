"""ZERO workbench for air-quality-multivariate-forecasting.

Stdlib HTTP server; calls the project's real pipeline.py / model.py functions.
No API key, no download, no third-party web framework.

    python ui.py --port 8000 --no-browser
    python ui.py --port 8765                # opens the browser

Endpoints
    GET  /                  workbench HTML
    GET  /zero.css          ZERO stylesheet
    GET  /app.js            DOM-safe client
    GET  /api/overview      dataset facts + saved results.json summary
    POST /api/metrics       {actual: [], pred: []} -> model.metrics()
    POST /api/baselines     {} -> real seasonal naive + linear regression
"""

import argparse
import json
import os
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

# Prevent OpenMP thread-pool contention when model.py imports PyTorch inside a worker thread.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
UI_DIR = os.path.join(HERE, "ui")
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/zero.css": ("zero.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}

_baseline_cache = None


def _num(x):
    """JSON-safe float: NaN/Infinity become null, not invalid JSON."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def _metrics_avg(records):
    return {k: _num(sum(r[k] for r in records) / len(records)) for k in ("mae", "rmse", "mape")}


def overview():
    """Read the saved run. No recomputation, so this is instant and offline."""
    path = os.path.join(HERE, "results.json")
    with open(path, encoding="utf-8") as fh:
        saved = json.load(fh)
    order = [
        ("Seasonal naive", "seasonal_naive"),
        ("Linear regression", "linear_regression"),
        ("LSTM", "lstm"),
    ]
    models = []
    for label, key in order:
        avg = saved[key]["avg"]
        models.append({
            "name": label,
            "mae": _num(avg["mae"]),
            "rmse": _num(avg["rmse"]),
            "mape": _num(avg["mape"]),
        })
    return {
        "project": "air-quality-multivariate-forecasting",
        "rows": saved["n_rows"],
        "features": saved["n_features"],
        "folds": saved["n_folds"],
        "test_days": saved["test_days_per_fold"],
        "source": "data/pollution_raw.csv (local)",
        "train_seconds": saved.get("lstm_total_train_seconds"),
        "models": models,
        "note": "Metrics are from results.json, written by model.py. Not re-measured by this page.",
    }


def compute_metrics(payload):
    from model import metrics

    actual = payload.get("actual")
    pred = payload.get("pred")
    if not isinstance(actual, list) or not isinstance(pred, list):
        raise ValueError("actual and pred must be arrays of numbers")
    if not actual or len(actual) != len(pred) or len(actual) > 10000:
        raise ValueError("actual and pred must be equal-length, non-empty, at most 10000 values")
    try:
        a = [float(v) for v in actual]
        p = [float(v) for v in pred]
    except (TypeError, ValueError):
        raise ValueError("all values must be numeric")
    result = metrics(a, p)
    return {"metrics": {k: _num(v) for k, v in result.items()}, "pairs": len(a)}


def compute_baselines():
    """Real pipeline + real model functions, cached after the first call."""
    global _baseline_cache
    if _baseline_cache is not None:
        return _baseline_cache

    from model import avg, linear_baseline, make_folds, seasonal_naive
    from pipeline import build_dataset

    feats, cols = build_dataset()
    x = feats[cols].values.astype("float32")
    y = feats["target_next"].values.astype("float32")
    folds = make_folds(len(feats))
    naive = seasonal_naive(y, folds)
    linear = linear_baseline(x, y, folds)

    def model_record(name, records):
        a = avg(records)
        return {
            "name": name,
            "mae": _num(a["mae"]),
            "rmse": _num(a["rmse"]),
            "mape": _num(a["mape"]),
            "per_fold": [{k: _num(r[k]) for k in ("mae", "rmse", "mape")} for r in records],
        }

    _baseline_cache = {
        "rows": len(feats),
        "features": len(cols),
        "folds": len(folds),
        "models": [
            model_record("Seasonal naive", naive),
            model_record("Linear regression", linear),
        ],
    }
    return _baseline_cache


class Handler(BaseHTTPRequestHandler):
    server_version = "ZERO-UI/1.0"

    def _json(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _static(self, name, ctype):
        path = os.path.join(UI_DIR, name)
        if not os.path.isfile(path):
            self._json(404, {"error": "missing static file"})
            return
        with open(path, "rb") as fh:
            body = fh.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ValueError("invalid Content-Length")
        if length < 0 or length > 1_000_000:
            raise ValueError("invalid or oversized request body")
        if length == 0:
            return {}
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("body must be a JSON object")
        return payload

    def do_GET(self):
        path = urlparse(self.path).path
        if path in STATIC:
            name, ctype = STATIC[path]
            self._static(name, ctype)
        elif path == "/api/overview":
            try:
                self._json(200, overview())
            except Exception as exc:
                self._json(500, {"error": str(exc)})
        elif path == "/api/health":
            self._json(200, {"ok": True, "project": "air-quality"})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            payload = self._body()
            if path == "/api/metrics":
                self._json(200, compute_metrics(payload))
            elif path == "/api/baselines":
                self._json(200, compute_baselines())
            else:
                self._json(404, {"error": "not found"})
        except (ValueError, KeyError, TypeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            self._json(500, {"error": "%s: %s" % (type(exc).__name__, exc)})

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


def main():
    p = argparse.ArgumentParser(description="ZERO workbench: air quality forecasting")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser")
    args = p.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = "http://%s:%d/" % (args.host, args.port)
    print("ZERO workbench at %s (Ctrl+C to stop)" % url, flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

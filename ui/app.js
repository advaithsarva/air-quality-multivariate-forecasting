/* ZERO workbench client. No innerHTML: every value reaches the DOM as text. */
(function () {
  "use strict";

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
  function id(s) { return document.getElementById(s); }
  function fmt(x, digits) {
    if (x === null || x === undefined || (typeof x === "number" && !isFinite(x))) return "—";
    return typeof x === "number" ? x.toFixed(digits === undefined ? 2 : digits) : String(x);
  }

  /* ---- theme: persisted under `zero-theme` ---- */
  var root = document.documentElement;
  function setTheme(t) {
    root.setAttribute("data-theme", t);
    try { localStorage.setItem("zero-theme", t); } catch (e) { /* storage blocked */ }
    id("theme").setAttribute("aria-label", t === "dark" ? "Switch to light theme" : "Switch to dark theme");
  }
  setTheme(root.getAttribute("data-theme") === "dark" ? "dark" : "light");
  id("theme").addEventListener("click", function () {
    setTheme(root.getAttribute("data-theme") === "dark" ? "light" : "dark");
  });

  function status(text) { id("status").textContent = text; }
  function output(lines) {
    var pre = id("output");
    clear(pre);
    lines.forEach(function (line, i) {
      pre.appendChild(el("span", i === 0 ? "a" : "", line));
      if (i < lines.length - 1) pre.appendChild(document.createTextNode("\n"));
    });
  }

  function parseNumbers(value) {
    return value.split(",").map(function (s) { return s.trim(); })
      .filter(function (s) { return s.length; })
      .map(Number);
  }

  function post(path, body) {
    status("requesting");
    return fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    }).then(function (r) { return r.json().then(function (j) { return { ok: r.ok, data: j }; }); });
  }

  /* ---- 01 + 02: overview and saved results ---- */
  fetch("/api/overview").then(function (r) { return r.json(); }).then(function (d) {
    id("f-rows").textContent = fmt(d.rows);
    id("f-feats").textContent = fmt(d.features);
    id("f-folds").textContent = fmt(d.folds);
    id("f-days").textContent = fmt(d.test_days);
    id("f-source").textContent = d.source || "—";
    id("train-time").textContent = d.train_seconds ? "LSTM train " + d.train_seconds + "s" : "saved run";

    var body = id("result-rows");
    clear(body);
    d.models.forEach(function (m) {
      var tr = document.createElement("tr");
      tr.appendChild(el("td", "", m.name));
      tr.appendChild(el("td", "blue", fmt(m.mae)));
      tr.appendChild(el("td", "blue", fmt(m.rmse)));
      tr.appendChild(el("td", "blue", fmt(m.mape)));
      body.appendChild(tr);
    });
  }).catch(function (e) { status("overview unavailable: " + e.message); });

  /* ---- 03: metric check ---- */
  id("run-metrics").addEventListener("click", function () {
    var actual = parseNumbers(id("actual").value);
    var pred = parseNumbers(id("pred").value);
    if (!actual.length || actual.length !== pred.length) {
      output(["Refused: actual and predicted must be non-empty and the same length."]);
      status("invalid input");
      return;
    }
    post("/api/metrics", { actual: actual, pred: pred }).then(function (res) {
      if (!res.ok) { output(["Error: " + (res.data.error || "request failed")]); status("error"); return; }
      var m = res.data.metrics;
      output([
        "model.metrics(y_true, y_pred)  " + actual.length + " pairs",
        "MAE   " + fmt(m.mae, 6),
        "RMSE  " + fmt(m.rmse, 6),
        "MAPE  " + fmt(m.mape, 6) + " %"
      ]);
      status("ok · real function");
    }).catch(function (e) { output(["Request failed: " + e.message]); status("error"); });
  });

  function runBaselines() {
    id("run-baselines").disabled = true;
    id("launch").disabled = true;
    status("computing");
    output(["pipeline.build_dataset() → daily features..."]);
    post("/api/baselines", {}).then(function (res) {
      if (!res.ok) { output(["Error: " + (res.data.error || "request failed")]); status("error"); return; }
      var d = res.data;
      var lines = [
        "dataset  " + d.rows + " rows × " + d.features + " features · " + d.folds + " folds",
        "model    MAE       RMSE      MAPE"
      ];
      d.models.forEach(function (m) {
        lines.push(
          m.name.padEnd(10) + fmt(m.mae).padEnd(10) + fmt(m.rmse).padEnd(10) + fmt(m.mape)
        );
      });
      output(lines);
      status("ok · real pipeline");
    }).catch(function (e) { output(["Request failed: " + e.message]); status("error"); })
      .finally(function () {
        id("run-baselines").disabled = false;
        id("launch").disabled = false;
      });
  }
  id("run-baselines").addEventListener("click", runBaselines);
  id("launch").addEventListener("click", function () {
    id("workbench").scrollIntoView({ behavior: "smooth" });
    runBaselines();
  });
})();

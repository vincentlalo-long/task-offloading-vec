/* UI glue for the VECC step simulator. */
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var SIM = null;
  var slot = "120";
  var policy = "manual";
  var seed = 42;
  var playing = false;
  var timer = null;
  var last = null;
  var busEls = [];
  var COLORS = ["#54677d", "#b21e35", "#c05b3c", "#1f5fa8", "#7a4fa0", "#1f7a4d", "#8a8f98"];
  var SHORT = ["BS", "F1", "F2", "F3", "F4", "F5", "Cloud"];

  function fmt(x, d) {
    if (!isFinite(x)) return "—";
    return x.toFixed(d === undefined ? 1 : d);
  }
  function ms(x) { return fmt(x * 1000, 1); }

  function setStatus(text, kind) {
    var pill = $("statusPill");
    if (!pill) return;
    if (!text) {
      pill.hidden = true;
      pill.textContent = "";
      pill.className = "statusPill";
      return;
    }
    pill.hidden = false;
    pill.textContent = text;
    pill.className = "statusPill" + (kind ? " " + kind : "");
  }

  /* ---------------- setup ---------------- */
  function newSim() {
    stopPlay();
    SIM = new VECC.SimEngine(SIM_DATA, slot, { policy: policy, seed: seed });
    last = null;
    render();
  }

  function buildBuses() {
    var host = $("buses");
    host.innerHTML = "";
    busEls = [];
    for (var v = 0; v < SIM_DATA.config.num_vehicles; v++) {
      var el = document.createElement("div");
      el.className = "bus";
      el.innerHTML =
        '<div class="box">' +
        '<span class="name">F' + (v + 1) + "</span>" +
        '<span class="dist">— km</span>' +
        '<span class="rate">— Mbps</span>' +
        "</div>";
      host.appendChild(el);
      busEls.push(el);
    }
  }

  function bind() {
    $("stepBtn").addEventListener("click", function () {
      if (policy === "manual") { flashHint(); return; }
      doStep(SIM.chooseAction());
    });
    $("playBtn").addEventListener("click", togglePlay);
    $("resetBtn").addEventListener("click", newSim);
    $("slot").addEventListener("change", function (e) { slot = e.target.value; newSim(); });
    $("policy").addEventListener("change", function (e) {
      policy = e.target.value;
      SIM.policy = policy;
      stopPlay();
      render();
    });
    if ($("modelFile")) {
      $("modelFile").addEventListener("change", function (e) {
        var file = e.target.files && e.target.files[0];
        if (!file) return;
        var reader = new FileReader();
        reader.onload = function () {
          try {
            var parsed = JSON.parse(reader.result);
            var key = (parsed.algo || "custom").toLowerCase();
            SIM.models[key] = parsed;
            if (!Array.from($("policy").options).some(function (o) { return o.value === key; })) {
              var opt = document.createElement("option");
              opt.value = key;
              opt.textContent = key.toUpperCase();
              $("policy").appendChild(opt);
            }
            policy = key;
            $("policy").value = key;
            SIM.policy = key;
            stopPlay();
            render();
            setStatus("Đã nạp " + key.toUpperCase(), "ok");
          } catch (err) {
            setStatus("Lỗi JSON: " + err.message, "warn");
          }
        };
        reader.readAsText(file);
      });
    }
    $("seed").addEventListener("change", function (e) {
      seed = parseInt(e.target.value, 10) || 0;
      newSim();
    });
    $("speed").addEventListener("change", function () {
      if (playing) { stopPlay(); startPlay(); }
    });

    $("candBody").addEventListener("click", function (e) {
      var tr = e.target.closest("tr[data-action]");
      if (!tr) return;
      doStep(parseInt(tr.dataset.action, 10));
    });

    document.addEventListener("keydown", function (e) {
      var tag = (e.target.tagName || "").toLowerCase();
      if (tag === "input" || tag === "select" || tag === "textarea") return;
      if (e.key >= "0" && e.key <= "6") {
        doStep(parseInt(e.key, 10));
        e.preventDefault();
      } else if (e.key === "ArrowRight" || e.key === " ") {
        if (policy !== "manual") doStep(SIM.chooseAction());
        else flashHint();
        e.preventDefault();
      }
    });
  }

  function flashHint() {
    setStatus("Chọn một dòng bên dưới (phím 0–6)", "warn");
    setTimeout(function () {
      if (policy === "manual" && !SIM.isDone()) setStatus("");
    }, 1500);
  }

  /* ---------------- run control ---------------- */
  function doStep(action) {
    if (action === null || action === undefined || SIM.isDone()) return;
    last = SIM.step(action);
    render();
    if (SIM.isDone()) stopPlay();
  }

  function startPlay() {
    playing = true;
    $("playBtn").textContent = "❚❚ Dừng";
    $("playBtn").classList.add("primary");
    timer = setInterval(function () {
      if (SIM.isDone()) { stopPlay(); return; }
      doStep(SIM.chooseAction());
      if (SIM.isDone()) stopPlay();
    }, parseInt($("speed").value, 10));
  }

  function stopPlay() {
    playing = false;
    if (timer) { clearInterval(timer); timer = null; }
    var btn = $("playBtn");
    if (btn) { btn.textContent = "▶ Chạy"; btn.classList.remove("primary"); }
  }

  function togglePlay() {
    if (playing) { stopPlay(); return; }
    if (policy === "manual") { flashHint(); return; }
    if (SIM.isDone()) newSim();
    startPlay();
  }

  /* ---------------- render ---------------- */
  function render() {
    var task = SIM.currentTask();
    var total = SIM.tasks.length;
    var needsModel = policy === "dqn" || policy === "d3qn" || policy === "aodai";
    var hasModel = !!(SIM.models && SIM.models[policy]);

    $("stepBadge").textContent = SIM.isDone()
      ? "#" + total + " / " + total + " · xong"
      : "#" + (SIM.index + 1) + " / " + total;
    $("progressFill").style.width = (100 * SIM.index) / total + "%";
    $("clock").textContent = "t = " + fmt(SIM.time, 2) + " s";

    $("stepBtn").disabled = SIM.isDone() || policy === "manual" || (needsModel && !hasModel);
    $("playBtn").disabled = $("stepBtn").disabled;

    renderTask(task);
    renderBuses();
    renderCandidates(task);
    renderReceipt();
    renderQueues();
    renderKpis();
    renderLog();

    if (SIM.isDone()) {
      var m = SIM.metrics();
      setStatus("Hoàn tất " + m.n + " task · Drop " + (m.dropRate * 100).toFixed(1) + "%", "ok");
    } else if (needsModel && !hasModel) {
      setStatus("Chưa có trọng số " + policy.toUpperCase(), "warn");
    } else if (hasModel) {
      var q = SIM.qValues(policy);
      var bestA = SIM.chooseAction();
      setStatus(q ? (policy.toUpperCase() + " → " + SHORT[bestA] + " (Q=" + fmt(q[bestA], 3) + ")") : "");
    } else {
      setStatus("");
    }
  }

  function renderTask(task) {
    if (!task) {
      $("taskBody").innerHTML = '<div class="empty" style="padding:8px 0">Đã xử lý hết slot. Bấm Reset để chạy lại.</div>';
      return;
    }
    var rel = task.h - SIM.tasks[0].h;
    $("taskBody").innerHTML =
      '<div class="taskTop"><span class="taskId">Task #' + (SIM.index + 1) + "</span>" +
      '<span class="taskTime">h = ' + fmt(task.h, 2) + " s</span></div>" +
      '<div class="taskGrid">' +
      '<div class="field"><span>CPU (GC)</span><strong>' + fmt(task.r, 3) + "</strong></div>" +
      '<div class="field"><span>Input (MB)</span><strong>' + fmt(task.sIn, 3) + "</strong></div>" +
      '<div class="field"><span>Output (KB)</span><strong>' + fmt(task.sOut * 1000, 1) + "</strong></div>" +
      '<div class="field"><span>Arrival (slot)</span><strong>' + fmt(rel, 2) + " s</strong></div>" +
      '<div class="field deadline"><span>Soft deadline d</span><strong>' + fmt(task.d, 3) + " s</strong></div>" +
      "</div>";
  }

  function renderBuses() {
    var cfg = SIM_DATA.config;
    var n = busEls.length;
    for (var v = 0; v < n; v++) {
      var d = SIM.distances[v];
      var el = busEls[v];
      el.style.left = (7 + Math.min(1, d / 2.5) * 86) + "%";
      el.style.top = (6 + v * 28) + "px";
      var rate = VECC.shannonRate(d, cfg);
      el.querySelector(".rate").textContent = fmt(rate, 0) + " Mbps";
      el.querySelector(".dist").textContent = fmt(d, 2) + " km";
      el.classList.toggle("hot", !!(last && last.action === v + 1));
    }
  }

  function renderCandidates(task) {
    var body = $("candBody");
    if (!task) { body.innerHTML = '<tr><td colspan="7" class="empty">—</td></tr>'; return; }
    var evals = SIM.evaluateAll();
    var best = evals.reduce(function (a, b) { return b.total < a.total ? b : a; }, evals[0]);
    var rlPick = (SIM.models && SIM.models[policy]) ? SIM.chooseAction() : -1;
    var html = "";
    for (var i = 0; i < evals.length; i++) {
      var e = evals[i];
      var cls = [];
      if (e.action === best.action) cls.push("best");
      if (e.dropped) cls.push("bad");
      if (e.action === rlPick) cls.push("rlPick");
      var tol = e.tolerance > 0
        ? '<span class="pill bad">+' + ms(e.tolerance) + "</span>"
        : '<span class="pill ok">đạt</span>';
      html +=
        '<tr data-action="' + e.action + '" class="' + cls.join(" ") + '">' +
        "<td>" + SHORT[e.action] + (e.kind === "vehicle" ? " · " + fmt(e.distance, 2) + " km" : "") + "</td>" +
        "<td>" + ms(e.txIn) + "</td>" +
        "<td>" + ms(e.wait) + "</td>" +
        "<td>" + ms(e.exec) + "</td>" +
        "<td>" + ms(e.txOut) + "</td>" +
        "<td><b>" + ms(e.total) + "</b></td>" +
        "<td>" + tol + "</td>" +
        "</tr>";
    }
    body.innerHTML = html;
  }

  function renderReceipt() {
    var state = $("receiptState");
    var body = $("receiptBody");
    if (!last) {
      if (state) { state.className = "tag"; state.textContent = "—"; }
      body.className = "receiptBody muted";
      body.textContent = "Chưa có dữ liệu.";
      return;
    }
    var ok = !last.dropped;
    state.className = "tag " + (ok ? "ok" : "bad");
    state.textContent = ok ? "đạt" : "trễ hạn";
    body.className = "receiptBody";
    body.innerHTML =
      '<div class="eq">Task #' + (last.index + 1) + " → <b>" + last.label + "</b></div>" +
      '<div class="eq">' + ms(last.txIn) + " + " + ms(last.wait) +
      " + " + ms(last.exec) + " + " + ms(last.txOut) +
      " = <b>" + ms(last.total) + " ms</b></div>" +
      '<div class="eq">Deadline ' + fmt(last.task.d, 3) + " s · " +
      (ok ? "còn " + ms(last.task.d - last.total) + " ms" : "vượt " + ms(last.tolerance) + " ms") + "</div>";
  }

  function renderQueues() {
    var host = $("queues");
    var rows = [];
    rows.push({ name: "BS (F0)", q: SIM.queueLocal(), cls: "" });
    for (var v = 0; v < SIM_DATA.config.num_vehicles; v++) {
      rows.push({ name: "Xe " + (v + 1) + " (F" + (v + 1) + ")", q: SIM.queueVehicle(v), cls: "" });
    }
    rows.push({ name: "Cloud", q: 0, cls: "cloud" });

    var html = "";
    for (var i = 0; i < rows.length; i++) {
      var r = rows[i];
      var pct = Math.min(100, (r.q / 5) * 100);
      var cls = r.cls + (r.q > 1 ? " hot" : "");
      if (last && last.action === i) cls += " acting";
      html +=
        '<div class="qrow ' + cls + '"><span class="qname">' + r.name + "</span>" +
        '<span class="qbar"><i style="width:' + pct + '%"></i></span>' +
        '<span class="qval">' + fmt(r.q, 2) + " s</span></div>";
    }
    host.innerHTML = html;
  }

  function renderKpis() {
    var m = SIM.metrics();
    $("kpiTasks").textContent = m.n;
    $("kpiMean").textContent = fmt(m.meanToleranceMs, 1) + " ms";
    $("kpiDrop").textContent = (m.dropRate * 100).toFixed(1) + "%";
    $("kpiP95").textContent = fmt(m.p95ToleranceMs, 1) + " ms";

    var total = m.n || 1;
    var bar = "";
    var legend = "";
    for (var i = 0; i < 7; i++) {
      var share = m.counts[i] / total;
      bar += '<i style="width:' + (share * 100) + "%;background:" + COLORS[i] + '"></i>';
      legend += '<span><b style="color:' + COLORS[i] + '">' + SHORT[i] + "</b> " +
        m.counts[i] + " (" + (share * 100).toFixed(0) + "%)</span>";
    }
    $("shareBar").innerHTML = bar;
    $("shareLegend").innerHTML = legend;
  }

  function renderLog() {
    var recs = SIM.records;
    if (!recs.length) {
      $("logBody").innerHTML = '<tr><td colspan="11" class="empty">Chưa có step nào.</td></tr>';
      return;
    }
    var start = Math.max(0, recs.length - 45);
    var html = "";
    for (var i = recs.length - 1; i >= start; i--) {
      var r = recs[i];
      html +=
        '<tr class="' + (r.dropped ? "jump" : "") + '">' +
        "<td>" + (r.index + 1) + "</td>" +
        "<td>" + fmt(r.time, 2) + "</td>" +
        "<td>" + fmt(r.task.r, 3) + " / " + fmt(r.task.d, 2) + "</td>" +
        "<td>" + r.label + "</td>" +
        "<td>" + ms(r.txIn) + "</td>" +
        "<td>" + ms(r.wait) + "</td>" +
        "<td>" + ms(r.exec) + "</td>" +
        "<td>" + ms(r.txOut) + "</td>" +
        "<td><b>" + ms(r.total) + "</b></td>" +
        "<td>" + (r.tolerance > 0 ? "+" + ms(r.tolerance) : "0") + "</td>" +
        '<td class="' + (r.dropped ? "bad" : "ok") + '">' + (r.dropped ? "✗" : "✓") + "</td>" +
        "</tr>";
    }
    $("logBody").innerHTML = html;
  }

  /* ---------------- boot ---------------- */
  function boot() {
    var params = new URLSearchParams(window.location.search);
    if (params.get("slot") && SIM_DATA.slots[params.get("slot")]) slot = params.get("slot");
    if (params.get("policy")) policy = params.get("policy");
    $("slot").value = slot;
    $("policy").value = policy;

    SIM = new VECC.SimEngine(SIM_DATA, slot, { policy: policy, seed: seed });
    buildBuses();
    bind();
    render();

    var steps = parseInt(params.get("steps") || "0", 10);
    for (var i = 0; i < steps && !SIM.isDone(); i++) last = SIM.step(SIM.chooseAction());
    if (steps > 0) render();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();

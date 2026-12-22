/* VECC step engine — faithful port of src/vec (busy_until queue, completion mobility).
   Pure logic, no DOM. Usable from the browser and from Node for verification. */
(function (root) {
  "use strict";

  var ACTIONS = 7;
  var SERVER_LABELS = ["BS (F0)", "Xe 1 (F1)", "Xe 2 (F2)", "Xe 3 (F3)", "Xe 4 (F4)", "Xe 5 (F5)", "Cloud"];

  function dbmToWatt(dbm) { return Math.pow(10, dbm / 10) / 1000; }
  function mbToMb(mb) { return mb * 8; }

  function shannonRate(distanceKm, cfg) {
    var d = Math.max(distanceKm * 1000, 1);
    var p = dbmToWatt(cfg.tx_power_dbm);
    var noise = dbmToWatt(cfg.noise_dbm);
    var interf = (cfg.interference_dbm !== null && cfg.interference_dbm !== undefined)
      ? dbmToWatt(cfg.interference_dbm) : 0;
    var snr = (p * Math.pow(d, -cfg.path_loss_alpha)) / (noise + interf);
    return (cfg.bandwidth_mhz * 1e6 * Math.log2(1 + snr)) / 1e6;
  }

  function linear(x, w, b) {
    var out = new Array(w.length);
    for (var i = 0; i < w.length; i++) {
      var row = w[i];
      var s = b[i];
      for (var j = 0; j < row.length; j++) s += row[j] * x[j];
      out[i] = s;
    }
    return out;
  }

  function relu(x) {
    var out = new Array(x.length);
    for (var i = 0; i < x.length; i++) out[i] = x[i] > 0 ? x[i] : 0;
    return out;
  }

  function evalQNet(obs, model) {
    if (!model) return null;
    if (model.dueling) {
      var h = relu(linear(relu(linear(obs, model.f0_w, model.f0_b)), model.f2_w, model.f2_b));
      var v = linear(h, model.val_w, model.val_b)[0];
      var adv = linear(h, model.adv_w, model.adv_b);
      var meanAdv = 0;
      for (var i = 0; i < adv.length; i++) meanAdv += adv[i];
      meanAdv /= adv.length;
      var q = new Array(adv.length);
      for (var k = 0; k < adv.length; k++) q[k] = v + adv[k] - meanAdv;
      return q;
    }
    var hPlain = relu(linear(relu(linear(obs, model.l0_w, model.l0_b)), model.l2_w, model.l2_b));
    return linear(hPlain, model.l4_w, model.l4_b);
  }

  function percentile(values, q) {
    if (!values.length) return 0;
    var a = values.slice().sort(function (x, y) { return x - y; });
    var pos = (a.length - 1) * q;
    var lo = Math.floor(pos);
    var hi = Math.ceil(pos);
    if (lo === hi) return a[lo];
    return a[lo] + (a[hi] - a[lo]) * (pos - lo);
  }

  function mulberry32(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s + 0x6d2b79f5) >>> 0;
      var t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function SimEngine(DATA, slotId, options) {
    this.DATA = DATA;
    this.cfg = DATA.config;
    this.policy = (options && options.policy) || "manual";
    this.seed = (options && options.seed !== undefined && options.seed !== null) ? options.seed : 42;
    this.models = (options && options.models) || root.RL_MODELS || {};
    this.traces = DATA.traces;
    this.reset(slotId || Object.keys(DATA.slots)[0]);
  }

  SimEngine.prototype.reset = function (slotId) {
    this.slotId = String(slotId);
    this.tasks = this.DATA.slots[this.slotId].map(function (r) {
      return { h: r[0], r: r[1], sIn: r[2], sOut: r[3], d: r[4] };
    });
    this.index = 0;
    this.time = this.tasks.length ? this.tasks[0].h : 0;
    this.busyLocal = this.time;
    this.busyVehicles = new Array(this.cfg.num_vehicles).fill(this.time);
    this.distances = new Array(this.cfg.num_vehicles).fill(0);
    this._setDistances(this.time);
    this.records = [];
    this.rng = mulberry32(this.seed);
    this.last = null;
  };

  SimEngine.prototype._setDistances = function (t) {
    for (var v = 0; v < this.cfg.num_vehicles; v++) this.distances[v] = this.getDistance(v, t);
  };

  SimEngine.prototype.getDistance = function (v, t) {
    var tr = this.traces[v];
    if (!tr || !tr.length) return this.cfg.fallback_distance;
    if (t < tr[0][1]) return tr[0][0];
    if (t > tr[tr.length - 1][1]) return this.cfg.fallback_distance;
    var lo = 0;
    var hi = tr.length - 1;
    while (hi - lo > 1) {
      var mid = (lo + hi) >> 1;
      if (tr[mid][1] <= t) lo = mid; else hi = mid;
    }
    var t0 = tr[lo][1], d0 = tr[lo][0], t1 = tr[hi][1], d1 = tr[hi][0];
    if (t1 === t0) return d1;
    return (d1 * (t - t0) + d0 * (t1 - t)) / (t1 - t0);
  };

  SimEngine.prototype.queueLocal = function () { return Math.max(0, this.busyLocal - this.time); };
  SimEngine.prototype.queueVehicle = function (v) { return Math.max(0, this.busyVehicles[v] - this.time); };

  SimEngine.prototype.currentTask = function () {
    return this.index < this.tasks.length ? this.tasks[this.index] : null;
  };

  SimEngine.prototype.isDone = function () { return this.index >= this.tasks.length; };

  /* Evaluate one destination without mutating state. */
  SimEngine.prototype.evaluate = function (action) {
    var cfg = this.cfg;
    var task = this.currentTask();
    if (!task) return null;
    var sIn = mbToMb(task.sIn);
    var sOut = mbToMb(task.sOut);
    var r = task.r;

    if (action === 0) {
      var qLocal = this.queueLocal();
      var execL = r / cfg.f_local_ghz;
      var totalL = qLocal + execL;
      return {
        action: 0, label: SERVER_LABELS[0], kind: "local",
        txIn: 0, wait: qLocal, exec: execL, txOut: 0,
        total: totalL, tolerance: Math.max(0, totalL - task.d), dropped: totalL > task.d,
        rateIn: 0, rateOut: 0, distance: 0, distanceOut: 0,
        finishOffset: totalL, busyUntil: this.time + totalL,
        queueBefore: qLocal
      };
    }

    if (action >= 1 && action <= cfg.num_vehicles) {
      var v = action - 1;
      var qV = this.queueVehicle(v);
      var dist = this.distances[v];
      var rateIn = shannonRate(dist, cfg);
      var txIn = sIn / rateIn;
      var exec = r / cfg.f_vehicle_ghz;
      var wait = Math.max(0, qV - txIn);
      var finish = Math.max(txIn, qV) + exec;
      var distOut = this.getDistance(v, this.time + finish);
      var rateOut = shannonRate(distOut, cfg);
      var txOut = sOut / rateOut;
      var total = finish + txOut;
      return {
        action: action, label: SERVER_LABELS[action], kind: "vehicle", vehicle: v,
        txIn: txIn, wait: wait, exec: exec, txOut: txOut,
        total: total, tolerance: Math.max(0, total - task.d), dropped: total > task.d,
        rateIn: rateIn, rateOut: rateOut, distance: dist, distanceOut: distOut,
        finishOffset: finish, busyUntil: this.time + finish,
        queueBefore: qV
      };
    }

    var cloud = (function (context) {
      var b = context.cfg.backhaul_mbps;
      var txIn = sIn / b, txOut = sOut / b, exec = r / context.cfg.f_cloud_ghz;
      var total = txIn + txOut + exec;
      return {
        action: context.cfg.num_vehicles + 1, label: SERVER_LABELS[context.cfg.num_vehicles + 1], kind: "cloud",
        txIn: txIn, wait: 0, exec: exec, txOut: txOut,
        total: total, tolerance: Math.max(0, total - task.d), dropped: total > task.d,
        rateIn: b, rateOut: b, distance: 0, distanceOut: 0,
        finishOffset: 0, busyUntil: null, queueBefore: 0
      };
    })(this);
    return cloud;
  };

  SimEngine.prototype.evaluateAll = function () {
    var out = [];
    for (var a = 0; a < ACTIONS; a++) out.push(this.evaluate(a));
    return out;
  };

  SimEngine.prototype.buildObs = function () {
    var cfg = this.cfg;
    var task = this.currentTask();
    var obs = new Array(2 * cfg.num_vehicles + 4).fill(0);
    if (task) {
      obs[0] = task.r;
      obs[1] = task.sIn;
      obs[2] = task.d;
    }
    obs[3] = this.queueLocal();
    for (var v = 0; v < cfg.num_vehicles; v++) {
      obs[4 + 2 * v] = this.distances[v];
      obs[5 + 2 * v] = this.queueVehicle(v);
    }
    if (cfg.normalize_state) {
      obs[0] /= cfg.cpu_norm || 0.6;
      obs[1] /= cfg.size_norm || 2.0;
      obs[2] /= cfg.deadline_norm || 1.5;
      obs[3] /= cfg.queue_norm || 5.0;
      for (var k = 0; k < cfg.num_vehicles; k++) {
        obs[4 + 2 * k] /= cfg.dist_norm || 2.5;
        obs[5 + 2 * k] /= cfg.queue_norm || 5.0;
      }
    }
    return obs;
  };

  SimEngine.prototype.qValues = function (policyName) {
    var name = policyName || this.policy;
    var model = this.models && this.models[name];
    if (!model) return null;
    return evalQNet(this.buildObs(), model);
  };

  /* Repo semantics: SL = argmin predicted delay; ST = max min(0, d - delay); RL = argmax Q(s, a). */
  SimEngine.prototype.chooseAction = function () {
    var task = this.currentTask();
    if (!task) return null;
    if (this.policy === "random") return Math.floor(this.rng() * ACTIONS);
    var q = this.qValues(this.policy);
    if (q) {
      var bestRl = 0;
      for (var i = 1; i < q.length; i++) {
        if (q[i] > q[bestRl]) bestRl = i;
      }
      return bestRl;
    }
    var best = 0;
    var bestVal = -Infinity;
    for (var a = 0; a < ACTIONS; a++) {
      var ev = this.evaluate(a);
      var val = this.policy === "st" ? Math.min(0, task.d - ev.total) : -ev.total;
      if (val > bestVal) { bestVal = val; best = a; }
    }
    return best;
  };

  SimEngine.prototype.step = function (action) {
    if (this.isDone()) return null;
    var task = this.currentTask();
    var ev = this.evaluate(action);
    if (action === 0) this.busyLocal = ev.busyUntil;
    else if (action >= 1 && action <= this.cfg.num_vehicles) this.busyVehicles[action - 1] = ev.busyUntil;

    var record = {
      index: this.index,
      time: this.time,
      task: task,
      action: action,
      label: ev.label,
      txIn: ev.txIn,
      wait: ev.wait,
      exec: ev.exec,
      txOut: ev.txOut,
      total: ev.total,
      tolerance: ev.tolerance,
      dropped: ev.dropped,
      distances: this.distances.slice(),
      queues: this.busyVehicles.map(function (b, i) { return Math.max(0, b - this.time); }, this),
      queueLocal: this.queueLocal(),
      chosen: ev
    };
    this.records.push(record);
    this.last = record;

    this.index += 1;
    if (this.index < this.tasks.length) {
      var nextH = this.tasks[this.index].h;
      if (nextH > this.time) {
        this.time = nextH;
        this._setDistances(this.time);
      }
    }
    return record;
  };

  SimEngine.prototype.metrics = function () {
    var recs = this.records;
    var n = recs.length;
    var counts = new Array(ACTIONS).fill(0);
    var tols = [];
    var delays = [];
    var drops = 0;
    for (var i = 0; i < n; i++) {
      counts[recs[i].action] += 1;
      tols.push(recs[i].tolerance * 1000);
      delays.push(recs[i].total * 1000);
      if (recs[i].dropped) drops += 1;
    }
    var mean = function (a) { return a.length ? a.reduce(function (x, y) { return x + y; }, 0) / a.length : 0; };
    return {
      n: n, counts: counts,
      meanToleranceMs: mean(tols),
      meanDelayMs: mean(delays),
      p95ToleranceMs: percentile(tols, 0.95),
      dropRate: n ? drops / n : 0,
      offloadShares: counts.map(function (c) { return n ? c / n : 0; })
    };
  };

  var api = { SimEngine: SimEngine, ACTIONS: ACTIONS, SERVER_LABELS: SERVER_LABELS, shannonRate: shannonRate };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.VECC = api;
})(globalThis);

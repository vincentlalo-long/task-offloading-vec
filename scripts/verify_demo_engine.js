/* Compare demo/engine.js with the Python VecEnv reference produced by
   scripts/verify_demo_engine.py. Usage: node scripts/verify_demo_engine.js ref.json */
"use strict";

const fs = require("fs");
const path = require("path");
const DATA = require(path.join(__dirname, "..", "demo", "data.js"));
const MODELS_PATH = path.join(__dirname, "..", "demo", "models.js");
const RL_MODELS = fs.existsSync(MODELS_PATH) ? require(MODELS_PATH) : {};
const { SimEngine } = require(path.join(__dirname, "..", "demo", "engine.js"));

const ref = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const TOL = 1e-9;
let failures = 0;

function compare(policy, expected) {
  const sim = new SimEngine(DATA, ref.slot, { policy, models: RL_MODELS });
  let maxErr = 0;
  let policyFailures = 0;
  for (let i = 0; i < expected.length; i++) {
    const exp = expected[i];
    const gotAction = sim.chooseAction();
    const rec = sim.step(gotAction);
    if (!rec) {
      console.log(`${policy}: ended early at step ${i}`);
      failures++;
      return;
    }
    if (gotAction !== exp.action) {
      if (policyFailures < 5) {
        console.log(`${policy} step ${i}: action ${gotAction} != ${exp.action}`);
      }
      policyFailures++;
      failures++;
    }
    const err = Math.max(
      Math.abs(rec.total - exp.delay),
      Math.abs(rec.txIn - exp.tx_in),
      Math.abs(rec.wait - exp.wait),
      Math.abs(rec.exec - exp.exec),
      Math.abs(rec.txOut - exp.tx_out)
    );
    maxErr = Math.max(maxErr, err);
    if (err > TOL) {
      if (policyFailures < 5) {
        console.log(`${policy} step ${i}: delay ${rec.total} != ${exp.delay} (err ${err})`);
      }
      policyFailures++;
      failures++;
    }
  }
  console.log(
    `${policy}: ${expected.length} steps, max abs error ${maxErr.toExponential(2)}, ` +
      `tolerance ${TOL} -> ${policyFailures === 0 ? "MATCH" : "MISMATCH"}`
  );
}

for (const [policy, steps] of Object.entries(ref.traces)) {
  compare(policy, steps);
}

if (failures > 0) {
  console.log(`FAILED: ${failures} mismatching steps`);
  process.exit(1);
}
console.log("OK: JS engine matches VecEnv step-by-step.");

// Checks that the browser GRU gives the same probabilities as PyTorch
// on 20 held-out test samples, and that encode() matches train.py.
// Run from the repo root: node tests/test_gru.js
const fs = require("fs");
const path = require("path");
const GRU = require("../docs/gru.js");

const root = path.join(__dirname, "..");
const model = JSON.parse(fs.readFileSync(path.join(root, "docs/model.json")));
const ref = JSON.parse(fs.readFileSync(path.join(root, "reference_outputs.json")));

let maxDiff = 0;
let argmaxAgree = 0;
ref.x.forEach((seq, i) => {
  const p = GRU.predict(model, seq);
  p.forEach((v, j) => { maxDiff = Math.max(maxDiff, Math.abs(v - ref.probs[i][j])); });
  const a = p.indexOf(Math.max(...p));
  const b = ref.probs[i].indexOf(Math.max(...ref.probs[i]));
  if (a === b) argmaxAgree++;
});

// encode() round trip: rebuild a feature vector from its one-hot parts
const T = model.types.length, A = model.n_area;
let encodeOk = true;
ref.x.forEach((seq) => seq.forEach((v) => {
  const stroke = {
    type: model.types[v.slice(0, T).indexOf(1)],
    landing_area: v.slice(T, T + A).indexOf(1) + 1,
    player_location_area: v.slice(T + A, T + 2 * A).indexOf(1) + 1,
    backhand: v[v.length - 2], aroundhead: v[v.length - 1],
  };
  const e = GRU.encode(model, stroke);
  if (e.some((x, k) => x !== v[k])) encodeOk = false;
}));

console.log(`max |prob diff| = ${maxDiff.toExponential(2)}, top-1 agreement ${argmaxAgree}/${ref.x.length}, encode ok: ${encodeOk}`);
if (maxDiff > 1e-4 || argmaxAgree !== ref.x.length || !encodeOk) process.exit(1);
console.log("PASS");

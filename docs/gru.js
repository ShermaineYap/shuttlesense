// Pure-JavaScript forward pass of the trained PyTorch GRU (eval mode).
// Follows PyTorch's gate order (reset, update, new) and equations exactly.
(function (root) {
  const sigmoid = (v) => 1 / (1 + Math.exp(-v));

  function matvec(W, x) {
    const out = new Array(W.length);
    for (let i = 0; i < W.length; i++) {
      let s = 0;
      const row = W[i];
      for (let j = 0; j < x.length; j++) s += row[j] * x[j];
      out[i] = s;
    }
    return out;
  }

  // seq: array of feature vectors (length = window), returns softmax probs
  function predict(model, seq) {
    const w = model.weights;
    const H = model.hidden;
    let h = new Array(H).fill(0);
    for (const x of seq) {
      const gi = matvec(w["gru.weight_ih_l0"], x).map((v, i) => v + w["gru.bias_ih_l0"][i]);
      const gh = matvec(w["gru.weight_hh_l0"], h).map((v, i) => v + w["gru.bias_hh_l0"][i]);
      const next = new Array(H);
      for (let k = 0; k < H; k++) {
        const r = sigmoid(gi[k] + gh[k]);
        const z = sigmoid(gi[H + k] + gh[H + k]);
        const n = Math.tanh(gi[2 * H + k] + r * gh[2 * H + k]);
        next[k] = (1 - z) * n + z * h[k];
      }
      h = next;
    }
    const logits = matvec(w["fc.weight"], h).map((v, i) => v + w["fc.bias"][i]);
    const m = Math.max(...logits);
    const e = logits.map((v) => Math.exp(v - m));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }

  // Same encoding as stroke_features() in train.py
  function encode(model, stroke) {
    const T = model.types.length;
    const A = model.n_area;
    const v = new Array(T + 2 * A + 2).fill(0);
    v[model.types.indexOf(stroke.type)] = 1;
    v[T + stroke.landing_area - 1] = 1;
    v[T + A + stroke.player_location_area - 1] = 1;
    v[v.length - 2] = stroke.backhand ? 1 : 0;
    v[v.length - 1] = stroke.aroundhead ? 1 : 0;
    return v;
  }

  const api = { predict, encode };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.GRU = api;
})(typeof self !== "undefined" ? self : this);

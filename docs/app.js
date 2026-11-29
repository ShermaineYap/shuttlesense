(async function () {
  const [model, metrics, rallies] = await Promise.all(
    ["model.json", "metrics.json", "rallies.json"].map((f) => fetch(f).then((r) => r.json()))
  );
  const TYPES = model.types;
  const SERVES = ["short service", "long service"];
  const pct = (v) => `${Math.round(v * 100)}%`;
  const $ = (s, el = document) => el.querySelector(s);

  // ---------- Predict ----------
  function fillShot(fs, typeOptions, defaults) {
    const typeSel = $('select[data-k="type"]', fs);
    typeOptions.forEach((t) => typeSel.add(new Option(t[0].toUpperCase() + t.slice(1), t)));
    ["landing_area", "player_location_area"].forEach((k) => {
      const sel = $(`select[data-k="${k}"]`, fs);
      for (let a = 1; a <= model.n_area; a++) sel.add(new Option(`Zone ${a}`, a));
    });
    Object.entries(defaults).forEach(([k, v]) => {
      const el = $(`[data-k="${k}"]`, fs);
      if (el.type === "checkbox") el.checked = !!v; else el.value = v;
    });
    fs.addEventListener("change", runPredict);
  }

  function readShot(fs) {
    const g = (k) => $(`[data-k="${k}"]`, fs);
    return {
      type: g("type").value,
      landing_area: +g("landing_area").value,
      player_location_area: +g("player_location_area").value,
      backhand: g("backhand").checked ? 1 : 0,
      aroundhead: g("aroundhead").checked ? 1 : 0,
    };
  }

  // Start with a common real pattern: a short serve answered by a net shot
  fillShot($("#shot1"), TYPES, { type: "short service", landing_area: 7, player_location_area: 8 });
  fillShot($("#shot2"), TYPES.filter((t) => !SERVES.includes(t)), { type: "net shot", landing_area: 7, player_location_area: 8 });

  const bars = $("#bars");
  const replyTypes = TYPES.filter((t) => !SERVES.includes(t));
  replyTypes.forEach((t) => {
    const li = document.createElement("li");
    li.dataset.t = t;
    li.innerHTML = `<span class="bar-name">${t}</span><span class="bar-track"><span class="bar-fill"></span><span class="bar-base" aria-hidden="true"></span></span><span class="bar-pct"></span>`;
    bars.appendChild(li);
  });

  function runPredict() {
    const s1 = readShot($("#shot1"));
    const s2 = readShot($("#shot2"));
    const p = GRU.predict(model, [GRU.encode(model, s1), GRU.encode(model, s2)]);
    const base = metrics.bigram[s2.type];
    let best = 0;
    p.forEach((v, i) => { if (v > p[best]) best = i; });
    $("#answer-type").textContent = TYPES[best];
    $("#answer-conf").textContent = `${pct(p[best])} likely`;
    const ans = $(".answer");
    ans.classList.remove("flash"); void ans.offsetWidth; ans.classList.add("flash");
    bars.querySelectorAll("li").forEach((li) => {
      const i = TYPES.indexOf(li.dataset.t);
      $(".bar-fill", li).style.width = pct(p[i]);
      $(".bar-pct", li).textContent = pct(p[i]);
      const b = $(".bar-base", li);
      if (base) { b.style.display = ""; b.style.left = `calc(${pct(base[i])} - 1px)`; b.title = `Frequency table: ${pct(base[i])}`; }
      else b.style.display = "none";
    });
  }
  runPredict();

  // ---------- Replay ----------
  const sel = $("#rally-select");
  rallies.forEach((r, i) => sel.add(new Option(`Rally ${i + 1}: ${r.strokes.length} shots`, i)));
  const strip = $("#strip");
  let cur, shown, hits, timer;

  function resetRally() {
    clearInterval(timer); timer = null;
    $("#play").textContent = "Play the whole rally";
    cur = rallies[+sel.value];
    strip.innerHTML = "";
    hits = 0;
    shown = 0;
    // The first two shots are given; the model predicts from shot 3 on
    for (let i = 0; i < model.window; i++) addTile(i, null);
    updateTally();
  }

  function addTile(i, guess) {
    const s = cur.strokes[i];
    const li = document.createElement("li");
    li.dataset.p = s.player;
    let guessText = "Given to the model";
    if (guess === null) li.className = "given";
    else {
      const hit = guess.type === s.type;
      if (hit) hits++;
      li.className = (hit ? "hit" : "miss") + " new";
      guessText = hit ? `Predicted correctly (${pct(guess.p)})` : `Model said ${guess.type} (${pct(guess.p)})`;
    }
    li.innerHTML = `<span class="actual">${s.type}</span><span class="guess">${guessText}</span>`;
    strip.appendChild(li);
    shown = i + 1;
  }

  function step() {
    if (shown >= cur.strokes.length) return false;
    const seq = cur.strokes.slice(shown - model.window, shown).map((s) => GRU.encode(model, s));
    const p = GRU.predict(model, seq);
    let best = 0;
    p.forEach((v, i) => { if (v > p[best]) best = i; });
    addTile(shown, { type: TYPES[best], p: p[best] });
    updateTally();
    return shown < cur.strokes.length;
  }

  function updateTally() {
    const n = shown - model.window;
    const done = shown >= cur.strokes.length;
    $("#tally").textContent = n === 0
      ? "Two shots given. Press “Show next shot” to see the first prediction."
      : `${hits} of ${n} replies predicted correctly${done ? ". Rally over." : ""}`;
    $("#step").disabled = done;
    $("#play").disabled = done;
  }

  $("#step").addEventListener("click", step);
  $("#restart").addEventListener("click", resetRally);
  sel.addEventListener("change", resetRally);
  $("#play").addEventListener("click", () => {
    if (timer) { clearInterval(timer); timer = null; $("#play").textContent = "Play the whole rally"; return; }
    $("#play").textContent = "Pause";
    timer = setInterval(() => { if (!step()) { clearInterval(timer); timer = null; $("#play").textContent = "Play the whole rally"; } }, 700);
  });
  resetRally();

  // ---------- Results ----------
  const sp = metrics.split;
  $("#split-text").textContent = `The 44 matches in the dataset were split by match, so no match appears in more than one set: ${sp.matches[0]} matches for training, ${sp.matches[1]} for choosing when to stop, and ${sp.matches[2]} matches (${sp.samples[2].toLocaleString()} predictions) kept aside for the scores below.`;
  const body = $("#scores-body");
  metrics.results.forEach((r) => {
    const tr = document.createElement("tr");
    if (r.model.startsWith("GRU")) tr.className = "ours";
    tr.innerHTML = `<td>${r.model}</td><td>${(r.top1 * 100).toFixed(1)}%</td><td>${(r.top3 * 100).toFixed(1)}%</td><td>${r.macro_f1.toFixed(3)}</td>`;
    body.appendChild(tr);
  });
  try {
    const s = await fetch("seeds.json").then((r) => r.json());
    const f = (k) => `${(Math.round(s[k].mean * 1000 + 1e-9) / 10).toFixed(1)}%`;
    $("#seeds-text").textContent = `Is that lead real? Repeating the whole comparison over five other match splits, the network averaged ${f("GRU")} top-1, the random forest ${f("Random forest")} and the trigram table ${f("Trigram")}. The network came out ahead of the random forest in ${s.gru_beats_rf_in}.`;
  } catch (e) { /* robustness numbers are optional */ }
  const rec = $("#recall");
  Object.entries(metrics.per_class_gru)
    .filter(([, v]) => v.recall !== null)
    .sort((a, b) => b[1].recall - a[1].recall)
    .forEach(([t, v]) => {
      const li = document.createElement("li");
      li.innerHTML = `<span class="rn">${t}</span><span class="rt"><span class="rf" style="width:${pct(v.recall)}"></span></span><span class="rp">${pct(v.recall)}</span>`;
      li.title = `${v.n} real ${t} replies in the test matches`;
      rec.appendChild(li);
    });
})();

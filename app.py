"""House price estimator (KNN regression). Keep knn_regression.pkl beside this file."""
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

CURRENCY = "$"  # change to match the currency of your training data

app = Flask(__name__)
with open(Path(__file__).with_name("knn_regression.pkl"), "rb") as f:
    model = pickle.load(f)  # only unpickle files you trust
FEATURES = list(model.feature_names_in_)

# name: (label, min, max, step, default), ranges taken from the training data
FIELDS = {
    "Square_Footage": ("Living area (sq ft)", 503, 4999, 1, 2200),
    "Num_Bedrooms": ("Bedrooms", 1, 5, 1, 3),
    "Num_Bathrooms": ("Bathrooms", 1, 3, 1, 2),
    "Year_Built": ("Year built", 1950, 2022, 1, 1995),
    "Lot_Size": ("Lot size (acres)", 0.52, 4.98, 0.01, 2.5),
    "Garage_Size": ("Garage (cars)", 0, 2, 1, 1),
    "Neighborhood_Quality": ("Neighbourhood quality (1 to 10)", 1, 10, 1, 6),
}


@app.get("/")
def home():
    return render_template_string(PAGE, fields=FIELDS, currency=CURRENCY)


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    try:
        values = {n: float(data[n]) for n in FEATURES}
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Every field needs a number."), 400
    for n, v in values.items():
        label, lo, hi = FIELDS[n][:3]
        if not lo <= v <= hi:  # also rejects NaN
            return jsonify(error=f"{label} must be between {lo} and {hi}."), 400

    row = pd.DataFrame([values], columns=FEATURES)
    price = float(model.predict(row)[0])

    # The houses the estimate is averaged from
    _, idx = model.kneighbors(row)
    homes = [
        {**dict(zip(FEATURES, model._fit_X[i].tolist())), "price": float(model._y[i])}
        for i in idx[0]
    ]
    return jsonify(price=price, homes=homes)


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House price estimator</title>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400;12..96,700&display=swap" rel="stylesheet">
<style>
:root{--bg:#eef2f6;--card:#fff;--ink:#14263d;--soft:#5b6b80;--line:#cfd9e5;--blue:#1d5fd1}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 'Bricolage Grotesque',system-ui,sans-serif}
main{max-width:1040px;margin:auto;padding:32px 20px;display:grid;grid-template-columns:1fr 1fr;gap:28px}
header{grid-column:1/-1}
h1{margin:0;font-size:2rem}h2{font-size:1.1rem;margin:24px 0 8px}
p{margin:4px 0;color:var(--soft)}
form,.result{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:24px}
label{display:block;margin-bottom:16px}
.row{display:flex;justify-content:space-between;gap:12px}
output{font-weight:700;font-variant-numeric:tabular-nums}
input{width:100%;accent-color:var(--blue)}
.result{align-self:start;position:sticky;top:16px}
svg{display:block;width:100%;height:170px}
#price{font-size:clamp(2.2rem,6vw,3.4rem);font-weight:700;font-variant-numeric:tabular-nums}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:.9rem;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:6px;border-bottom:1px solid var(--line)}
#msg{color:#b3261e}
@media(max-width:760px){main{grid-template-columns:1fr}.result{position:static}}
</style>
</head>
<body>
<main>
<header>
  <h1>What is this house worth?</h1>
  <p>Move the sliders. The price updates from the 5 most similar houses in the training data.</p>
</header>

<form id="form">
{% for name, f in fields.items() %}
  <label>
    <span class="row">{{ f[0] }} <output id="o_{{ name }}">{{ f[4] }}</output></span>
    <input type="range" name="{{ name }}" min="{{ f[1] }}" max="{{ f[2] }}" step="{{ f[3] }}" value="{{ f[4] }}">
  </label>
{% endfor %}
</form>

<section class="result">
  <svg viewBox="0 0 320 170" aria-label="Sketch of the house, sized by living area">
    <line x1="10" y1="160" x2="310" y2="160" stroke="#14263d" stroke-width="2"/>
    <g id="house" fill="#fff" stroke="#1d5fd1" stroke-width="3" stroke-linejoin="round"></g>
  </svg>
  <div id="price" aria-live="polite">...</div>
  <p id="msg" role="alert"></p>
  <h2>Similar houses used for this price</h2>
  <div class="scroll">
    <table>
      <thead><tr><th>Sq ft</th><th>Beds</th><th>Baths</th><th>Built</th><th>Price</th></tr></thead>
      <tbody id="homes"></tbody>
    </table>
  </div>
</section>
</main>

<script>
const form = document.getElementById('form');
const $ = id => document.getElementById(id);
const money = v => {{ currency|tojson }} + Math.round(v).toLocaleString('en-US');
let timer, latest = 0;

function draw(d) {
  const w = 80 + (d.Square_Footage - 503) / 4496 * 150;
  const x = 160 - w / 2, top = 90;
  let s = `<path d="M${x} 160V${top}L160 30L${x + w} ${top}V160Z"/>
           <rect x="150" y="122" width="20" height="38"/>`;
  for (let i = 0; i < d.Num_Bedrooms; i++)
    s += `<rect x="${x + 8 + i * (w - 16) / d.Num_Bedrooms}" y="96" width="9" height="12"/>`;
  $('house').innerHTML = s;
}

async function update() {
  const data = Object.fromEntries(new FormData(form));
  for (const [k, v] of Object.entries(data)) $('o_' + k).textContent = v;
  draw(data);
  const id = ++latest;
  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(data)
    });
    const out = await res.json();
    if (id !== latest) return;  // ignore outdated replies
    if (!res.ok) throw new Error(out.error);
    $('msg').textContent = '';
    $('price').textContent = money(out.price);
    $('homes').innerHTML = out.homes.map(h =>
      `<tr><td>${h.Square_Footage}</td><td>${h.Num_Bedrooms}</td><td>${h.Num_Bathrooms}</td>
       <td>${h.Year_Built}</td><td>${money(h.price)}</td></tr>`).join('');
  } catch (e) {
    $('msg').textContent = 'Could not estimate the price: ' + e.message;
  }
}

form.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(update, 120); });
form.addEventListener('submit', e => e.preventDefault());
update();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(debug=False)
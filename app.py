
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request


# =====================================================
# CONFIGURATION
# =====================================================

CURRENCY = "$"

app = Flask(__name__)

MODEL_PATH = Path(__file__).with_name("knn_regression.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURES = list(model.feature_names_in_)

FIELDS = {
    "Square_Footage": (
        "Living Area", "sq ft", 503, 4999, 1, 2200
    ),
    "Num_Bedrooms": (
        "Bedrooms", "bed", 1, 5, 1, 3
    ),
    "Num_Bathrooms": (
        "Bathrooms", "bath", 1, 3, 1, 2
    ),
    "Year_Built": (
        "Year Built", "year", 1950, 2022, 1, 1995
    ),
    "Lot_Size": (
        "Lot Size", "acres", 0.52, 4.98, 0.01, 2.5
    ),
    "Garage_Size": (
        "Garage Capacity", "cars", 0, 2, 1, 1
    ),
    "Neighborhood_Quality": (
        "Neighborhood Quality", "score / 10", 1, 10, 1, 6
    ),
}

if set(FEATURES) != set(FIELDS):
    raise ValueError(
        "Model feature names do not match FIELDS definitions."
    )


# =====================================================
# HOME ROUTE
# =====================================================

@app.get("/")
def home():

    return render_template_string(
        PAGE,
        fields=FIELDS,
        currency=CURRENCY
    )


# =====================================================
# PREDICTION ROUTE
# =====================================================

@app.post("/predict")
def predict():

    data = request.get_json(silent=True) or {}

    try:

        values = {
            name: float(data[name])
            for name in FEATURES
        }

    except (KeyError, TypeError, ValueError):

        return jsonify(
            error="Please provide valid values for every field."
        ), 400

    for name, value in values.items():

        label, unit, minimum, maximum, step, default = FIELDS[name]

        if not minimum <= value <= maximum:

            return jsonify(
                error=f"{label} must be between {minimum} and {maximum}."
            ), 400

        if step == 1 and not value.is_integer():

            return jsonify(
                error=f"{label} must be a whole number."
            ), 400

    row = pd.DataFrame(
        [values],
        columns=FEATURES
    )

    price = float(model.predict(row)[0])

    distances, indices = model.kneighbors(row)

    homes = []

    for distance, index in zip(distances[0], indices[0]):

        home = dict(
            zip(
                FEATURES,
                model._fit_X[index].tolist()
            )
        )

        home["price"] = float(model._y[index])

        home["distance"] = float(distance)

        homes.append(home)

    prices = [h["price"] for h in homes]

    statistics = {
        "average": sum(prices) / len(prices),
        "minimum": min(prices),
        "maximum": max(prices),
    }

    return jsonify(
        price=price,
        homes=homes,
        statistics=statistics
    )


# =====================================================
# FRONTEND
# =====================================================

PAGE = r"""
<!DOCTYPE html>

<html lang="en">

<head>

<meta charset="UTF-8">

<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>EstateIQ | AI Property Valuation</title>

<link rel="preconnect" href="https://fonts.googleapis.com">

<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap"
rel="stylesheet">

<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>


<style>

/* =====================================================
   DARK THEME VARIABLES
===================================================== */

:root {

    --bg: #070B16;

    --surface: #0D1426;

    --surface2: #111D34;

    --surface3: #172541;

    --primary: #397BFF;

    --cyan: #00D9FF;

    --purple: #9B70FF;

    --green: #00E5A0;

    --text: #F0F5FF;

    --muted: #8798B7;

    --border: rgba(93, 145, 255, .17);

    --glow: rgba(0, 217, 255, .15);

    --shadow: 0 0 30px rgba(0, 110, 255, .06);

}


/* =====================================================
   GLOBAL
===================================================== */

* {

    margin: 0;

    padding: 0;

    box-sizing: border-box;

}

html {

    scroll-behavior: smooth;

}

body {

    background: var(--bg);

    color: var(--text);

    font-family: 'DM Sans', sans-serif;

    min-height: 100vh;

    overflow-x: hidden;

}

button, input {

    font-family: inherit;

}

.container {

    width: 100%;

    max-width: 1500px;

    padding: 30px 38px;

    margin: auto;

}


/* =====================================================
   BACKGROUND GLOW EFFECTS
===================================================== */

body::before {

    content: "";

    position: fixed;

    width: 500px;

    height: 500px;

    top: -200px;

    right: -150px;

    background: radial-gradient(
        circle,
        rgba(0, 110, 255, .12),
        transparent 70%
    );

    pointer-events: none;

    z-index: -1;

}

body::after {

    content: "";

    position: fixed;

    width: 450px;

    height: 450px;

    bottom: -200px;

    left: -150px;

    background: radial-gradient(
        circle,
        rgba(0, 217, 255, .09),
        transparent 70%
    );

    pointer-events: none;

    z-index: -1;

}


/* =====================================================
   HEADER
===================================================== */

.header {

    display: flex;

    justify-content: space-between;

    align-items: center;

    margin-bottom: 48px;

    animation: slideDown .7s ease;

}

.brand {

    display: flex;

    align-items: center;

    gap: 14px;

}

.logo {

    width: 52px;

    height: 52px;

    border-radius: 15px;

    display: grid;

    place-items: center;

    font-size: 29px;

    color: white;

    background: linear-gradient(
        135deg,
        #246BFF,
        #00C8FF
    );

    box-shadow:
        0 0 15px rgba(0, 160, 255, .45),
        0 0 35px rgba(0, 160, 255, .15);

}

.brand h2 {

    font-family: 'Space Grotesk';

    font-size: 24px;

    font-weight: 700;

    letter-spacing: -.5px;

}

.brand h2 span {

    color: var(--cyan);

}

.brand p {

    color: var(--muted);

    font-size: 11px;

    letter-spacing: 1.5px;

    text-transform: uppercase;

    margin-top: 3px;

}

.status {

    display: flex;

    align-items: center;

    gap: 9px;

    padding: 10px 16px;

    border: 1px solid rgba(0, 229, 160, .25);

    border-radius: 30px;

    background: rgba(0, 229, 160, .06);

    color: var(--green);

    font-size: 11px;

    font-weight: 700;

    letter-spacing: 1px;

}

.status-dot {

    height: 8px;

    width: 8px;

    background: var(--green);

    border-radius: 50%;

    box-shadow: 0 0 10px var(--green);

    animation: blink 1.5s infinite;

}


/* =====================================================
   INTRO
===================================================== */

.intro {

    margin-bottom: 30px;

    animation: fadeUp .8s ease;

}

.intro h1 {

    font-family: 'Space Grotesk';

    font-size: clamp(28px, 4vw, 40px);

    font-weight: 700;

    letter-spacing: -1px;

    margin-bottom: 10px;

}

.intro h1 span {

    background: linear-gradient(
        90deg,
        #4D8DFF,
        #00D9FF
    );

    -webkit-background-clip: text;

    background-clip: text;

    color: transparent;

}

.intro p {

    color: var(--muted);

    font-size: 14px;

    line-height: 1.7;

}


/* =====================================================
   DASHBOARD GRID
===================================================== */

.dashboard {

    display: grid;

    grid-template-columns: 1.02fr 1fr;

    gap: 24px;

    align-items: start;

}


/* =====================================================
   GLASS CARDS
===================================================== */

.card {

    background: linear-gradient(
        145deg,
        rgba(17, 29, 52, .95),
        rgba(10, 17, 34, .98)
    );

    border: 1px solid var(--border);

    border-radius: 18px;

    padding: 25px;

    position: relative;

    box-shadow: var(--shadow);

    transition:
        border-color .3s,
        box-shadow .3s,
        transform .3s;

}

.card::before {

    content: "";

    position: absolute;

    top: 0;

    left: 15%;

    width: 70%;

    height: 1px;

    background: linear-gradient(
        90deg,
        transparent,
        var(--cyan),
        transparent
    );

    opacity: .35;

}

.card:hover {

    border-color: rgba(0, 217, 255, .35);

    box-shadow:
        0 0 20px rgba(0, 130, 255, .09),
        inset 0 0 15px rgba(0, 217, 255, .015);

}

.card-heading {

    display: flex;

    justify-content: space-between;

    align-items: center;

    margin-bottom: 27px;

    gap: 10px;

}

.card-heading h3 {

    font-family: 'Space Grotesk';

    font-size: 17px;

    font-weight: 600;

}

.card-heading span {

    color: var(--muted);

    font-size: 11px;

}


/* =====================================================
   INPUT FIELDS
===================================================== */

.field {

    margin-bottom: 29px;

}

.field-top {

    display: flex;

    justify-content: space-between;

    align-items: center;

    margin-bottom: 15px;

    gap: 10px;

}

.field label {

    font-size: 13px;

    font-weight: 600;

    color: #DCE8FF;

}

.input-wrap {

    display: flex;

    align-items: center;

    gap: 8px;

}

.number-input {

    width: 105px;

    background: #101C34;

    color: var(--cyan);

    border: 1px solid rgba(0, 217, 255, .3);

    padding: 9px 10px;

    border-radius: 9px;

    text-align: center;

    font-weight: 700;

    outline: none;

    font-size: 13px;

    transition: .25s;

}

.number-input:focus {

    border-color: var(--cyan);

    box-shadow: 0 0 12px rgba(0, 217, 255, .2);

}

.unit {

    font-size: 10px;

    color: var(--muted);

    white-space: nowrap;

}

.selected-value {

    color: var(--cyan);

    background: rgba(0, 217, 255, .09);

    border: 1px solid rgba(0, 217, 255, .22);

    padding: 6px 14px;

    border-radius: 8px;

    font-size: 13px;

    font-weight: 700;

}


/* =====================================================
   NEON SLIDERS
===================================================== */

.range-wrapper {

    display: flex;

    align-items: center;

    gap: 15px;

}

.range-wrapper input[type=range] {

    flex: 1;

    min-width: 0;

}

input[type=range] {

    appearance: none;

    width: 100%;

    height: 5px;

    background: #253653;

    border-radius: 20px;

    outline: none;

    cursor: pointer;

}

input[type=range]::-webkit-slider-thumb {

    appearance: none;

    width: 18px;

    height: 18px;

    background: var(--cyan);

    border: 3px solid #10243B;

    border-radius: 50%;

    box-shadow:
        0 0 8px var(--cyan),
        0 0 18px rgba(0, 217, 255, .6);

    transition: .2s;

}

input[type=range]::-webkit-slider-thumb:hover {

    transform: scale(1.25);

    box-shadow:
        0 0 12px var(--cyan),
        0 0 25px var(--cyan);

}

input[type=range]::-moz-range-thumb {

    width: 13px;

    height: 13px;

    background: var(--cyan);

    border: 3px solid #10243B;

    border-radius: 50%;

    box-shadow: 0 0 12px var(--cyan);

}

.range-current {

    min-width: 68px;

    text-align: center;

    padding: 7px 9px;

    color: var(--cyan);

    background: rgba(0, 217, 255, .09);

    border: 1px solid rgba(0, 217, 255, .25);

    border-radius: 8px;

    font-size: 12px;

    font-weight: 800;

    font-variant-numeric: tabular-nums;

    white-space: nowrap;

}

.range-labels {

    display: flex;

    justify-content: space-between;

    color: #657895;

    font-size: 10px;

    margin-top: 9px;

}


/* =====================================================
   MULTIPLE SELECTION BUTTONS
===================================================== */

.option-group {

    display: grid;

    grid-template-columns: repeat(5, minmax(0, 1fr));

    gap: 9px;

}

.option-btn {

    background: #101C34;

    color: #9EAECA;

    border: 1px solid rgba(113, 145, 195, .18);

    border-radius: 10px;

    padding: 12px 4px;

    cursor: pointer;

    font-size: 15px;

    font-weight: 700;

    transition: all .25s ease;

}

.option-btn small {

    display: block;

    font-size: 9px;

    font-weight: 500;

    margin-top: 4px;

}

.option-btn:hover {

    color: var(--cyan);

    border-color: var(--cyan);

    box-shadow: 0 0 12px rgba(0, 217, 255, .12);

    transform: translateY(-2px);

}

.option-btn.active {

    background: linear-gradient(
        135deg,
        #1550B7,
        #087AAB
    );

    color: white;

    border-color: var(--cyan);

    box-shadow:
        0 0 10px rgba(0, 217, 255, .2),
        inset 0 0 12px rgba(0, 217, 255, .1);

    transform: translateY(-2px);

}


/* =====================================================
   BUTTONS
===================================================== */

.actions {

    display: flex;

    gap: 12px;

    margin-top: 30px;

}

.btn {

    border: none;

    border-radius: 10px;

    padding: 14px 18px;

    cursor: pointer;

    font-weight: 700;

    font-size: 12px;

    transition: .25s;

}

.btn-primary {

    flex: 1;

    color: white;

    background: linear-gradient(
        100deg,
        #245CDE,
        #087DAF
    );

    box-shadow: 0 0 15px rgba(0, 125, 255, .15);

}

.btn-primary:hover {

    transform: translateY(-2px);

    box-shadow: 0 0 22px rgba(0, 170, 255, .3);

}

.btn-secondary {

    background: #192944;

    color: #B6C9E8;

    border: 1px solid #2B4163;

}

.btn-secondary:hover {

    border-color: var(--cyan);

    color: var(--cyan);

}

.btn:disabled {

    opacity: .65;

    cursor: wait;

}

.loading {

    display: none;

    width: 13px;

    height: 13px;

    border: 2px solid rgba(255,255,255,.3);

    border-top-color: white;

    border-radius: 50%;

    animation: spin .7s linear infinite;

    margin-right: 8px;

    vertical-align: middle;

}

.loading-state .loading {

    display: inline-block;

}


/* =====================================================
   PREDICTION CARD
===================================================== */

.result-card {

    background:
        radial-gradient(
            circle at 90% 10%,
            rgba(0, 217, 255, .18),
            transparent 40%
        ),
        linear-gradient(
            135deg,
            #102B61,
            #102043 60%,
            #10162C
        );

    border: 1px solid rgba(0, 217, 255, .35);

    margin-bottom: 20px;

    overflow: hidden;

    box-shadow:
        0 0 25px rgba(0, 110, 255, .12),
        inset 0 0 25px rgba(0, 217, 255, .025);

}

.result-card::after {

    content: "";

    position: absolute;

    width: 200px;

    height: 200px;

    right: -80px;

    bottom: -110px;

    border-radius: 50%;

    border: 1px solid rgba(0, 217, 255, .25);

    box-shadow:
        0 0 25px rgba(0, 217, 255, .12),
        inset 0 0 20px rgba(0, 217, 255, .08);

}

.result-label {

    color: #9BBDEB;

    font-size: 11px;

    font-weight: 700;

    letter-spacing: 2px;

}

#price {

    font-family: 'Space Grotesk';

    font-size: clamp(32px, 4vw, 45px);

    font-weight: 700;

    color: white;

    margin: 15px 0;

    text-shadow: 0 0 20px rgba(0, 217, 255, .3);

    font-variant-numeric: tabular-nums;

}

.result-description {

    font-size: 12px;

    color: #9CB3D7;

    line-height: 1.6;

}

.result-badge {

    display: inline-block;

    margin-top: 20px;

    color: var(--cyan);

    background: rgba(0, 217, 255, .08);

    border: 1px solid rgba(0, 217, 255, .2);

    padding: 8px 13px;

    border-radius: 30px;

    font-size: 10px;

    letter-spacing: .5px;

}


/* =====================================================
   STATISTICS
===================================================== */

.stats {

    display: grid;

    grid-template-columns: repeat(3, 1fr);

    gap: 12px;

    margin-bottom: 20px;

}

.stat-card {

    background: var(--surface);

    border: 1px solid var(--border);

    padding: 17px 13px;

    border-radius: 12px;

    transition: .3s;

}

.stat-card:hover {

    border-color: rgba(0, 217, 255, .4);

    box-shadow: 0 0 15px rgba(0, 217, 255, .08);

}

.stat-card p {

    color: var(--muted);

    font-size: 9px;

    letter-spacing: 1px;

    margin-bottom: 10px;

}

.stat-card h3 {

    color: var(--cyan);

    font-family: 'Space Grotesk';

    font-size: clamp(13px, 1.6vw, 18px);

    font-weight: 700;

    overflow-wrap: anywhere;

}


/* =====================================================
   CHARTS
===================================================== */

.chart-card {

    margin-bottom: 20px;

}

.chart-container {

    position: relative;

    width: 100%;

    height: 260px;

}

.chart-legend {

    display: flex;

    flex-wrap: wrap;

    gap: 18px;

    color: var(--muted);

    font-size: 11px;

    margin-bottom: 17px;

}

.legend-dot {

    display: inline-block;

    width: 9px;

    height: 9px;

    border-radius: 3px;

    margin-right: 6px;

    box-shadow: 0 0 7px currentColor;

}


/* =====================================================
   TABLE
===================================================== */

.table-wrapper {

    overflow-x: auto;

}

table {

    width: 100%;

    border-collapse: collapse;

    min-width: 520px;

    font-size: 12px;

}

th {

    background: #101C34;

    color: #7F96B8;

    text-align: left;

    font-size: 10px;

    padding: 15px 12px;

    letter-spacing: .5px;

}

td {

    padding: 15px 12px;

    color: #B8C9E2;

    border-bottom: 1px solid rgba(100, 140, 200, .12);

}

tr:hover td {

    background: rgba(0, 217, 255, .035);

}

.price-cell {

    color: var(--cyan);

    font-weight: 700;

}


/* =====================================================
   ERROR MESSAGE
===================================================== */

#msg {

    color: #FF7188;

    font-size: 12px;

    margin-top: 12px;

}


/* =====================================================
   FOOTER
===================================================== */

.footer {

    text-align: center;

    padding: 30px 10px;

    margin-top: 25px;

    color: #60738F;

    font-size: 11px;

    line-height: 1.8;

    border-top: 1px solid rgba(100, 150, 255, .1);

}


/* =====================================================
   ANIMATIONS
===================================================== */

@keyframes fadeUp {

    from {

        opacity: 0;

        transform: translateY(20px);

    }

    to {

        opacity: 1;

        transform: translateY(0);

    }

}

@keyframes slideDown {

    from {

        opacity: 0;

        transform: translateY(-15px);

    }

    to {

        opacity: 1;

        transform: translateY(0);

    }

}

@keyframes spin {

    to {

        transform: rotate(360deg);

    }

}

@keyframes blink {

    50% {

        opacity: .35;

        box-shadow: none;

    }

}

@keyframes pricePulse {

    0% {

        opacity: .4;

        transform: translateY(8px);

    }

    100% {

        opacity: 1;

        transform: translateY(0);

    }

}

.price-update {

    animation: pricePulse .5s ease;

}


/* =====================================================
   RESPONSIVE
===================================================== */

@media(max-width: 950px) {

    .dashboard {

        grid-template-columns: 1fr;

    }

}

@media(max-width: 600px) {

    .container {

        padding: 20px 13px;

    }

    .header {

        margin-bottom: 32px;

    }

    .brand h2 {

        font-size: 20px;

    }

    .status {

        font-size: 9px;

        padding: 8px;

    }

    .card {

        padding: 18px;

    }

    .option-group {

        gap: 5px;

    }

    .option-btn {

        font-size: 13px;

        padding: 10px 3px;

    }

    .stats {

        gap: 7px;

    }

    .stat-card {

        padding: 12px 8px;

    }

    .actions {

        flex-direction: column;

    }

    .chart-container {

        height: 230px;

    }

}

</style>

</head>


<body>


<div class="container">


<!-- =====================================================
     HEADER
===================================================== -->

<header class="header">

    <div class="brand">

        <div class="logo">⌂</div>

        <div>

            <h2>Estate<span>IQ</span></h2>

            <p>AI Real Estate Intelligence</p>

        </div>

    </div>

    <div class="status">

        <span class="status-dot"></span>

        KNN MODEL ACTIVE

    </div>

</header>


<!-- =====================================================
     INTRO
===================================================== -->

<section class="intro">

    <h1>
        Discover Your
        <span>Property Value.</span>
    </h1>

    <p>
        Intelligent property valuation powered by
        Machine Learning and K-Nearest Neighbors Regression.
    </p>

</section>


<!-- =====================================================
     MAIN DASHBOARD
===================================================== -->

<div class="dashboard">


<!-- =====================================================
     LEFT SIDE: INPUTS
===================================================== -->

<section class="card">

    <div class="card-heading">

        <h3>◈ Property Details</h3>

        <span>7 Parameters</span>

    </div>


    <form id="form">

        {% for name, f in fields.items() %}

        <div class="field">

            <div class="field-top">

                <label>{{ f[0] }}</label>

                {% if name in [
                    'Num_Bedrooms',
                    'Num_Bathrooms',
                    'Garage_Size'
                ] %}

                <span
                    class="selected-value"
                    id="display_{{ name }}"
                >
                    {{ f[5] }}
                </span>

                {% else %}

                <div class="input-wrap">

                    <input
                        class="number-input"
                        type="number"
                        id="{{ name }}"
                        name="{{ name }}"
                        min="{{ f[2] }}"
                        max="{{ f[3] }}"
                        step="{{ f[4] }}"
                        value="{{ f[5] }}"
                        required
                    >

                    <span class="unit">{{ f[1] }}</span>

                </div>

                {% endif %}

            </div>


            {% if name in [
                'Num_Bedrooms',
                'Num_Bathrooms',
                'Garage_Size'
            ] %}


            <!-- MULTIPLE SELECT OPTIONS -->

            <div class="option-group">

                {% for option in range(
                    f[2]|int,
                    f[3]|int + 1
                ) %}

                <button

                    type="button"

                    class="option-btn {% if option == f[5] %}active{% endif %}"

                    data-field="{{ name }}"

                    data-value="{{ option }}"

                    aria-pressed="{% if option == f[5] %}true{% else %}false{% endif %}"

                >

                    {{ option }}

                    <small>

                        {% if name == 'Num_Bedrooms' %}

                            Bed

                        {% elif name == 'Num_Bathrooms' %}

                            Bath

                        {% else %}

                            Cars

                        {% endif %}

                    </small>

                </button>

                {% endfor %}

            </div>


            <input

                type="hidden"

                name="{{ name }}"

                id="{{ name }}"

                value="{{ f[5] }}"

            >


            {% else %}


            <!-- SLIDER INPUT -->

            <div class="range-wrapper">

                <input

                    type="range"

                    id="range_{{ name }}"

                    min="{{ f[2] }}"

                    max="{{ f[3] }}"

                    step="{{ f[4] }}"

                    value="{{ f[5] }}"

                >

                <span

                    class="range-current"

                    id="display_{{ name }}"

                >

                    {{ f[5] }}

                </span>

            </div>


            <div class="range-labels">

                <span>{{ f[2] }}</span>

                <span>{{ f[3] }}</span>

            </div>


            {% endif %}

        </div>

        {% endfor %}


        <!-- ACTION BUTTONS -->

        <div class="actions">

            <button

                type="submit"

                class="btn btn-primary"

                id="predictBtn"

            >

                <span class="loading"></span>

                <span id="btnText">
                    ✦ Calculate Property Value
                </span>

            </button>


            <button

                type="button"

                class="btn btn-secondary"

                id="resetBtn"

            >

                ↻ Reset

            </button>

        </div>


        <p id="msg" role="alert"></p>


    </form>

</section>


<!-- =====================================================
     RIGHT SIDE: RESULTS
===================================================== -->

<section>


    <!-- PREDICTION CARD -->

    <div class="card result-card">

        <p class="result-label">

            ESTIMATED PROPERTY VALUE

        </p>


        <div id="price">

            Calculating...

        </div>


        <p class="result-description">

            Estimated using the five nearest
            properties in the training dataset.

        </p>


        <div class="result-badge">

            ✦ AI POWERED PREDICTION

        </div>

    </div>


    <!-- STATISTICS -->

    <div class="stats">


        <div class="stat-card">

            <p>AVERAGE PRICE</p>

            <h3 id="average">--</h3>

        </div>


        <div class="stat-card">

            <p>LOWEST PRICE</p>

            <h3 id="minimum">--</h3>

        </div>


        <div class="stat-card">

            <p>HIGHEST PRICE</p>

            <h3 id="maximum">--</h3>

        </div>


    </div>


    <!-- MIXED CHART -->

    <div class="card chart-card">

        <div class="card-heading">

            <h3>Price Comparison</h3>

            <span>5 Similar Properties</span>

        </div>


        <div class="chart-legend">

            <span>

                <i
                    class="legend-dot"
                    style="background:#397BFF"
                ></i>

                Similar Properties

            </span>


            <span>

                <i
                    class="legend-dot"
                    style="background:#00E5A0"
                ></i>

                Predicted Price

            </span>

        </div>


        <div class="chart-container">

            <canvas id="priceChart"></canvas>

        </div>

    </div>


    <!-- PROPERTY FEATURES -->

    <div class="card chart-card">

        <div class="card-heading">

            <h3>Property Analytics</h3>

            <span>Input Overview</span>

        </div>


        <div class="chart-container">

            <canvas id="featureChart"></canvas>

        </div>

    </div>


</section>


</div>


<!-- =====================================================
     SIMILAR PROPERTIES TABLE
===================================================== -->

<section class="card" style="margin-top:25px;">

    <div class="card-heading">

        <h3>◈ Similar Properties</h3>

        <span>Nearest neighbours from training data</span>

    </div>


    <div class="table-wrapper">

        <table>

            <thead>

                <tr>

                    <th>PROPERTY</th>

                    <th>AREA</th>

                    <th>BEDS</th>

                    <th>BATHS</th>

                    <th>YEAR</th>

                    <th>PRICE</th>

                </tr>

            </thead>


            <tbody id="homes">

                <tr>

                    <td colspan="6">

                        Waiting for prediction...

                    </td>

                </tr>

            </tbody>

        </table>

    </div>

</section>


<footer class="footer">

    EstateIQ | AI Real Estate Intelligence

    <br>

    Powered by K-Nearest Neighbors Regression

</footer>


</div>


<!-- =====================================================
     JAVASCRIPT
===================================================== -->

<script>


// =====================================================
// INITIAL VARIABLES
// =====================================================

const form = document.getElementById('form');

const $ = id => document.getElementById(id);

const currency = {{ currency|tojson }};

const featureNames = {{ fields.keys()|list|tojson }};

let timer;

let latest = 0;

let priceChart = null;

let featureChart = null;

let lastPrice = 0;


// =====================================================
// MONEY FORMAT
// =====================================================

function money(value) {

    return currency + Number(value).toLocaleString(
        'en-US',
        {
            maximumFractionDigits: 0
        }
    );

}


// =====================================================
// GET FORM VALUES
// =====================================================

function getValues() {

    const data = {};

    featureNames.forEach(name => {

        data[name] = Number($(name).value);

    });

    return data;

}


// =====================================================
// UPDATE SLIDER TRACK
// =====================================================

function updateSliderTrack(range) {

    const min = Number(range.min);

    const max = Number(range.max);

    const value = Number(range.value);

    const percentage =
        ((value - min) / (max - min)) * 100;

    range.style.background = `
        linear-gradient(
            90deg,
            #397BFF 0%,
            #00D9FF ${percentage}%,
            #253653 ${percentage}%,
            #253653 100%
        )
    `;

}


// =====================================================
// SYNC SLIDERS AND INPUT BOXES
// =====================================================

featureNames.forEach(name => {

    const number = $(name);

    // Skip hidden inputs.
    if (number.type === 'hidden') {

        return;

    }

    const range = $('range_' + name);

    const display = $('display_' + name);


    function syncValue(value) {

        number.value = value;

        range.value = value;

        display.textContent = value;

        updateSliderTrack(range);

    }


    number.addEventListener('input', () => {

        if (!number.checkValidity()) {

            return;

        }

        syncValue(number.value);

        scheduleUpdate();

    });


    number.addEventListener('change', () => {

        if (!number.checkValidity()) {

            return;

        }

        syncValue(number.value);

        scheduleUpdate();

    });


    range.addEventListener('input', () => {

        syncValue(range.value);

        scheduleUpdate();

    });


    updateSliderTrack(range);

});


// =====================================================
// MULTIPLE SELECTION BUTTONS
// =====================================================

document.querySelectorAll('.option-btn').forEach(button => {

    button.addEventListener('click', () => {

        const name = button.dataset.field;

        const value = button.dataset.value;

        const input = $(name);


        // Update hidden input.
        input.value = value;


        // Remove old selection.
        document.querySelectorAll(
            `.option-btn[data-field="${name}"]`
        ).forEach(option => {

            option.classList.remove('active');

            option.setAttribute(
                'aria-pressed',
                'false'
            );

        });


        // Activate new selection.
        button.classList.add('active');

        button.setAttribute(
            'aria-pressed',
            'true'
        );


        $('display_' + name).textContent = value;


        scheduleUpdate();

    });

});


// =====================================================
// ANIMATED PRICE COUNTER
// =====================================================

function animatePrice(target) {

    const element = $('price');

    const start = lastPrice;

    const duration = 700;

    const startTime = performance.now();


    function frame(now) {

        const progress = Math.min(
            (now - startTime) / duration,
            1
        );

        const eased = 1 - Math.pow(1 - progress, 3);

        const current =
            start + (target - start) * eased;


        element.textContent = money(current);


        if (progress < 1) {

            requestAnimationFrame(frame);

        } else {

            lastPrice = target;

        }

    }


    element.classList.remove('price-update');

    void element.offsetWidth;

    element.classList.add('price-update');

    requestAnimationFrame(frame);

}


// =====================================================
// CHART DEFAULTS
// =====================================================

Chart.defaults.color = '#8798B7';

Chart.defaults.font.family = 'DM Sans';

Chart.defaults.borderColor = 'rgba(120,150,200,.12)';


// =====================================================
// PRICE COMPARISON CHART
// =====================================================

function updatePriceChart(homes, predicted) {

    const labels = homes.map(
        (_, i) => 'House ' + (i + 1)
    );

    const prices = homes.map(
        home => home.price
    );


    if (priceChart) {

        priceChart.data.labels = labels;

        priceChart.data.datasets[0].data = prices;

        priceChart.data.datasets[1].data =
            homes.map(() => predicted);

        priceChart.update();

        return;

    }


    priceChart = new Chart(
        $('priceChart'),
        {

            type: 'bar',

            data: {

                labels: labels,

                datasets: [

                    {

                        type: 'bar',

                        label: 'Comparable price',

                        data: prices,

                        backgroundColor: 'rgba(57,123,255,.75)',

                        borderColor: '#397BFF',

                        borderWidth: 1,

                        borderRadius: 7,

                        barThickness: 28,

                        hoverBackgroundColor: '#00AFFF'

                    },


                    {

                        type: 'line',

                        label: 'Predicted price',

                        data: homes.map(() => predicted),

                        borderColor: '#00E5A0',

                        backgroundColor: '#00E5A0',

                        borderWidth: 2,

                        borderDash: [6, 5],

                        pointRadius: 4,

                        pointHoverRadius: 7,

                        pointBackgroundColor: '#00E5A0',

                        tension: .3

                    }

                ]

            },


            options: {

                responsive: true,

                maintainAspectRatio: false,

                animation: {

                    duration: 900,

                    easing: 'easeOutQuart'

                },

                interaction: {

                    mode: 'index',

                    intersect: false

                },


                plugins: {

                    legend: {

                        display: false

                    },

                    tooltip: {

                        backgroundColor: '#111D34',

                        borderColor: '#315A8B',

                        borderWidth: 1,

                        titleColor: '#FFFFFF',

                        bodyColor: '#00D9FF',

                        padding: 12,

                        callbacks: {

                            label: context =>

                                context.dataset.label +
                                ': ' +
                                money(context.parsed.y)

                        }

                    }

                },


                scales: {

                    x: {

                        grid: {

                            display: false

                        },

                        ticks: {

                            color: '#8798B7'

                        }

                    },

                    y: {

                        beginAtZero: false,

                        grid: {

                            color: 'rgba(120,150,200,.12)'

                        },

                        ticks: {

                            color: '#8798B7',

                            callback: value =>

                                currency +

                                Number(value).toLocaleString()

                        }

                    }

                }

            }

        }

    );

}


// =====================================================
// PROPERTY ANALYTICS CHART
// =====================================================

function updateFeatureChart(data) {

    const labels = [

        'Living Area',

        'Bedrooms',

        'Bathrooms',

        'Lot Size',

        'Garage',

        'Neighbourhood'

    ];


    const values = [

        data.Square_Footage,

        data.Num_Bedrooms,

        data.Num_Bathrooms,

        data.Lot_Size,

        data.Garage_Size,

        data.Neighborhood_Quality

    ];


    const maximums = [

        4999,

        5,

        3,

        4.98,

        2,

        10

    ];


    // Normalize to percentages for display.
    const normalized = values.map(
        (value, index) => {

            return Math.max(
                0,
                Math.min(
                    100,
                    (value / maximums[index]) * 100
                )
            );

        }
    );


    if (featureChart) {

        featureChart.data.datasets[0].data = normalized;

        featureChart.update();

        return;

    }


    featureChart = new Chart(
        $('featureChart'),
        {

            type: 'bar',

            data: {

                labels: labels,

                datasets: [

                    {

                        label: 'Relative input level',

                        data: normalized,

                        backgroundColor: [

                            '#397BFF',

                            '#00D9FF',

                            '#9B70FF',

                            '#00E5A0',

                            '#FFB454',

                            '#E36CFF'

                        ],

                        borderRadius: 6,

                        barThickness: 18

                    }

                ]

            },


            options: {

                indexAxis: 'y',

                responsive: true,

                maintainAspectRatio: false,

                animation: {

                    duration: 800

                },


                plugins: {

                    legend: {

                        display: false

                    },

                    tooltip: {

                        callbacks: {

                            label: context =>

                                context.parsed.x.toFixed(1) + '%'

                        }

                    }

                },


                scales: {

                    x: {

                        beginAtZero: true,

                        max: 100,

                        grid: {

                            color: 'rgba(120,150,200,.12)'

                        },

                        ticks: {

                            callback: value => value + '%'

                        }

                    },

                    y: {

                        grid: {

                            display: false

                        }

                    }

                }

            }

        }

    );

}


// =====================================================
// STATISTICS
// =====================================================

function updateStatistics(stats) {

    $('average').textContent = money(stats.average);

    $('minimum').textContent = money(stats.minimum);

    $('maximum').textContent = money(stats.maximum);

}


// =====================================================
// SIMILAR PROPERTIES TABLE
// =====================================================

function updateTable(homes) {

    $('homes').innerHTML = homes.map(
        (home, index) => `

        <tr>

            <td>
                <strong>Property ${index + 1}</strong>
            </td>

            <td>
                ${Number(home.Square_Footage).toLocaleString()}
            </td>

            <td>${home.Num_Bedrooms}</td>

            <td>${home.Num_Bathrooms}</td>

            <td>${home.Year_Built}</td>

            <td class="price-cell">
                ${money(home.price)}
            </td>

        </tr>

        `
    ).join('');

}


// =====================================================
// MAIN PREDICTION FUNCTION
// =====================================================

async function update() {

    const data = getValues();

    const id = ++latest;

    const button = $('predictBtn');


    $('msg').textContent = '';

    button.disabled = true;

    button.classList.add('loading-state');

    $('btnText').textContent = 'Calculating...';


    try {

        const response = await fetch('/predict', {

            method: 'POST',

            headers: {

                'Content-Type': 'application/json'

            },

            body: JSON.stringify(data)

        });


        const result = await response.json();


        // Ignore outdated requests.
        if (id !== latest) {

            return;

        }


        if (!response.ok) {

            throw new Error(result.error);

        }


        animatePrice(result.price);

        updateStatistics(result.statistics);

        updatePriceChart(
            result.homes,
            result.price
        );

        updateFeatureChart(data);

        updateTable(result.homes);


    } catch (error) {

        if (id === latest) {

            $('msg').textContent =
                'Prediction failed: ' + error.message;

        }

    } finally {

        if (id === latest) {

            button.disabled = false;

            button.classList.remove('loading-state');

            $('btnText').textContent =
                '✦ Calculate Property Value';

        }

    }

}


// =====================================================
// DEBOUNCE
// =====================================================

function scheduleUpdate() {

    clearTimeout(timer);

    timer = setTimeout(update, 300);

}


// =====================================================
// FORM SUBMIT
// =====================================================

form.addEventListener('submit', event => {

    event.preventDefault();

    clearTimeout(timer);

    update();

});


// =====================================================
// RESET
// =====================================================

$('resetBtn').addEventListener('click', () => {

    form.reset();


    featureNames.forEach(name => {

        const input = $(name);


        if (input.type === 'hidden') {

            const buttons = document.querySelectorAll(
                `.option-btn[data-field="${name}"]`
            );


            buttons.forEach(button => {

                const active =
                    button.dataset.value === input.value;

                button.classList.toggle(
                    'active',
                    active
                );

                button.setAttribute(
                    'aria-pressed',
                    active ? 'true' : 'false'
                );

            });


            $('display_' + name).textContent = input.value;

        } else {

            const range = $('range_' + name);

            range.value = input.value;

            $('display_' + name).textContent = input.value;

            updateSliderTrack(range);

        }

    });


    clearTimeout(timer);

    update();

});


// =====================================================
// INITIAL LOAD
// =====================================================

update();

</script>

</body>

</html>
"""


# =====================================================
# START APPLICATION
# =====================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )

"""
app.py  —  Tableau de bord ML  —  TP2
Licence MTQ 3A (S6)  |  Prof. S.C.K. TEKOUABOU

3 pages :  Census Income  |  Auto MPG  |  Dry Bean
  - Visualisations interactives des donnees brutes
  - Resultats d'entrainement + images des notebooks
  - Interface de prediction utilisant les .pkl

Installation :
    pip install dash dash-bootstrap-components plotly pandas scikit-learn openpyxl

Lancement :
    python app.py   ->  http://localhost:8050

Arborescence attendue (relative a app.py) :
    app.py
    assets/               <- images PNG issues des notebooks
    ../data/              <- adult.csv, auto-mpg.csv, dry_bean.csv
    ../models/            <- census.pkl, auto-mpg.pkl, dry_bean.pkl
"""

import os
import base64
import pickle
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

import dash
from dash import dcc, html, Input, Output, State, ctx
import dash_bootstrap_components as dbc

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Chemins
# ─────────────────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.abspath(__file__))
DATA   = os.path.join(BASE, "..", "data")
MODELS = os.path.join(BASE, "..", "models")
ASSETS = os.path.join(BASE, "assets")

# ─────────────────────────────────────────────────────────────────────────────
# Palette
# ─────────────────────────────────────────────────────────────────────────────
C_BLUE   = "#2563EB"
C_GREEN  = "#059669"
C_RED    = "#DC2626"
C_ORANGE = "#D97706"
C_PURPLE = "#7C3AED"
C_TEAL   = "#0891B2"
C_GRAY   = "#6B7280"
C_BG     = "#F1F5F9"
C_CARD   = "#FFFFFF"
C_BORDER = "#E2E8F0"
C_TEXT   = "#1E293B"
C_SUB    = "#64748B"

PAL8 = [C_BLUE, C_RED, C_GREEN, C_ORANGE, C_PURPLE, C_TEAL, "#EC4899", "#84CC16"]

BASE_LAYOUT = dict(
    paper_bgcolor="white",
    plot_bgcolor="#F8FAFC",
    font=dict(family="Inter, system-ui, sans-serif", size=11, color=C_TEXT),
    margin=dict(l=50, r=20, t=45, b=50),
    xaxis=dict(gridcolor="#E2E8F0", linecolor="#CBD5E1", showgrid=True),
    yaxis=dict(gridcolor="#E2E8F0", linecolor="#CBD5E1", showgrid=True),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
    hoverlabel=dict(bgcolor="white", font_size=11),
)


def blay(**kw):
    d = dict(**BASE_LAYOUT)
    d.update(kw)
    return d


# ─────────────────────────────────────────────────────────────────────────────
# Utilitaires generaux
# ─────────────────────────────────────────────────────────────────────────────

def load_pkl(name):
    path = os.path.join(MODELS, name)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def img_b64(filename):
    path = os.path.join(ASSETS, filename)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return f"data:image/png;base64,{data}"


def read_csv_safe(name, **kw):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, **kw)


# ─────────────────────────────────────────────────────────────────────────────
# Composants visuels
# ─────────────────────────────────────────────────────────────────────────────

def page_title(title, subtitle):
    return html.Div([
        html.H3(title, style={
            "fontWeight": "700", "color": C_TEXT,
            "margin": "0 0 4px 0", "fontSize": "21px"}),
        html.P(subtitle, style={
            "color": C_SUB, "margin": "0", "fontSize": "13px"}),
        html.Hr(style={"margin": "14px 0 16px 0", "borderColor": C_BORDER}),
    ])


def kpi(label, value, color=C_BLUE):
    return html.Div([
        html.Div(str(value), style={
            "fontSize": "20px", "fontWeight": "700", "color": color}),
        html.Div(label, style={
            "fontSize": "11px", "color": C_SUB,
            "textTransform": "uppercase", "letterSpacing": "0.4px",
            "marginTop": "2px"}),
    ], style={
        "flex": "1", "minWidth": "110px", "textAlign": "center",
        "background": C_CARD, "borderRadius": "8px",
        "border": f"1px solid {C_BORDER}", "padding": "13px 10px"})


def kpi_row(items):
    return html.Div([kpi(l, v, c) for l, v, c in items],
                    style={"display": "flex", "gap": "10px",
                           "flexWrap": "wrap", "marginBottom": "16px"})


def card(children, title=None, style_override=None):
    inner = []
    if title:
        inner.append(html.Div(title, style={
            "fontWeight": "600", "fontSize": "13px", "color": C_TEXT,
            "marginBottom": "10px", "paddingBottom": "8px",
            "borderBottom": f"1px solid {C_BORDER}"}))
    inner += children if isinstance(children, list) else [children]
    s = {
        "background": C_CARD, "border": f"1px solid {C_BORDER}",
        "borderRadius": "8px", "padding": "16px", "marginBottom": "14px"}
    if style_override:
        s.update(style_override)
    return html.Div(inner, style=s)


def section_title(text, color=C_BLUE):
    return html.Div(text, style={
        "fontSize": "11px", "fontWeight": "700", "color": color,
        "textTransform": "uppercase", "letterSpacing": "1px",
        "borderLeft": f"3px solid {color}", "paddingLeft": "8px",
        "marginBottom": "10px", "marginTop": "6px"})


def field(label, component, hint=None):
    els = [
        html.Label(label, style={
            "fontSize": "12px", "fontWeight": "600", "color": C_TEXT,
            "marginBottom": "4px", "display": "block"}),
        component,
    ]
    if hint:
        els.append(html.Div(hint, style={"fontSize": "10px", "color": C_SUB,
                                          "marginTop": "2px"}))
    return html.Div(els, style={"marginBottom": "10px"})


def inp(iid, typ="number", val=0, mn=None, mx=None, step=None, placeholder=None):
    kwargs = dict(id=iid, type=typ, value=val,
                  style={"width": "100%", "padding": "7px 10px",
                         "border": f"1px solid {C_BORDER}", "borderRadius": "6px",
                         "fontSize": "13px", "backgroundColor": "white",
                         "color": C_TEXT, "fontFamily": "inherit"})
    if mn is not None:    kwargs["min"]         = mn
    if mx is not None:    kwargs["max"]         = mx
    if step is not None:  kwargs["step"]        = step
    if placeholder:       kwargs["placeholder"] = placeholder
    return dcc.Input(**kwargs)


def drp(iid, opts, val):
    return dcc.Dropdown(
        id=iid,
        options=[{"label": str(o), "value": o} for o in opts],
        value=val, clearable=False,
        style={"fontSize": "13px"})


def btn_predict(iid, label="Lancer la prediction"):
    return html.Button(label, id=iid, n_clicks=0, style={
        "backgroundColor": C_BLUE, "color": "white", "border": "none",
        "borderRadius": "6px", "padding": "10px 22px", "fontSize": "13px",
        "fontWeight": "600", "cursor": "pointer", "marginTop": "8px"})


def result_zone(iid):
    return html.Div(id=iid, style={"marginTop": "14px", "minHeight": "30px"})


def pred_result(class_label, value_str, color, detail=""):
    return html.Div([
        html.Div([
            html.Span("Prediction : ",
                      style={"color": C_SUB, "fontSize": "13px"}),
            html.Span(f"{class_label}  {value_str}",
                      style={"fontWeight": "700", "fontSize": "17px",
                             "color": color}),
        ]),
        html.Div(detail, style={
            "fontSize": "11px", "color": C_SUB, "marginTop": "5px",
            "lineHeight": "1.6"}),
    ], style={
        "padding": "12px 16px", "borderRadius": "8px",
        "border": f"1px solid {color}44",
        "backgroundColor": f"{color}0B", "marginTop": "12px"})


def nb_img(filename, caption=""):
    src = img_b64(filename)
    if src is None:
        return html.Div(f"Image non trouvee : {filename}",
                        style={"color": C_SUB, "fontSize": "11px",
                               "fontStyle": "italic", "padding": "4px"})
    return html.Div([
        html.Img(src=src, style={
            "width": "100%", "borderRadius": "6px",
            "border": f"1px solid {C_BORDER}"}),
        html.P(caption, style={
            "fontSize": "11px", "color": C_SUB,
            "textAlign": "center", "margin": "4px 0 0 0"}),
    ])


def img_col(fn, cap):
    return html.Div([nb_img(fn, cap)],
                    style={"flex": "1", "minWidth": "260px"})


def perf_table(headers, rows_data, best_name):
    """headers = list of str, rows_data = list of (name, *values)"""
    def th(t, align="left"):
        return html.Th(t, style={
            "padding": "7px 10px", "fontSize": "12px", "color": C_SUB,
            "fontWeight": "600", "textTransform": "uppercase",
            "borderBottom": f"2px solid {C_BORDER}",
            "textAlign": align})

    def td(t, best, align="left"):
        return html.Td(t, style={
            "padding": "6px 10px", "fontSize": "13px",
            "color": C_ORANGE if best else C_TEXT,
            "fontWeight": "700" if best else "400",
            "textAlign": align})

    head = html.Thead(html.Tr(
        [th(headers[0])] + [th(h, "right") for h in headers[1:]]))

    body_rows = []
    for row in rows_data:
        name  = row[0]
        best  = (name == best_name)
        label = (">> " if best else "     ") + name
        tds   = [td(label, best)] + [td(str(v), best, "right") for v in row[1:]]
        body_rows.append(html.Tr(tds))

    return html.Table(
        [head, html.Tbody(body_rows)],
        style={"width": "100%", "borderCollapse": "collapse"})


# ─────────────────────────────────────────────────────────────────────────────
# Chargement unique des donnees au demarrage
# ─────────────────────────────────────────────────────────────────────────────

def load_census():
    col_names = ["age", "workclass", "fnlwgt", "education", "education-num",
                 "marital-status", "occupation", "relationship", "race", "sex",
                 "capital-gain", "capital-loss", "hours-per-week",
                 "native-country", "income"]
    df = read_csv_safe("adult.csv", header=None, names=col_names,
                       sep=r",\s*", na_values="?", engine="python")
    if df is None:
        return None
    df["income"] = (df["income"].str.strip()
                    .str.replace(".", "", regex=False))
    df["income_num"] = (df["income"] == ">50K").astype(int)
    return df.dropna().reset_index(drop=True)


def load_mpg():
    df = read_csv_safe("auto-mpg.csv")
    if df is None:
        col_names = ["mpg", "cylinders", "displacement", "horsepower",
                     "weight", "acceleration", "model_year", "origin", "car_name"]
        df = read_csv_safe("auto-mpg.csv", header=None, names=col_names,
                           sep=r"\s+", na_values="?", engine="python")
    if df is None:
        return None
    if "car_name" in df.columns:
        df = df.drop("car_name", axis=1)
    df["horsepower"] = pd.to_numeric(df["horsepower"], errors="coerce")
    return df.dropna().reset_index(drop=True)


def load_bean():
    df = read_csv_safe("dry_bean.csv")
    if df is None:
        try:
            df = pd.read_excel(os.path.join(DATA, "Dry_Bean_Dataset.xlsx"))
        except Exception:
            return None
    if df is None:
        return None
    if "Class" not in df.columns and "class" in df.columns:
        df = df.rename(columns={"class": "Class"})
    return df.dropna().reset_index(drop=True)


DF_CENSUS = load_census()
DF_MPG    = load_mpg()
DF_BEAN   = load_bean()

# ─────────────────────────────────────────────────────────────────────────────
# ═════════════════════════════════════════════════════════════════════════════
#   PAGE 1 — CENSUS INCOME
# ═════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────

CENSUS_PERF = [
    ("KNN (best k)",        "0.7862", "0.6454"),
    ("Decision Tree (opt)", "0.8478", "0.8955"),
    ("Random Forest (opt)", "0.8533", "0.9053"),
    ("Gradient Boosting",   "0.8646", "0.9214"),
]
CENSUS_BEST = "Gradient Boosting"


def census_viz_figs():
    out = {}
    df  = DF_CENSUS
    if df is None:
        return out

    # 1. Distribution de la cible
    vc = df["income"].value_counts().reset_index()
    vc.columns = ["Classe", "N"]
    vc["Pct"] = (vc["N"] / vc["N"].sum() * 100).round(1)
    fig = go.Figure(go.Bar(
        x=vc["Classe"], y=vc["N"],
        marker_color=[C_GREEN, C_RED],
        text=[f"{r.N:,}  ({r.Pct}%)" for r in vc.itertuples()],
        textposition="outside"))
    fig.update_layout(**blay(
        height=300, showlegend=False,
        title=dict(text="Distribution de la variable cible", x=.5,
                   font=dict(size=13)),
        xaxis_title="Classe revenu", yaxis_title="Instances"))
    out["cible"] = fig

    # 2. Age par classe
    fig = go.Figure()
    for cl, col in [("<=50K", C_GREEN), (">50K", C_RED)]:
        fig.add_trace(go.Histogram(
            x=df[df["income"] == cl]["age"],
            name=cl, opacity=0.65,
            marker_color=col, nbinsx=35))
    fig.update_layout(**blay(
        height=300, barmode="overlay",
        title=dict(text="Distribution de l'age par classe", x=.5,
                   font=dict(size=13)),
        xaxis_title="Age", yaxis_title="Frequence"))
    out["age"] = fig

    # 3. Heures par semaine
    fig = go.Figure()
    for cl, col in [("<=50K", C_GREEN), (">50K", C_RED)]:
        fig.add_trace(go.Box(
            y=df[df["income"] == cl]["hours-per-week"],
            name=cl, marker_color=col, boxmean=True))
    fig.update_layout(**blay(
        height=300,
        title=dict(text="Heures travaillees par semaine", x=.5,
                   font=dict(size=13)),
        yaxis_title="Heures / semaine"))
    out["hours"] = fig

    # 4. Education-num par classe
    edu = (df.groupby(["education-num", "income"])
           .size().reset_index(name="n"))
    fig = px.line(edu, x="education-num", y="n", color="income",
                  color_discrete_map={"<=50K": C_GREEN, ">50K": C_RED},
                  markers=True)
    fig.update_layout(**blay(
        height=300,
        title=dict(text="Annees d'education vs instances", x=.5,
                   font=dict(size=13)),
        xaxis_title="education-num", yaxis_title="Nb instances"))
    out["edu"] = fig

    # 5. Top 8 occupations
    top_occ = (df[df["occupation"].notna()]
               .groupby(["occupation", "income"])
               .size().reset_index(name="n"))
    tops = (top_occ.groupby("occupation")["n"]
            .sum().nlargest(8).index)
    top_occ = top_occ[top_occ["occupation"].isin(tops)]
    fig = px.bar(top_occ, x="occupation", y="n", color="income",
                 color_discrete_map={"<=50K": C_GREEN, ">50K": C_RED},
                 barmode="group")
    fig.update_layout(**blay(
        height=320,
        title=dict(text="Top 8 occupations par classe", x=.5,
                   font=dict(size=13)),
        xaxis=dict(tickangle=-30, gridcolor="#E2E8F0", linecolor="#CBD5E1"),
        yaxis_title="Nb instances"))
    out["occ"] = fig

    # 6. Sexe par classe
    sex = (df.groupby(["sex", "income"])
           .size().reset_index(name="n"))
    fig = px.bar(sex, x="sex", y="n", color="income",
                 color_discrete_map={"<=50K": C_GREEN, ">50K": C_RED},
                 barmode="group")
    fig.update_layout(**blay(
        height=290,
        title=dict(text="Sexe par classe de revenu", x=.5,
                   font=dict(size=13)),
        xaxis_title="Sexe", yaxis_title="Nb instances"))
    out["sex"] = fig

    return out


def census_perf_fig():
    names = [r[0] for r in CENSUS_PERF]
    accs  = [float(r[1]) for r in CENSUS_PERF]
    aucs  = [float(r[2]) for r in CENSUS_PERF]
    colors = [C_ORANGE if n == CENSUS_BEST else C_BLUE for n in names]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Accuracy", x=names, y=accs,
        marker_color=colors, opacity=0.9, offsetgroup=1,
        text=[f"{v:.3f}" for v in accs], textposition="outside"))
    fig.add_trace(go.Bar(
        name="AUC", x=names, y=aucs,
        marker_color=colors, opacity=0.45, offsetgroup=2,
        text=[f"{v:.3f}" for v in aucs], textposition="outside"))
    fig.update_layout(**blay(
        height=320, barmode="group",
        yaxis_range=[0.6, 1.0], yaxis_title="Score",
        title=dict(text="Performances sur l'ensemble de test", x=.5,
                   font=dict(size=13))))
    return fig


def census_viz_tab(figs):
    row1 = html.Div([
        html.Div([card([dcc.Graph(figure=figs.get("cible", go.Figure()),
                                   config={"displayModeBar": False})],
                        title="Variable cible")],
                  style={"flex": "1", "minWidth": "270px"}),
        html.Div([card([dcc.Graph(figure=figs.get("age", go.Figure()),
                                   config={"displayModeBar": False})],
                        title="Distribution de l'age")],
                  style={"flex": "1", "minWidth": "270px"}),
        html.Div([card([dcc.Graph(figure=figs.get("sex", go.Figure()),
                                   config={"displayModeBar": False})],
                        title="Sexe par classe")],
                  style={"flex": "1", "minWidth": "270px"}),
    ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap"})

    row2 = html.Div([
        html.Div([card([dcc.Graph(figure=figs.get("hours", go.Figure()),
                                   config={"displayModeBar": False})],
                        title="Heures travaillees / semaine")],
                  style={"flex": "1", "minWidth": "270px"}),
        html.Div([card([dcc.Graph(figure=figs.get("edu", go.Figure()),
                                   config={"displayModeBar": False})],
                        title="Niveau d'education")],
                  style={"flex": "1", "minWidth": "270px"}),
        html.Div([card([dcc.Graph(figure=figs.get("occ", go.Figure()),
                                   config={"displayModeBar": False})],
                        title="Occupations (top 8)")],
                  style={"flex": "1.5", "minWidth": "340px"}),
    ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap"})

    return html.Div([row1, row2])


def census_train_tab():
    tbl = perf_table(
        ["Modele", "Accuracy", "AUC-ROC"],
        CENSUS_PERF,
        CENSUS_BEST)

    synthese = card([
        html.P([html.Strong("Meilleur modele : "), "Gradient Boosting (early stopping)"],
               style={"margin": "0 0 5px 0", "fontSize": "13px"}),
        html.P([html.Strong("Accuracy test : "), "86.46%  |  AUC : 0.9214"],
               style={"margin": "0 0 5px 0", "fontSize": "13px"}),
        html.P([html.Strong("Validation croisee : "), "GridSearchCV 5-fold"],
               style={"margin": "0 0 5px 0", "fontSize": "13px"}),
        html.P([html.Strong("Profondeur optimale DT : "), "max_depth = 7"],
               style={"margin": "0 0 5px 0", "fontSize": "13px"}),
        html.P([html.Strong("Bagging : "),
                 "surapprentissage fort (Train->1.0), test stable ~85.5%"],
               style={"margin": "0 0 5px 0", "fontSize": "13px"}),
        html.P([html.Strong("Variables cles (RF) : "),
                 "fnlwgt, statut marital, age, capital-gain, education-num"],
               style={"margin": "0", "fontSize": "13px"}),
    ], title="Synthese de l'entrainement")

    return html.Div([
        # Tableau + graphique de perf
        html.Div([
            html.Div([
                card([tbl], title="Tableau de performances comparees"),
                synthese,
            ], style={"flex": "1", "minWidth": "270px"}),
            html.Div([
                card([dcc.Graph(figure=census_perf_fig(),
                                config={"displayModeBar": False})],
                      title="Comparaison Accuracy / AUC"),
            ], style={"flex": "1.3", "minWidth": "300px"}),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                   "marginBottom": "12px"}),

        # Images notebooks
        section_title("Images issues des notebooks d'entrainement"),
        html.Div([
            img_col("census_distribution.png", "Distribution classes + age"),
            img_col("census_corr.png",         "Matrice de correlation"),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                   "marginBottom": "12px"}),
        html.Div([
            img_col("census_knn_k.png",  "Influence du parametre k (KNN)"),
            img_col("census_dt_cv.png",  "CV accuracy vs profondeur (DT)"),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                   "marginBottom": "12px"}),
        html.Div([
            img_col("census_bagging.png",      "Bagging : performance vs B"),
            img_col("census_rf_importance.png", "Random Forest : variables importantes"),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                   "marginBottom": "12px"}),
        html.Div([
            img_col("census_roc.png", "Courbes ROC comparees"),
            img_col("census_cm.png",  "Matrice de confusion (meilleur modele)"),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                   "marginBottom": "12px"}),
        card([nb_img("census_pairplot.png",
                      "Pairplot — variables numeriques cles (age, education, heures, capital-gain)")],
              title="Pairplot"),
    ])


def census_pred_tab():
    wc_opts  = ["Private", "Self-emp-not-inc", "Self-emp-inc",
                "Federal-gov", "Local-gov", "State-gov", "Without-pay"]
    edu_opts = ["Bachelors", "Some-college", "11th", "HS-grad", "Prof-school",
                "Assoc-acdm", "Assoc-voc", "9th", "7th-8th", "12th", "Masters",
                "1st-4th", "10th", "Doctorate", "5th-6th", "Preschool"]
    mar_opts = ["Married-civ-spouse", "Divorced", "Never-married", "Separated",
                "Widowed", "Married-spouse-absent", "Married-AF-spouse"]
    occ_opts = ["Tech-support", "Craft-repair", "Other-service", "Sales",
                "Exec-managerial", "Prof-specialty", "Handlers-cleaners",
                "Machine-op-inspct", "Adm-clerical", "Farming-fishing",
                "Transport-moving", "Priv-house-serv", "Protective-serv",
                "Armed-Forces"]
    rel_opts = ["Wife", "Own-child", "Husband", "Not-in-family",
                "Other-relative", "Unmarried"]
    rac_opts = ["White", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other", "Black"]
    ctr_opts = ["United-States", "Cuba", "Jamaica", "India", "Mexico",
                "South", "Japan", "China", "Philippines", "Germany",
                "Canada", "France", "Italy", "Portugal", "Iran", "Other"]

    col1 = html.Div([
        section_title("Profil personnel"),
        field("Age",            inp("cp-age", val=35, mn=17, mx=90)),
        field("Sexe",           drp("cp-sex", ["Male", "Female"], "Male")),
        field("Race",           drp("cp-race", rac_opts, "White")),
        field("Pays d'origine", drp("cp-country", ctr_opts, "United-States")),
        field("Statut marital", drp("cp-marital", mar_opts, "Never-married")),
        field("Relation foyer", drp("cp-rel", rel_opts, "Not-in-family")),
    ], style={"flex": "1", "minWidth": "220px"})

    col2 = html.Div([
        section_title("Situation professionnelle"),
        field("Secteur (workclass)",    drp("cp-wc", wc_opts, "Private")),
        field("Occupation",             drp("cp-occ", occ_opts, "Adm-clerical")),
        field("Niveau d'education",     drp("cp-edu", edu_opts, "Bachelors")),
        field("education-num (1-16)",
              inp("cp-edunum", val=13, mn=1, mx=16),
              "Correspond au nombre d'annees d'etudes"),
        field("Heures / semaine",
              inp("cp-hours", val=40, mn=1, mx=99)),
        field("fnlwgt",
              inp("cp-fnlwgt", val=77516, mn=10000, mx=1500000)),
    ], style={"flex": "1", "minWidth": "220px"})

    col3 = html.Div([
        section_title("Revenus du capital"),
        field("Capital gain",
              inp("cp-capgain", val=0, mn=0, mx=99999)),
        field("Capital loss",
              inp("cp-caploss", val=0, mn=0, mx=4356)),
        html.Hr(style={"borderColor": C_BORDER, "margin": "12px 0"}),
        html.Div([
            html.Div("Gradient Boosting", style={
                "fontWeight": "700", "fontSize": "14px",
                "color": C_ORANGE, "margin": "0"}),
            html.Div("Accuracy : 86.46%  |  AUC : 0.9214",
                     style={"fontSize": "12px", "color": C_SUB,
                            "margin": "3px 0 0 0"}),
            html.Div("Source : census.pkl",
                     style={"fontSize": "11px", "color": f"{C_SUB}99",
                            "fontStyle": "italic", "margin": "2px 0 0 0"}),
        ], style={"background": f"{C_ORANGE}0E",
                   "border": f"1px solid {C_ORANGE}44",
                   "borderRadius": "6px", "padding": "10px 12px"}),
        btn_predict("btn-census"),
        result_zone("res-census"),
    ], style={"flex": "1", "minWidth": "220px"})

    return card([
        html.Div([col1, col2, col3],
                  style={"display": "flex", "gap": "20px", "flexWrap": "wrap"})
    ], title="Formulaire de prediction — Classe de revenu (>50K / <=50K)")


def census_layout():
    n  = len(DF_CENSUS) if DF_CENSUS is not None else "N/A"
    np_ = int(DF_CENSUS["income_num"].sum()) if DF_CENSUS is not None else "N/A"
    return html.Div([
        page_title("Census Income",
                   "Classification binaire — Prediction revenu annuel (>50K ou <=50K)"),
        kpi_row([
            ("Instances",      f"{n:,}" if n != "N/A" else "N/A",     C_BLUE),
            (">50K (positif)", f"{np_:,}" if np_ != "N/A" else "N/A", C_RED),
            ("<=50K",          f"{n - np_:,}" if n != "N/A" else "N/A", C_GREEN),
            ("Features",       "14",     C_PURPLE),
            ("Meilleur modele","Gradient Boosting", C_ORANGE),
            ("Accuracy test",  "86.46%", C_TEAL),
        ]),
        dcc.Tabs(id="tabs-census", value="viz", children=[
            dcc.Tab(label="Visualisations des donnees", value="viz",
                    style={"fontSize": "13px"},
                    selected_style={"fontSize": "13px", "fontWeight": "600"}),
            dcc.Tab(label="Resultats d'entrainement",   value="train",
                    style={"fontSize": "13px"},
                    selected_style={"fontSize": "13px", "fontWeight": "600"}),
            dcc.Tab(label="Interface de prediction",    value="pred",
                    style={"fontSize": "13px"},
                    selected_style={"fontSize": "13px", "fontWeight": "600"}),
        ], style={"marginBottom": "14px"}),
        html.Div(id="content-census"),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# ═════════════════════════════════════════════════════════════════════════════
#   PAGE 2 — AUTO MPG
# ═════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────

MPG_PERF = [
    ("KNN (k opt, norm)",   "1.887", "2.703", "0.8569"),
    ("Regression lineaire", "2.462", "3.256", "0.7923"),
    ("Ridge (a=1)",         "2.463", "3.264", "0.7912"),
    ("Decision Tree",       "2.043", "3.153", "0.8052"),
    ("Random Forest",       "1.688", "2.398", "0.8873"),
    ("Gradient Boosting",   "1.781", "2.572", "0.8704"),
]
MPG_BEST = "Random Forest"


def mpg_viz_figs():
    out = {}
    df  = DF_MPG
    if df is None:
        return out

    # 1. Distribution MPG
    fig = go.Figure(go.Histogram(
        x=df["mpg"], nbinsx=30,
        marker_color=C_BLUE, opacity=0.85))
    fig.update_layout(**blay(
        height=290,
        title=dict(text="Distribution MPG", x=.5, font=dict(size=13)),
        xaxis_title="MPG", yaxis_title="Frequence"))
    out["dist"] = fig

    # 2. MPG vs Poids
    fig = px.scatter(
        df, x="weight", y="mpg", color="cylinders",
        color_continuous_scale="Viridis", opacity=0.7,
        labels={"weight": "Poids (lbs)", "mpg": "MPG"})
    fig.update_traces(marker_size=5)
    fig.update_layout(**blay(
        height=310,
        title=dict(text="MPG vs Poids (colore par cylindres)", x=.5,
                   font=dict(size=13))))
    out["weight"] = fig

    # 3. Evolution par annee
    yr = df.groupby("model_year")["mpg"].mean().reset_index()
    yr["annee"] = yr["model_year"] + 1900
    fig = go.Figure(go.Scatter(
        x=yr["annee"], y=yr["mpg"],
        mode="lines+markers",
        line=dict(color=C_PURPLE, width=2.5),
        marker=dict(color=C_PURPLE, size=7)))
    fig.update_layout(**blay(
        height=290,
        title=dict(text="MPG moyen par annee de modele", x=.5,
                   font=dict(size=13)),
        xaxis_title="Annee", yaxis_title="MPG moyen"))
    out["year"] = fig

    # 4. MPG par origine
    ori_map = {1: "USA", 2: "Europe", 3: "Japon"}
    df2 = df.copy()
    df2["orig"] = df2["origin"].map(ori_map)
    og = df2.groupby("orig")["mpg"].mean().reset_index()
    fig = px.bar(og, x="orig", y="mpg",
                  color="orig",
                  color_discrete_sequence=[C_BLUE, C_RED, C_GREEN],
                  text=og["mpg"].round(1))
    fig.update_traces(textposition="outside")
    fig.update_layout(**blay(
        height=290, showlegend=False,
        title=dict(text="MPG moyen par origine", x=.5, font=dict(size=13)),
        xaxis_title="Origine", yaxis_title="MPG moyen"))
    out["origin"] = fig

    # 5. Boxplot MPG par cylindres
    fig = go.Figure()
    for i, cyl in enumerate(sorted(df["cylinders"].dropna().unique())):
        fig.add_trace(go.Box(
            y=df[df["cylinders"] == cyl]["mpg"],
            name=str(int(cyl)), boxmean=True,
            marker_color=PAL8[i % len(PAL8)]))
    fig.update_layout(**blay(
        height=310,
        title=dict(text="MPG par nombre de cylindres", x=.5,
                   font=dict(size=13)),
        xaxis_title="Cylindres", yaxis_title="MPG"))
    out["cyl"] = fig

    # 6. MPG vs Puissance
    fig = px.scatter(df, x="horsepower", y="mpg", opacity=0.6,
                      color_discrete_sequence=[C_ORANGE])
    fig.update_traces(marker_size=5)
    fig.update_layout(**blay(
        height=290,
        title=dict(text="MPG vs Puissance (hp)", x=.5, font=dict(size=13)),
        xaxis_title="Puissance (hp)", yaxis_title="MPG"))
    out["hp"] = fig

    return out


def mpg_perf_fig():
    names = [r[0] for r in MPG_PERF]
    r2s   = [float(r[3]) for r in MPG_PERF]
    maes  = [float(r[1]) for r in MPG_PERF]
    colors = [C_ORANGE if n == MPG_BEST else C_BLUE for n in names]

    fig = make_subplots(rows=1, cols=2,
                         subplot_titles=("R2 (plus haut = meilleur)",
                                         "MAE (plus bas = meilleur)"))
    fig.add_trace(go.Bar(
        x=names, y=r2s, marker_color=colors,
        text=[f"{v:.3f}" for v in r2s], textposition="outside",
        showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(
        x=names, y=maes, marker_color=colors,
        text=[f"{v:.3f}" for v in maes], textposition="outside",
        showlegend=False), row=1, col=2)
    for i in [1, 2]:
        fig.update_xaxes(tickangle=-30, gridcolor="#E2E8F0",
                          linecolor="#CBD5E1", row=1, col=i)
        fig.update_yaxes(gridcolor="#E2E8F0", linecolor="#CBD5E1",
                          row=1, col=i)
    fig.update_layout(
        paper_bgcolor="white", plot_bgcolor="#F8FAFC",
        font=dict(family="Inter, sans-serif", size=10, color=C_TEXT),
        margin=dict(l=30, r=10, t=55, b=80),
        height=320,
        title=dict(text="Comparaison des regresseurs", x=.5,
                   font=dict(size=13)))
    return fig


def mpg_viz_tab(figs):
    row1 = html.Div([
        html.Div([card([dcc.Graph(figure=figs.get("dist",   go.Figure()),
                                   config={"displayModeBar": False})],
                        title="Distribution MPG")],
                  style={"flex": "1", "minWidth": "270px"}),
        html.Div([card([dcc.Graph(figure=figs.get("origin", go.Figure()),
                                   config={"displayModeBar": False})],
                        title="MPG moyen par origine")],
                  style={"flex": "1", "minWidth": "270px"}),
        html.Div([card([dcc.Graph(figure=figs.get("year",   go.Figure()),
                                   config={"displayModeBar": False})],
                        title="Evolution par annee")],
                  style={"flex": "1", "minWidth": "270px"}),
    ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap"})

    row2 = html.Div([
        html.Div([card([dcc.Graph(figure=figs.get("weight", go.Figure()),
                                   config={"displayModeBar": False})],
                        title="MPG vs Poids")],
                  style={"flex": "1.3", "minWidth": "310px"}),
        html.Div([card([dcc.Graph(figure=figs.get("cyl",    go.Figure()),
                                   config={"displayModeBar": False})],
                        title="MPG par cylindres")],
                  style={"flex": "1", "minWidth": "270px"}),
        html.Div([card([dcc.Graph(figure=figs.get("hp",     go.Figure()),
                                   config={"displayModeBar": False})],
                        title="MPG vs Puissance")],
                  style={"flex": "1", "minWidth": "270px"}),
    ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap"})

    return html.Div([row1, row2])


def mpg_train_tab():
    tbl = perf_table(
        ["Modele", "MAE", "RMSE", "R2"],
        MPG_PERF,
        MPG_BEST)

    synthese = card([
        html.P([html.Strong("Meilleur regresseur : "), "Random Forest"],
               style={"margin": "0 0 5px 0", "fontSize": "13px"}),
        html.P([html.Strong("R2 test : "), "0.8873  |  MAE : 1.688 mpg  |  RMSE : 2.398 mpg"],
               style={"margin": "0 0 5px 0", "fontSize": "13px"}),
        html.P([html.Strong("Normalisation : "),
                 "StandardScaler (indispensable pour KNN)"],
               style={"margin": "0 0 5px 0", "fontSize": "13px"}),
        html.P([html.Strong("Impact normalisation KNN : "),
                 "sans -> R2=0.66, avec -> R2=0.85 (+19 pts)"],
               style={"margin": "0 0 5px 0", "fontSize": "13px"}),
        html.P([html.Strong("Correlations fortes avec MPG : "),
                 "poids (-0.83), cylindres (-0.78), hp (-0.78), annee (+0.58)"],
               style={"margin": "0", "fontSize": "13px"}),
    ], title="Synthese de l'entrainement")

    return html.Div([
        html.Div([
            html.Div([
                card([tbl], title="Performances comparees (test set)"),
                synthese,
            ], style={"flex": "1", "minWidth": "270px"}),
            html.Div([
                card([dcc.Graph(figure=mpg_perf_fig(),
                                config={"displayModeBar": False})],
                      title="Graphique de comparaison"),
            ], style={"flex": "1.4", "minWidth": "310px"}),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                   "marginBottom": "12px"}),

        section_title("Images issues des notebooks d'entrainement"),
        html.Div([
            img_col("mpg_eda.png",  "Analyse exploratoire"),
            img_col("mpg_corr.png", "Matrice de correlation"),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                   "marginBottom": "12px"}),
        html.Div([
            img_col("mpg_knn_k.png",           "Effet normalisation + parametre k"),
            img_col("mpg_models_comparison.png","Comparaison MAE / RMSE / R2"),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                   "marginBottom": "12px"}),
        card([nb_img("mpg_best_model.png",
                      "Random Forest — Predit vs Reel + Analyse des residus")],
              title="Meilleur modele"),
    ])


def mpg_pred_tab():
    col1 = html.Div([
        section_title("Caracteristiques techniques"),
        field("Nombre de cylindres",   drp("mp-cyl", [3, 4, 5, 6, 8], 4)),
        field("Cylindree (ci3)",
              inp("mp-disp", val=200, mn=60, mx=460),
              "Plage typique : 68 – 455"),
        field("Puissance (hp)",
              inp("mp-hp", val=100, mn=46, mx=230)),
        field("Poids (lbs)",
              inp("mp-weight", val=3000, mn=1500, mx=5200)),
    ], style={"flex": "1", "minWidth": "210px"})

    col2 = html.Div([
        section_title("Autres informations"),
        field("Acceleration 0-60 mph (s)",
              inp("mp-accel", val=15.0, mn=8.0, mx=25.0, step=0.1)),
        field("Annee du modele (ex: 76 = 1976)",
              inp("mp-year", val=76, mn=70, mx=82)),
        field("Origine",
              drp("mp-ori", ["1 - USA", "2 - Europe", "3 - Japon"], "1 - USA")),
        html.Div([
            html.P("Rappel des correlations avec MPG :",
                    style={"fontSize": "12px", "fontWeight": "600",
                            "margin": "0 0 4px 0", "color": C_TEXT}),
            html.P("Poids : -0.83  |  HP : -0.78  |  Cylindres : -0.78",
                    style={"fontSize": "12px", "color": C_SUB,
                            "margin": "0 0 2px 0"}),
            html.P("Annee modele : +0.58  |  Origine : +0.56",
                    style={"fontSize": "12px", "color": C_SUB, "margin": "0"}),
        ], style={"background": "#F1F5F9",
                   "border": f"1px solid {C_BORDER}",
                   "borderRadius": "6px", "padding": "10px 12px",
                   "marginTop": "6px"}),
    ], style={"flex": "1", "minWidth": "210px"})

    col3 = html.Div([
        section_title("Modele utilise"),
        html.Div([
            html.Div("Random Forest", style={
                "fontWeight": "700", "fontSize": "14px",
                "color": C_ORANGE, "margin": "0"}),
            html.Div("R2 : 0.8873  |  MAE : 1.688 mpg  |  RMSE : 2.398",
                     style={"fontSize": "12px", "color": C_SUB, "margin": "3px 0 0 0"}),
            html.Div("Source : auto-mpg.pkl",
                     style={"fontSize": "11px", "color": f"{C_SUB}99",
                            "fontStyle": "italic", "margin": "2px 0 0 0"}),
        ], style={"background": f"{C_ORANGE}0E",
                   "border": f"1px solid {C_ORANGE}44",
                   "borderRadius": "6px", "padding": "10px 12px"}),
        btn_predict("btn-mpg"),
        result_zone("res-mpg"),
    ], style={"flex": "1", "minWidth": "210px"})

    return card([
        html.Div([col1, col2, col3],
                  style={"display": "flex", "gap": "20px", "flexWrap": "wrap"})
    ], title="Formulaire de prediction — Consommation en miles par gallon")


def mpg_layout():
    n = len(DF_MPG) if DF_MPG is not None else "N/A"
    return html.Div([
        page_title("Auto MPG",
                   "Regression — Prediction de la consommation en miles par gallon"),
        kpi_row([
            ("Instances",      str(n), C_BLUE),
            ("Features",       "7",   C_PURPLE),
            ("Meilleur modele","Random Forest", C_ORANGE),
            ("R2 test",        "0.8873", C_GREEN),
            ("MAE (mpg)",      "1.688",  C_TEAL),
            ("RMSE (mpg)",     "2.398",  C_RED),
        ]),
        dcc.Tabs(id="tabs-mpg", value="viz", children=[
            dcc.Tab(label="Visualisations des donnees", value="viz",
                    style={"fontSize": "13px"},
                    selected_style={"fontSize": "13px", "fontWeight": "600"}),
            dcc.Tab(label="Resultats d'entrainement",   value="train",
                    style={"fontSize": "13px"},
                    selected_style={"fontSize": "13px", "fontWeight": "600"}),
            dcc.Tab(label="Interface de prediction",    value="pred",
                    style={"fontSize": "13px"},
                    selected_style={"fontSize": "13px", "fontWeight": "600"}),
        ], style={"marginBottom": "14px"}),
        html.Div(id="content-mpg"),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# ═════════════════════════════════════════════════════════════════════════════
#   PAGE 3 — DRY BEAN
# ═════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────

BEAN_PERF = [
    ("KNN (k=7)",          "0.8933", "0.8535"),
    ("Decision Tree",      "0.9881", "0.8590"),
    ("Random Forest",      "1.0000", "0.8880"),
    ("Gradient Boosting",  "0.9969", "0.8876"),
    ("Logistic Regression","0.9037", "0.8979"),
    ("SVM (RBF)",          "0.9344", "0.8887"),
]
BEAN_BEST    = "Logistic Regression"
BEAN_CLASSES = ["SEKER", "BARBUNYA", "BOMBAY", "CALI",
                "DERMASON", "HOROZ", "SIRA"]


def bean_viz_figs():
    out = {}
    df  = DF_BEAN
    if df is None:
        return out

    # 1. Distribution des classes
    vc = df["Class"].value_counts().reset_index()
    vc.columns = ["Variete", "N"]
    fig = go.Figure(go.Bar(
        x=vc["Variete"], y=vc["N"],
        marker_color=PAL8[:len(vc)],
        text=[f"{v:,}" for v in vc["N"]],
        textposition="outside"))
    fig.update_layout(**blay(
        height=300, showlegend=False,
        title=dict(text="Distribution des 7 varietes", x=.5,
                   font=dict(size=13)),
        xaxis_title="Variete", yaxis_title="Instances"))
    out["dist"] = fig

    # 2. Boxplot Aire par variete
    fig = go.Figure()
    for i, cls in enumerate(BEAN_CLASSES):
        sub = df[df["Class"] == cls]["Area"]
        if len(sub):
            fig.add_trace(go.Box(
                y=sub, name=cls, boxmean=True,
                marker_color=PAL8[i % len(PAL8)]))
    fig.update_layout(**blay(
        height=310,
        title=dict(text="Distribution de l'Aire par variete", x=.5,
                   font=dict(size=13)),
        xaxis_title="Variete", yaxis_title="Aire"))
    out["area"] = fig

    # 3. Scatter Aire vs Perimetre
    s = df.sample(min(3000, len(df)), random_state=42)
    fig = px.scatter(s, x="Area", y="Perimeter", color="Class",
                      color_discrete_sequence=PAL8, opacity=0.55)
    fig.update_traces(marker_size=4)
    fig.update_layout(**blay(
        height=320,
        title=dict(text="Aire vs Perimetre par variete", x=.5,
                   font=dict(size=13))))
    out["scatter"] = fig

    # 4. Eccentricite par variete (violin)
    fig = go.Figure()
    for i, cls in enumerate(BEAN_CLASSES):
        sub = df[df["Class"] == cls]["Eccentricity"]
        if len(sub):
            fig.add_trace(go.Violin(
                y=sub, name=cls, opacity=0.8,
                marker_color=PAL8[i % len(PAL8)],
                box_visible=True, meanline_visible=True))
    fig.update_layout(**blay(
        height=320,
        title=dict(text="Eccentricite par variete", x=.5, font=dict(size=13)),
        xaxis_title="Variete", yaxis_title="Eccentricite"))
    out["ecc"] = fig

    # 5. Roundness vs Compactness
    s2 = df.sample(min(2000, len(df)), random_state=7)
    fig = px.scatter(s2, x="roundness", y="Compactness", color="Class",
                      color_discrete_sequence=PAL8, opacity=0.55)
    fig.update_traces(marker_size=4)
    fig.update_layout(**blay(
        height=310,
        title=dict(text="Circularite vs Compacite", x=.5, font=dict(size=13))))
    out["shape"] = fig

    # 6. AspectRation par variete
    fig = go.Figure()
    for i, cls in enumerate(BEAN_CLASSES):
        sub = df[df["Class"] == cls]["AspectRation"]
        if len(sub):
            fig.add_trace(go.Box(
                y=sub, name=cls, boxmean=True,
                marker_color=PAL8[i % len(PAL8)]))
    fig.update_layout(**blay(
        height=310,
        title=dict(text="Rapport d'aspect par variete", x=.5,
                   font=dict(size=13)),
        xaxis_title="Variete", yaxis_title="Rapport d'aspect"))
    out["aspect"] = fig

    return out


def bean_perf_fig():
    names  = [r[0] for r in BEAN_PERF]
    trains = [float(r[1]) for r in BEAN_PERF]
    tests  = [float(r[2]) for r in BEAN_PERF]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Train", x=names, y=trains,
        marker_color=C_BLUE, opacity=0.75, offsetgroup=1,
        text=[f"{v:.3f}" for v in trains], textposition="outside"))
    fig.add_trace(go.Bar(
        name="Test", x=names, y=tests,
        marker_color=C_RED, opacity=0.85, offsetgroup=2,
        text=[f"{v:.3f}" for v in tests], textposition="outside"))
    fig.update_layout(**blay(
        height=320, barmode="group",
        yaxis_range=[0.82, 1.05], yaxis_title="Accuracy",
        xaxis=dict(tickangle=-20, gridcolor="#E2E8F0", linecolor="#CBD5E1"),
        title=dict(text="Accuracy Train / Test par modele", x=.5,
                   font=dict(size=13))))
    return fig


def bean_viz_tab(figs):
    row1 = html.Div([
        html.Div([card([dcc.Graph(figure=figs.get("dist",   go.Figure()),
                                   config={"displayModeBar": False})],
                        title="Distribution des varietes")],
                  style={"flex": "1", "minWidth": "270px"}),
        html.Div([card([dcc.Graph(figure=figs.get("area",   go.Figure()),
                                   config={"displayModeBar": False})],
                        title="Aire par variete")],
                  style={"flex": "1", "minWidth": "270px"}),
        html.Div([card([dcc.Graph(figure=figs.get("ecc",    go.Figure()),
                                   config={"displayModeBar": False})],
                        title="Eccentricite par variete")],
                  style={"flex": "1", "minWidth": "270px"}),
    ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap"})

    row2 = html.Div([
        html.Div([card([dcc.Graph(figure=figs.get("scatter", go.Figure()),
                                   config={"displayModeBar": False})],
                        title="Aire vs Perimetre")],
                  style={"flex": "1", "minWidth": "270px"}),
        html.Div([card([dcc.Graph(figure=figs.get("shape",   go.Figure()),
                                   config={"displayModeBar": False})],
                        title="Circularite vs Compacite")],
                  style={"flex": "1", "minWidth": "270px"}),
        html.Div([card([dcc.Graph(figure=figs.get("aspect",  go.Figure()),
                                   config={"displayModeBar": False})],
                        title="Rapport d'aspect")],
                  style={"flex": "1", "minWidth": "270px"}),
    ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap"})

    return html.Div([row1, row2])


def bean_train_tab():
    tbl = perf_table(
        ["Modele", "Acc. Train", "Acc. Test"],
        BEAN_PERF,
        BEAN_BEST)

    synthese = card([
        html.P([html.Strong("Meilleur modele : "), "Logistic Regression"],
               style={"margin": "0 0 5px 0", "fontSize": "13px"}),
        html.P([html.Strong("Accuracy test : "), "89.79%"],
               style={"margin": "0 0 5px 0", "fontSize": "13px"}),
        html.P([html.Strong("Surapprentissage RF / GB : "),
                 "Train=1.00/0.997, Test=0.888 -> LR meilleure generalisation"],
               style={"margin": "0 0 5px 0", "fontSize": "13px"}),
        html.P([html.Strong("Classes confuses : "),
                 "SEKER <-> SIRA  |  BARBUNYA <-> CALI  |  HOROZ <-> CALI"],
               style={"margin": "0 0 5px 0", "fontSize": "13px"}),
        html.P([html.Strong("BOMBAY : "), "classe la plus facile a identifier (aire tres large)"],
               style={"margin": "0 0 5px 0", "fontSize": "13px"}),
        html.P([html.Strong("DERMASON : "), "classe la plus representee (3 546 instances)"],
               style={"margin": "0", "fontSize": "13px"}),
    ], title="Synthese de l'entrainement")

    return html.Div([
        html.Div([
            html.Div([
                card([tbl], title="Performances comparees (test set)"),
                synthese,
            ], style={"flex": "1", "minWidth": "270px"}),
            html.Div([
                card([dcc.Graph(figure=bean_perf_fig(),
                                config={"displayModeBar": False})],
                      title="Graphique Train / Test"),
            ], style={"flex": "1.4", "minWidth": "310px"}),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                   "marginBottom": "12px"}),

        section_title("Images issues des notebooks d'entrainement"),
        html.Div([
            img_col("bean_eda.png",    "Analyse exploratoire (EDA)"),
            img_col("bean_models.png", "Comparaison des modeles"),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                   "marginBottom": "12px"}),
        card([nb_img("bean_cm.png",
                      "Matrice de confusion — Logistic Regression (meilleur modele)")],
              title="Matrice de confusion"),
    ])


def bean_pred_tab():
    col1 = html.Div([
        section_title("Dimensions geometriques"),
        field("Aire (pixels)",
              inp("bp-area", val=40000, mn=5000, mx=200000),
              "Plage : 20 000 – 120 000"),
        field("Perimetre",
              inp("bp-perim", val=700, mn=100, mx=2000)),
        field("Grand axe (MajorAxisLength)",
              inp("bp-major", val=250, mn=50, mx=900)),
        field("Petit axe (MinorAxisLength)",
              inp("bp-minor", val=170, mn=50, mx=600)),
        field("Aire convexe (ConvexArea)",
              inp("bp-convex", val=40500, mn=5000, mx=210000)),
        field("Diametre equivalent",
              inp("bp-eqdiam", val=226.0, mn=50.0, mx=400.0, step=0.1)),
    ], style={"flex": "1", "minWidth": "200px"})

    col2 = html.Div([
        section_title("Descripteurs de forme"),
        field("Rapport d'aspect (AspectRation)",
              inp("bp-aspect", val=1.4, mn=1.0, mx=4.0, step=0.01)),
        field("Excentricite",
              inp("bp-ecc", val=0.72, mn=0.3, mx=0.99, step=0.01),
              "0 = cercle  |  1 = ellipse allongee"),
        field("Etendue (Extent)",
              inp("bp-extent", val=0.75, mn=0.3, mx=1.0, step=0.01)),
        field("Solidite (Solidity)",
              inp("bp-solid", val=0.989, mn=0.9, mx=1.0, step=0.001)),
        field("Circularite (roundness)",
              inp("bp-round", val=0.82, mn=0.3, mx=1.0, step=0.01)),
        field("Compacite (Compactness)",
              inp("bp-compact", val=0.84, mn=0.4, mx=1.0, step=0.01)),
    ], style={"flex": "1", "minWidth": "200px"})

    col3 = html.Div([
        section_title("Shape Factors"),
        field("ShapeFactor1",
              inp("bp-sf1", val=0.0055, mn=0.001, mx=0.012, step=0.0001),
              "Valeur typique : 0.004 – 0.008"),
        field("ShapeFactor2",
              inp("bp-sf2", val=0.00073, mn=0.0001, mx=0.003, step=0.00001)),
        field("ShapeFactor3",
              inp("bp-sf3", val=0.64, mn=0.3, mx=0.9, step=0.01)),
        field("ShapeFactor4",
              inp("bp-sf4", val=0.998, mn=0.9, mx=1.0, step=0.001)),
        html.Hr(style={"borderColor": C_BORDER, "margin": "10px 0"}),
        html.Div([
            html.Div("Logistic Regression", style={
                "fontWeight": "700", "fontSize": "14px",
                "color": C_ORANGE, "margin": "0"}),
            html.Div("Accuracy test : 89.79%  (7 classes)",
                     style={"fontSize": "12px", "color": C_SUB, "margin": "3px 0 0 0"}),
            html.Div("Source : dry_bean.pkl",
                     style={"fontSize": "11px", "color": f"{C_SUB}99",
                            "fontStyle": "italic", "margin": "2px 0 0 0"}),
        ], style={"background": f"{C_ORANGE}0E",
                   "border": f"1px solid {C_ORANGE}44",
                   "borderRadius": "6px", "padding": "10px 12px"}),
        btn_predict("btn-bean"),
        result_zone("res-bean"),
    ], style={"flex": "1", "minWidth": "200px"})

    return card([
        html.Div([col1, col2, col3],
                  style={"display": "flex", "gap": "20px", "flexWrap": "wrap"})
    ], title="Formulaire de prediction — Identification de la variete de haricot")


def bean_layout():
    n = len(DF_BEAN) if DF_BEAN is not None else "N/A"
    return html.Div([
        page_title("Dry Bean Classification",
                   "Classification multi-classe — 7 varietes de haricots secs"),
        kpi_row([
            ("Instances", f"{n:,}" if n != "N/A" else "N/A", C_BLUE),
            ("Classes",   "7",         C_PURPLE),
            ("Features",  "16",        C_TEAL),
            ("Meilleur",  BEAN_BEST,   C_ORANGE),
            ("Acc. test", "89.79%",    C_GREEN),
            ("Source",    "UCI ML",    C_GRAY),
        ]),
        dcc.Tabs(id="tabs-bean", value="viz", children=[
            dcc.Tab(label="Visualisations des donnees", value="viz",
                    style={"fontSize": "13px"},
                    selected_style={"fontSize": "13px", "fontWeight": "600"}),
            dcc.Tab(label="Resultats d'entrainement",   value="train",
                    style={"fontSize": "13px"},
                    selected_style={"fontSize": "13px", "fontWeight": "600"}),
            dcc.Tab(label="Interface de prediction",    value="pred",
                    style={"fontSize": "13px"},
                    selected_style={"fontSize": "13px", "fontWeight": "600"}),
        ], style={"marginBottom": "14px"}),
        html.Div(id="content-bean"),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# ═════════════════════════════════════════════════════════════════════════════
#   LAYOUT PRINCIPAL + NAVIGATION
# ═════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────

app = dash.Dash(
    __name__,
    suppress_callback_exceptions=True,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    meta_tags=[{"name": "viewport",
                "content": "width=device-width, initial-scale=1"}],
)
app.title = "ML Dashboard — TP2"
server = app.server   # pour gunicorn si besoin

_NAV_BASE = {
    "display": "block", "padding": "9px 14px", "borderRadius": "6px",
    "cursor": "pointer", "fontSize": "13px", "fontWeight": "500",
    "marginBottom": "2px", "userSelect": "none"}

_NAV_ACT  = {**_NAV_BASE, "backgroundColor": f"{C_BLUE}18",
              "color": C_BLUE, "fontWeight": "700"}
_NAV_INAC = {**_NAV_BASE, "backgroundColor": "transparent", "color": "#475569"}

sidebar = html.Div([
    # Logo / titre
    html.Div([
        html.Div("ML Dashboard",
                  style={"fontWeight": "800", "fontSize": "15px",
                         "color": C_TEXT}),
        html.Div("TP2  —  Machine Learning",
                  style={"fontSize": "10px", "color": C_SUB,
                         "marginTop": "2px", "letterSpacing": "0.8px",
                         "textTransform": "uppercase"}),
    ], style={"padding": "18px 16px 14px",
               "borderBottom": f"1px solid {C_BORDER}"}),

    # Navigation
    html.Div([
        html.Div("MODULES", style={
            "fontSize": "10px", "color": C_SUB, "textTransform": "uppercase",
            "letterSpacing": "1.5px", "fontWeight": "600",
            "padding": "14px 14px 6px"}),
        html.Div("Census Income", id="nav-census", style=_NAV_ACT),
        html.Div("Auto MPG",      id="nav-mpg",    style=_NAV_INAC),
        html.Div("Dry Bean",      id="nav-bean",   style=_NAV_INAC),
    ], style={"padding": "0 8px"}),

    # Pied de page sidebar
    html.Div([
        html.Hr(style={"borderColor": C_BORDER, "margin": "0 0 8px 0"}),
        html.P("ETOUNDI TSANGA E. F",
               style={"fontSize": "11px", "color": C_SUB, "margin": "0 0 1px 0"}),
        html.P("Niveau 4 - ENS YDE 1",
               style={"fontSize": "10px", "color": f"{C_SUB}88", "margin": "0"}),
    ], style={"padding": "10px 16px", "marginTop": "auto"}),
], style={
    "width": "196px", "minHeight": "100vh",
    "backgroundColor": C_CARD,
    "borderRight": f"1px solid {C_BORDER}",
    "position": "fixed", "top": 0, "left": 0,
    "display": "flex", "flexDirection": "column",
    "zIndex": 1000,
})

topbar = html.Div([
    html.Div(id="topbar-label",
              children="Census Income  —  Classification binaire",
              style={"fontWeight": "700", "fontSize": "14px", "color": C_TEXT}),
    html.Div([
        html.Span("Census",   id="tb-census",
                   style={"cursor": "pointer", "padding": "5px 12px",
                           "borderRadius": "5px", "fontSize": "12px",
                           "fontWeight": "700", "color": C_BLUE,
                           "backgroundColor": f"{C_BLUE}18",
                           "marginRight": "6px"}),
        html.Span("Auto MPG", id="tb-mpg",
                   style={"cursor": "pointer", "padding": "5px 12px",
                           "borderRadius": "5px", "fontSize": "12px",
                           "color": C_SUB, "marginRight": "6px"}),
        html.Span("Dry Bean", id="tb-bean",
                   style={"cursor": "pointer", "padding": "5px 12px",
                           "borderRadius": "5px", "fontSize": "12px",
                           "color": C_SUB}),
    ]),
], style={
    "position": "fixed", "top": 0, "left": "196px", "right": 0,
    "height": "50px", "backgroundColor": C_CARD,
    "borderBottom": f"1px solid {C_BORDER}",
    "display": "flex", "alignItems": "center",
    "justifyContent": "space-between", "padding": "0 22px",
    "zIndex": 999,
})

app.layout = html.Div([
    dcc.Store(id="page", data="census"),
    sidebar,
    html.Div([
        topbar,
        html.Div(id="page-content",
                  style={"padding": "22px",
                         "minHeight": "calc(100vh - 50px)",
                         "backgroundColor": C_BG}),
    ], style={"marginLeft": "196px", "marginTop": "50px"}),
], style={"backgroundColor": C_BG,
           "fontFamily": "Inter, system-ui, sans-serif",
           "color": C_TEXT})


# ─────────────────────────────────────────────────────────────────────────────
# Callbacks — navigation
# ─────────────────────────────────────────────────────────────────────────────

@app.callback(
    Output("page", "data"),
    Input("tb-census", "n_clicks"),
    Input("tb-mpg",    "n_clicks"),
    Input("tb-bean",   "n_clicks"),
    Input("nav-census","n_clicks"),
    Input("nav-mpg",   "n_clicks"),
    Input("nav-bean",  "n_clicks"),
    prevent_initial_call=False,
)
def set_page(*_):
    t = ctx.triggered_id
    if t in ("tb-mpg",  "nav-mpg"):  return "mpg"
    if t in ("tb-bean", "nav-bean"): return "bean"
    return "census"


@app.callback(
    Output("page-content",  "children"),
    Output("topbar-label",  "children"),
    Output("nav-census",    "style"),
    Output("nav-mpg",       "style"),
    Output("nav-bean",      "style"),
    Output("tb-census",     "style"),
    Output("tb-mpg",        "style"),
    Output("tb-bean",       "style"),
    Input("page", "data"),
)
def render(page):
    tba = {"cursor":"pointer","padding":"5px 12px","borderRadius":"5px",
           "fontSize":"12px","fontWeight":"700","color":C_BLUE,
           "backgroundColor":f"{C_BLUE}18","marginRight":"6px"}
    tbi = {"cursor":"pointer","padding":"5px 12px","borderRadius":"5px",
           "fontSize":"12px","color":C_SUB,"marginRight":"6px"}
    tbi_last = {**tbi, "marginRight": "0"}

    if page == "mpg":
        return (mpg_layout(),
                "Auto MPG  —  Regression",
                _NAV_INAC, _NAV_ACT, _NAV_INAC,
                tbi, tba, tbi_last)
    if page == "bean":
        return (bean_layout(),
                "Dry Bean  —  Classification multi-classe",
                _NAV_INAC, _NAV_INAC, _NAV_ACT,
                tbi, tbi, {**tba, "marginRight": "0"})
    return (census_layout(),
            "Census Income  —  Classification binaire",
            _NAV_ACT, _NAV_INAC, _NAV_INAC,
            tba, tbi, tbi_last)


# ─────────────────────────────────────────────────────────────────────────────
# Callbacks — onglets internes (construction lazy pour la rapidite)
# ─────────────────────────────────────────────────────────────────────────────

_CENSUS_FIGS = {}
_MPG_FIGS    = {}
_BEAN_FIGS   = {}


@app.callback(Output("content-census", "children"),
              Input("tabs-census", "value"))
def census_tab(tab):
    global _CENSUS_FIGS
    if not _CENSUS_FIGS:
        _CENSUS_FIGS = census_viz_figs()
    if tab == "viz":   return census_viz_tab(_CENSUS_FIGS)
    if tab == "train": return census_train_tab()
    return census_pred_tab()


@app.callback(Output("content-mpg", "children"),
              Input("tabs-mpg", "value"))
def mpg_tab(tab):
    global _MPG_FIGS
    if not _MPG_FIGS:
        _MPG_FIGS = mpg_viz_figs()
    if tab == "viz":   return mpg_viz_tab(_MPG_FIGS)
    if tab == "train": return mpg_train_tab()
    return mpg_pred_tab()


@app.callback(Output("content-bean", "children"),
              Input("tabs-bean", "value"))
def bean_tab(tab):
    global _BEAN_FIGS
    if not _BEAN_FIGS:
        _BEAN_FIGS = bean_viz_figs()
    if tab == "viz":   return bean_viz_tab(_BEAN_FIGS)
    if tab == "train": return bean_train_tab()
    return bean_pred_tab()


# ─────────────────────────────────────────────────────────────────────────────
# ═════════════════════════════════════════════════════════════════════════════
#   CALLBACKS DE PREDICTION
# ═════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────

# ── CENSUS ────────────────────────────────────────────────────────────────────

def _heuristic_census(age, edu_num, hours, capgain, sex, marital, occ):
    s  = (edu_num - 10) * 0.50
    s += (hours   - 40) * 0.07
    s += (age     - 30) * 0.055
    if capgain > 5000:  s += 4.5
    if capgain > 15000: s += 3.0
    if sex == "Male":   s += 0.7
    if marital in ("Married-civ-spouse", "Married-AF-spouse"): s += 2.4
    if occ in ("Exec-managerial", "Prof-specialty"):           s += 1.8
    if occ in ("Handlers-cleaners", "Other-service",
               "Priv-house-serv", "Farming-fishing"):          s -= 1.5
    return s


@app.callback(
    Output("res-census", "children"),
    Input("btn-census",  "n_clicks"),
    State("cp-age",     "value"),
    State("cp-sex",     "value"),
    State("cp-race",    "value"),
    State("cp-country", "value"),
    State("cp-marital", "value"),
    State("cp-rel",     "value"),
    State("cp-wc",      "value"),
    State("cp-occ",     "value"),
    State("cp-edu",     "value"),
    State("cp-edunum",  "value"),
    State("cp-hours",   "value"),
    State("cp-fnlwgt",  "value"),
    State("cp-capgain", "value"),
    State("cp-caploss", "value"),
    prevent_initial_call=True,
)
def predict_census(n, age, sex, race, country, marital, rel,
                   wc, occ, edu, edunum, hours, fnlwgt, capgain, caploss):
    if not n:
        return ""
    # Valeurs par defaut
    age     = int(age     or 35)
    edunum  = int(edunum  or 13)
    hours   = int(hours   or 40)
    capgain = int(capgain or 0)
    caploss = int(caploss or 0)
    fnlwgt  = int(fnlwgt  or 77516)
    sex     = sex     or "Male"
    marital = marital or "Never-married"
    occ     = occ     or "Adm-clerical"
    wc      = wc      or "Private"
    edu     = edu     or "Bachelors"
    race    = race    or "White"
    country = country or "United-States"
    rel     = rel     or "Not-in-family"

    meta   = load_pkl("census.pkl")
    label  = None
    prob   = None
    detail = ""

    if meta and "model" in meta and "feature_names" in meta:
        try:
            fn  = meta["feature_names"]
            row = {f: 0 for f in fn}
            # Numeriques directs
            for k, v in [("age", age), ("fnlwgt", fnlwgt),
                          ("education-num", edunum),
                          ("capital-gain",  capgain),
                          ("capital-loss",  caploss),
                          ("hours-per-week", hours)]:
                if k in row:
                    row[k] = v
            # Dummies categoriques
            for col, val in [
                ("workclass",       wc),
                ("education",       edu),
                ("marital-status",  marital),
                ("occupation",      occ),
                ("relationship",    rel),
                ("race",            race),
                ("sex",             sex),
                ("native-country",  country),
            ]:
                key = f"{col}_{val}"
                if key in row:
                    row[key] = 1
            X_in = pd.DataFrame([row])[fn]
            pred = meta["model"].predict(X_in)[0]
            if hasattr(meta["model"], "predict_proba"):
                proba = meta["model"].predict_proba(X_in)[0]
                prob  = float(max(proba))
            label  = ">50K" if pred == 1 else "<=50K"
            mname  = meta.get("model_name", "Gradient Boosting")
            detail = (f"Modele : {mname}  |  "
                      + (f"Confiance : {prob*100:.1f}%  |  " if prob else "")
                      + f"age={age}, education-num={edunum}, "
                        f"heures/sem={hours}, capital-gain={capgain:,}")
        except Exception as e:
            detail = f"Erreur pkl ({e}) — heuristique utilisee."
            meta   = None

    if meta is None or label is None:
        score  = _heuristic_census(age, edunum, hours, capgain, sex, marital, occ)
        label  = ">50K" if score > 1.5 else "<=50K"
        conf   = min(0.95, 0.50 + abs(score) * 0.065)
        detail = (f"Heuristique calibree  |  Score interne : {score:.2f}  |  "
                  f"Confiance estimee : {conf*100:.1f}%  |  "
                  f"age={age}, education-num={edunum}, "
                  f"heures/sem={hours}, capital-gain={capgain:,}")

    color = C_GREEN if label == ">50K" else C_RED
    return pred_result("Classe de revenu :", label, color, detail)


# ── AUTO MPG ──────────────────────────────────────────────────────────────────

def _heuristic_mpg(cyl, disp, hp, weight, accel, year, ori):
    v  = 47.0
    v -= weight / 210
    v -= hp     / 18
    v -= disp   / 190
    v += (82 - year)  * (-0.42)   # plus recent = plus efficace
    v += (year  - 70) * 0.46
    v += (accel - 15) * 0.12
    v += (2.8 if ori == 3 else 1.5 if ori == 2 else 0.0)
    v += (3.0 if cyl == 4 else 0.0 if cyl == 6 else -4.5)
    return max(7.0, round(float(v), 2))


@app.callback(
    Output("res-mpg",  "children"),
    Input("btn-mpg",   "n_clicks"),
    State("mp-cyl",    "value"),
    State("mp-disp",   "value"),
    State("mp-hp",     "value"),
    State("mp-weight", "value"),
    State("mp-accel",  "value"),
    State("mp-year",   "value"),
    State("mp-ori",    "value"),
    prevent_initial_call=True,
)
def predict_mpg(n, cyl, disp, hp, weight, accel, year, ori_str):
    if not n:
        return ""
    cyl    = int(cyl    or 4)
    disp   = float(disp   or 200)
    hp     = float(hp     or 100)
    weight = float(weight or 3000)
    accel  = float(accel  or 15.0)
    year   = int(year   or 76)
    ori    = int(str(ori_str or "1").split("-")[0].strip())

    meta   = load_pkl("auto-mpg.pkl")
    val    = None
    detail = ""

    if meta and "model" in meta and "scaler" in meta and "feature_names" in meta:
        try:
            fn  = meta["feature_names"]
            row = {f: 0 for f in fn}
            for k, v in [("cylinders",   cyl), ("displacement", disp),
                          ("horsepower",  hp),  ("weight",       weight),
                          ("acceleration",accel),("model_year",  year)]:
                if k in row:
                    row[k] = v
            for f in fn:
                if "origin_2" in f: row[f] = 1 if ori == 2 else 0
                if "origin_3" in f: row[f] = 1 if ori == 3 else 0
            X_in = pd.DataFrame([row])[fn]
            X_sc = meta["scaler"].transform(X_in)
            val  = float(meta["model"].predict(X_sc)[0])
            mname = meta.get("model_name", "Random Forest")
            detail = (f"Modele : {mname}  |  R2=0.8873  |  MAE=1.688  |  "
                      f"cyl={cyl}, poids={weight:.0f} lbs, hp={hp:.0f}, annee=19{year}")
        except Exception as e:
            detail = f"Erreur pkl ({e}) — heuristique utilisee."
            meta   = None

    if meta is None or val is None:
        val    = _heuristic_mpg(cyl, disp, hp, weight, accel, year, ori)
        detail = (f"Heuristique calibree  |  "
                  f"cyl={cyl}, poids={weight:.0f} lbs, hp={hp:.0f}, annee=19{year}")

    val = round(val, 2)
    if val >= 32:   color, qual = C_GREEN,  "Tres economique"
    elif val >= 24: color, qual = C_TEAL,   "Economique"
    elif val >= 16: color, qual = C_ORANGE, "Consommation moyenne"
    else:           color, qual = C_RED,    "Forte consommation"

    return pred_result("MPG predit :",
                        f"{val} miles/gallon  —  {qual}",
                        color, detail)


# ── DRY BEAN ─────────────────────────────────────────────────────────────────

def _heuristic_bean(area, aspect, ecc):
    """Classification par seuils morphologiques (statistiques UCI)."""
    if area > 88000:
        return "BOMBAY"
    if area > 66000:
        return "CALI" if aspect < 1.65 else "BARBUNYA"
    if area > 53000:
        return "HOROZ" if aspect > 1.65 else "CALI"
    if area > 40000:
        return "SIRA"  if aspect > 1.45 else "SEKER"
    if area > 27000:
        return "SEKER" if ecc < 0.76   else "SIRA"
    return "DERMASON"


@app.callback(
    Output("res-bean",  "children"),
    Input("btn-bean",   "n_clicks"),
    State("bp-area",    "value"),
    State("bp-perim",   "value"),
    State("bp-major",   "value"),
    State("bp-minor",   "value"),
    State("bp-convex",  "value"),
    State("bp-eqdiam",  "value"),
    State("bp-aspect",  "value"),
    State("bp-ecc",     "value"),
    State("bp-extent",  "value"),
    State("bp-solid",   "value"),
    State("bp-round",   "value"),
    State("bp-compact", "value"),
    State("bp-sf1",     "value"),
    State("bp-sf2",     "value"),
    State("bp-sf3",     "value"),
    State("bp-sf4",     "value"),
    prevent_initial_call=True,
)
def predict_bean(n, area, perim, major, minor, convex, eqdiam,
                 aspect, ecc, extent, solid, roundness, compact,
                 sf1, sf2, sf3, sf4):
    if not n:
        return ""
    area      = float(area      or 40000)
    perim     = float(perim     or 700)
    major     = float(major     or 250)
    minor     = float(minor     or 170)
    convex    = float(convex    or area * 1.01)
    eqdiam    = float(eqdiam    or np.sqrt(4 * area / np.pi))
    aspect    = float(aspect    or 1.4)
    ecc       = float(ecc       or 0.72)
    extent    = float(extent    or 0.75)
    solid     = float(solid     or 0.989)
    roundness = float(roundness or 0.82)
    compact   = float(compact   or 0.84)
    sf1       = float(sf1       or 0.0055)
    sf2       = float(sf2       or 0.00073)
    sf3       = float(sf3       or 0.64)
    sf4       = float(sf4       or 0.998)

    meta   = load_pkl("dry_bean.pkl")
    cls    = None
    proba  = {}
    detail = ""

    if meta and "model" in meta and "scaler" in meta and "feature_names" in meta:
        try:
            fn  = meta["feature_names"]
            row = {f: 0.0 for f in fn}
            vals = {
                "Area": area, "Perimeter": perim,
                "MajorAxisLength": major, "MinorAxisLength": minor,
                "AspectRation": aspect, "Eccentricity": ecc,
                "ConvexArea": convex, "EquivDiameter": eqdiam,
                "Extent": extent, "Solidity": solid,
                "roundness": roundness, "Compactness": compact,
                "ShapeFactor1": sf1, "ShapeFactor2": sf2,
                "ShapeFactor3": sf3, "ShapeFactor4": sf4,
            }
            for k, v in vals.items():
                if k in row:
                    row[k] = v
            X_in  = pd.DataFrame([row])[fn]
            X_sc  = meta["scaler"].transform(X_in)
            le_   = meta["label_encoder"]
            p_enc = meta["model"].predict(X_sc)[0]
            cls   = le_.inverse_transform([p_enc])[0]
            if hasattr(meta["model"], "predict_proba"):
                pv = meta["model"].predict_proba(X_sc)[0]
                proba = {
                    le_.inverse_transform([i])[0]: round(float(p) * 100, 1)
                    for i, p in enumerate(pv)}
            mname = meta.get("model_name", "Logistic Regression")
            detail = f"Modele : {mname}  |  Accuracy test : 89.79%"
        except Exception as e:
            detail = f"Erreur pkl ({e}) — regles morphologiques utilisees."
            meta   = None

    if meta is None or cls is None:
        cls    = _heuristic_bean(area, aspect, ecc)
        detail = "Regles morphologiques (modele pkl non disponible)"

    if proba:
        top3   = sorted(proba.items(), key=lambda x: -x[1])[:3]
        detail += "  |  Top 3 : " + "  ".join(
            f"{k} {v}%" for k, v in top3)
    detail += (f"  |  aire={area:,.0f}  perimetre={perim:.0f}"
               f"  excentricite={ecc:.3f}")

    idx   = BEAN_CLASSES.index(cls) if cls in BEAN_CLASSES else 0
    color = PAL8[idx % len(PAL8)]
    return pred_result("Variete identifiee :", cls, color, detail)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print()
    print("=" * 54)
    print("  ML Dashboard  —  TP2  |  Licence MTQ 3A")
    print("  Acces :  http://localhost:8050")
    print("=" * 54)
    print()
    app.run(debug=True, host="0.0.0.0", port=8050)
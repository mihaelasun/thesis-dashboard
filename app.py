import os
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc

BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, "master.csv"), parse_dates=[0], index_col=0)

anomaly_dates = [
    "2018-11-11","2021-01-10","2021-10-03","2021-10-10",
    "2021-10-17","2021-10-31","2021-11-07","2021-11-14",
    "2022-01-16","2022-01-23","2022-01-30","2022-02-13",
    "2022-06-12","2022-12-25","2023-01-01","2023-12-03"
]

model_results = pd.DataFrame({
    "Model":  ["ARIMA (baseline)", "XGBoost", "LSTM"],
    "MAPE":   [257.43, 27.64, 44.07],
    "RMSE":   [2473, 275, 647],
    "R2":     [None, 0.930, 0.614],
})

PHASE_OPTIONS = [
    {"label": "All periods", "value": "all"},
    {"label": "Pre-COVID",   "value": "pre_covid"},
    {"label": "Acute phase", "value": "acute_covid"},
    {"label": "Surge phase", "value": "surge_phase"},
    {"label": "Recovery",    "value": "recovery"},
]

METRIC_OPTIONS = [
    {"label": "Average BDI",   "value": "mean"},
    {"label": "Maximum BDI",   "value": "max"},
    {"label": "Minimum BDI",   "value": "min"},
    {"label": "Std deviation", "value": "std"},
]

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY],
                suppress_callback_exceptions=True)

filter_bar = dbc.Row([
    dbc.Col([
        html.Label("Phase filter", className="fw-bold small text-muted"),
        dcc.Dropdown(id="phase-filter", options=PHASE_OPTIONS,
                     value="all", clearable=False)
    ], width=3),
    dbc.Col([
        html.Label("KPI metric", className="fw-bold small text-muted"),
        dcc.Dropdown(id="metric-filter", options=METRIC_OPTIONS,
                     value="mean", clearable=False)
    ], width=3),
    dbc.Col([
        html.Label("Date range", className="fw-bold small text-muted"),
        dcc.DatePickerRange(
            id="date-picker",
            min_date_allowed=df.index.min().date(),
            max_date_allowed=df.index.max().date(),
            start_date=df.index.min().date(),
            end_date=df.index.max().date(),
            display_format="YYYY-MM-DD"
        )
    ], width=6),
], className="mb-3 p-3 bg-light rounded border")

app.layout = dbc.Container([

    dbc.Row(dbc.Col([
        html.H2("COVID-19 Impact on Global Cargo",
                className="text-center text-primary fw-bold mt-4 mb-0"),
        html.P("Master's Thesis Dashboard — Nastase Mihaela",
               className="text-center text-muted mb-0"),
        html.P("Applied Data Analytics | ASE Bucharest 2026",
               className="text-center text-muted small mb-3"),
        html.Hr()
    ])),

    filter_bar,
    dbc.Row(id="kpi-cards", className="mb-4"),

    dbc.Tabs([

        dbc.Tab(label="BDI Timeline", children=[
            dbc.Row(dbc.Col(dcc.Graph(id="bdi-timeline")))
        ]),

        dbc.Tab(label="Variable Explorer", children=[
            dbc.Row([dbc.Col([
                html.Label("Compare BDI against:", className="mt-3 fw-bold"),
                dcc.Dropdown(
                    id="variable-dropdown",
                    options=[
                        {"label": "Crude Oil Price",         "value": "oil_price"},
                        {"label": "US Industrial Production","value": "industrial_prod"},
                        {"label": "US CPI (Inflation)",      "value": "us_cpi"},
                        {"label": "Yield Curve",             "value": "yield_curve"},
                        {"label": "S&P 500",                 "value": "sp500"},
                        {"label": "COVID Cases (World)",     "value": "new_cases_smoothed"},
                        {"label": "Stringency Index",        "value": "stringency_index"},
                        {"label": "China COVID Cases",       "value": "china_cases"},
                    ],
                    value="oil_price", clearable=False
                ),
                dcc.Graph(id="comparison-chart")
            ])])
        ]),

        dbc.Tab(label="Model Results", children=[
            dbc.Row([dbc.Col([
                html.H5("Model Performance — Common Test Period Jan 2022-Dec 2023",
                        className="text-center mt-3 mb-3"),
                dbc.Table([
                    html.Thead(html.Tr([
                        html.Th("Model"), html.Th("MAPE"), html.Th("RMSE"),
                        html.Th("R2"), html.Th("vs ARIMA")
                    ])),
                    html.Tbody([
                        html.Tr([html.Td("ARIMA (baseline)"),
                                 html.Td("257.43%"), html.Td("2473"),
                                 html.Td("--"), html.Td("--")]),
                        html.Tr([html.Td("XGBoost"),
                                 html.Td("27.64%", style={"color":"green","fontWeight":"bold"}),
                                 html.Td("275"), html.Td("0.930"),
                                 html.Td("229.79 pp better",
                                         style={"color":"green","fontWeight":"bold"})]),
                        html.Tr([html.Td("LSTM"),
                                 html.Td("44.07%", style={"color":"orange","fontWeight":"bold"}),
                                 html.Td("647"), html.Td("0.614"),
                                 html.Td("213.36 pp better",
                                         style={"color":"orange","fontWeight":"bold"})]),
                    ])
                ], striped=True, bordered=True, hover=True,
                   responsive=True, className="text-center"),
                html.Hr(),
                dcc.Graph(id="model-mape-chart"),
                dcc.Graph(id="model-rmse-chart"),
            ])])
        ]),

        dbc.Tab(label="Anomaly Detection", children=[
            dbc.Row(dbc.Col(dcc.Graph(id="anomaly-chart"))),
            dbc.Row(dbc.Col([
                html.H6("Flagged Anomalous Weeks", className="mt-2 fw-bold"),
                dbc.Table([
                    html.Thead(html.Tr([html.Th("Date"), html.Th("BDI"), html.Th("Phase")])),
                    html.Tbody([
                        html.Tr([
                            html.Td(d),
                            html.Td(str(round(df.loc[d, "BDI"], 0))
                                    if d in df.index.strftime("%Y-%m-%d").tolist() else "--"),
                            html.Td("Pre-COVID" if d < "2020-03-11"
                                    else "Acute" if d < "2020-09-01"
                                    else "Surge" if d < "2022-01-01"
                                    else "Recovery")
                        ]) for d in anomaly_dates
                    ])
                ], striped=True, bordered=True, hover=True,
                   responsive=True, className="text-center mt-2")
            ]))
        ]),

        dbc.Tab(label="Phase Statistics", children=[
            dbc.Row([
                dbc.Col(dcc.Graph(id="phase-box"), width=7),
                dbc.Col([
                    html.H6("Phase Summary", className="mt-4 fw-bold text-center"),
                    dbc.Table([
                        html.Thead(html.Tr([
                            html.Th("Phase"), html.Th("Weeks"),
                            html.Th("Mean"), html.Th("Max"), html.Th("Min")
                        ])),
                        html.Tbody([
                            html.Tr([
                                html.Td(label),
                                html.Td(int(df[df[col]==1][col].sum())),
                                html.Td(round(df[df[col]==1]["BDI"].mean(), 0)),
                                html.Td(round(df[df[col]==1]["BDI"].max(), 0)),
                                html.Td(round(df[df[col]==1]["BDI"].min(), 0)),
                            ]) for col, label in [
                                ("pre_covid","Pre-COVID"),
                                ("acute_covid","Acute"),
                                ("surge_phase","Surge"),
                                ("recovery","Recovery")
                            ]
                        ])
                    ], striped=True, bordered=True, hover=True,
                       responsive=True, className="text-center mt-3")
                ], width=5)
            ])
        ]),

    ], className="mb-4"),

    dbc.Row(dbc.Col(html.P(
        "COVID-19 & Global Cargo | Applied Data Analytics | Nastase Mihaela | ASE Bucharest 2026",
        className="text-center text-muted small mt-2 mb-4"
    )))

], fluid=True)


def filter_df(phase, start_date, end_date):
    dff = df.copy()
    if start_date and end_date:
        dff = dff.loc[start_date:end_date]
    if phase != "all":
        dff = dff[dff[phase] == 1]
    return dff

def compute_metric(series, metric):
    if metric == "mean": return round(series.mean(), 0)
    if metric == "max":  return round(series.max(), 0)
    if metric == "min":  return round(series.min(), 0)
    if metric == "std":  return round(series.std(), 0)

@app.callback(
    Output("kpi-cards", "children"),
    Input("phase-filter",  "value"),
    Input("metric-filter", "value"),
    Input("date-picker",   "start_date"),
    Input("date-picker",   "end_date"),
)
def update_kpis(phase, metric, start_date, end_date):
    dff = filter_df(phase, start_date, end_date)
    metric_label = next(o["label"] for o in METRIC_OPTIONS if o["value"] == metric)
    cards = []
    configs = [
        ("BDI",             "BDI",               "text-primary"),
        ("Oil Price (USD)", "oil_price",          "text-warning"),
        ("COVID Cases",     "new_cases_smoothed", "text-danger"),
        ("Stringency Idx",  "stringency_index",   "text-info"),
    ]
    for label, col, color in configs:
        if col in dff.columns:
            val = compute_metric(dff[col], metric)
            cards.append(dbc.Col(dbc.Card(dbc.CardBody([
                html.H6(label, className="text-muted small"),
                html.H3(f"{val:,.0f}", className=f"{color} fw-bold"),
                html.Small(metric_label, className="text-muted")
            ]), className="shadow-sm text-center"), width=3))
    return cards

@app.callback(
    Output("bdi-timeline", "figure"),
    Input("phase-filter", "value"),
    Input("date-picker",  "start_date"),
    Input("date-picker",  "end_date"),
)
def update_timeline(phase, start_date, end_date):
    dff = filter_df(phase, start_date, end_date)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dff.index, y=dff["BDI"],
        name="BDI", line=dict(color="steelblue", width=2)))
    for x0, x1, color, label in [
        ("2020-03-11","2020-09-01","rgba(255,80,80,0.15)","Acute"),
        ("2020-09-01","2022-01-01","rgba(255,165,0,0.15)","Surge"),
        ("2022-01-01","2023-12-31","rgba(50,180,50,0.10)","Recovery")]:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=color,
                      line_width=0, annotation_text=label,
                      annotation_position="top left")
    fig.add_vline(x="2020-03-11", line_dash="dash", line_color="red")
    fig.add_annotation(x="2020-03-11", y=dff["BDI"].max(),
                       text="WHO Declaration", showarrow=True,
                       arrowhead=1, ax=50, ay=-40,
                       font=dict(color="red", size=11))
    fig.update_layout(title="Baltic Dry Index - COVID-19 Disruption Phases",
                      xaxis_title="Date", yaxis_title="BDI",
                      template="plotly_white", height=430)
    return fig

@app.callback(
    Output("comparison-chart", "figure"),
    Input("variable-dropdown", "value"),
    Input("phase-filter",      "value"),
    Input("date-picker",       "start_date"),
    Input("date-picker",       "end_date"),
)
def update_comparison(variable, phase, start_date, end_date):
    dff = filter_df(phase, start_date, end_date)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=["BDI", variable], vertical_spacing=0.1)
    fig.add_trace(go.Scatter(x=dff.index, y=dff["BDI"],
        name="BDI", line=dict(color="steelblue")), row=1, col=1)
    fig.add_trace(go.Scatter(x=dff.index, y=dff[variable],
        name=variable, line=dict(color="darkorange")), row=2, col=1)
    fig.add_vline(x="2020-03-11", line_dash="dash", line_color="red")
    fig.update_layout(template="plotly_white", height=500,
                      title=f"BDI vs {variable}", showlegend=False)
    return fig

@app.callback(
    Output("model-mape-chart", "figure"),
    Output("model-rmse-chart", "figure"),
    Input("phase-filter", "value"),
)
def update_model_charts(_):
    colors = ["#d9534f", "#5cb85c", "#f0ad4e"]
    fig_mape = go.Figure()
    fig_mape.add_trace(go.Bar(
        x=model_results["Model"], y=model_results["MAPE"],
        marker_color=colors,
        text=[f"{v:.2f}%" for v in model_results["MAPE"]],
        textposition="outside"
    ))
    fig_mape.add_shape(type="line", x0=-0.5, x1=2.5,
                       y0=model_results["MAPE"].iloc[0],
                       y1=model_results["MAPE"].iloc[0],
                       line=dict(color="red", dash="dash", width=1.5))
    fig_mape.update_layout(
        title="MAPE by Model - lower is better",
        yaxis_title="MAPE (%)", template="plotly_white",
        height=350, yaxis=dict(range=[0, 300])
    )
    fig_rmse = go.Figure()
    fig_rmse.add_trace(go.Bar(
        x=model_results["Model"], y=model_results["RMSE"],
        marker_color=colors,
        text=[f"{v:.0f}" for v in model_results["RMSE"]],
        textposition="outside"
    ))
    fig_rmse.update_layout(
        title="RMSE by Model - lower is better",
        yaxis_title="RMSE", template="plotly_white",
        height=350, yaxis=dict(range=[0, 2800])
    )
    return fig_mape, fig_rmse

@app.callback(
    Output("anomaly-chart", "figure"),
    Input("phase-filter", "value"),
    Input("date-picker",  "start_date"),
    Input("date-picker",  "end_date"),
)
def update_anomaly(phase, start_date, end_date):
    dff = filter_df(phase, start_date, end_date)
    anom = dff[dff.index.strftime("%Y-%m-%d").isin(anomaly_dates)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dff.index, y=dff["BDI"],
        name="BDI", line=dict(color="steelblue", width=1.5)))
    fig.add_trace(go.Scatter(x=anom.index, y=anom["BDI"],
        mode="markers", name="Anomaly",
        marker=dict(color="red", size=9, symbol="x")))
    fig.add_vline(x="2020-03-11", line_dash="dash", line_color="orange")
    fig.add_annotation(x="2020-03-11", y=dff["BDI"].max(),
                       text="WHO Declaration", showarrow=True,
                       arrowhead=1, ax=50, ay=-40,
                       font=dict(color="orange", size=11))
    fig.update_layout(title="Anomaly Detection - Isolation Forest",
                      template="plotly_white", height=430)
    return fig

@app.callback(
    Output("phase-box", "figure"),
    Input("date-picker", "start_date"),
    Input("date-picker", "end_date"),
)
def update_box(start_date, end_date):
    dff = df.loc[start_date:end_date] if start_date and end_date else df
    fig = go.Figure()
    for col, label, color in [
        ("pre_covid",   "Pre-COVID", "steelblue"),
        ("acute_covid", "Acute",     "tomato"),
        ("surge_phase", "Surge",     "orange"),
        ("recovery",    "Recovery",  "seagreen"),
    ]:
        fig.add_trace(go.Box(y=dff[dff[col]==1]["BDI"],
                              name=label, marker_color=color))
    fig.update_layout(title="BDI Distribution by Pandemic Phase",
                      template="plotly_white", height=430, yaxis_title="BDI")
    return fig


server = app.server

if __name__ == "__main__":
    app.run(debug=False)

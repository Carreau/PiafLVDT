"""
Les figures de la séparation tendance / fluctuations, en Plotly.

Contrairement à `plot_plotly.superposer`, les lacunes restent visibles :
la courbe s'interrompt sur une lacune au lieu de la franchir en ligne droite,
ce qui laisserait croire à une mesure.
"""

import plotly.graph_objects as go

from plot_plotly import GRIS_REPERE, _mise_en_page
from tendance import pour_trace


def signal_et_tendance(tables, teintes, ylabel=None):
    """
    La mesure en trait fin et pâle, sa tendance par-dessus en trait plein.
    """

    figure = go.Figure()

    for cle, table in tables.items():

        mesure = pour_trace(table["mesure"])
        tendance = pour_trace(table["tendance"])

        figure.add_trace(go.Scattergl(
            x=mesure.index, y=mesure.values, mode="lines",
            line=dict(color=teintes[cle], width=1), opacity=0.35,
            name=f"{cle} — mesure", legendgroup=cle, showlegend=False,
            hoverinfo="skip",
        ))

        figure.add_trace(go.Scattergl(
            x=tendance.index, y=tendance.values, mode="lines",
            line=dict(color=teintes[cle], width=2.2),
            name=cle, legendgroup=cle,
            hovertemplate="%{y:.1f}<extra>" + cle + "</extra>",
        ))

    return _mise_en_page(figure, ylabel=ylabel)


def fluctuations(tables, teintes, ylabel=None):
    """
    Les fluctuations journalières, autour de zéro.
    """

    figure = go.Figure()

    for cle, table in tables.items():

        fluctuation = pour_trace(table["fluctuation"])

        figure.add_trace(go.Scattergl(
            x=fluctuation.index, y=fluctuation.values, mode="lines",
            line=dict(color=teintes[cle], width=1.2), name=cle,
            hovertemplate="%{y:.1f}<extra>" + cle + "</extra>",
        ))

    figure.add_hline(y=0, line=dict(color=GRIS_REPERE, width=1))

    return _mise_en_page(figure, ylabel=ylabel, hauteur=340)


def cycles_moyens(cycles, teintes, ylabel=None):
    """
    La journée moyenne de chaque série, heure par heure.
    """

    figure = go.Figure()

    for cle, cycle in cycles.items():

        figure.add_trace(go.Scatter(
            x=cycle.index, y=cycle.values, mode="lines+markers",
            line=dict(color=teintes[cle], width=2), marker=dict(size=5),
            name=cle,
            hovertemplate="%{y:.1f}<extra>" + cle + "</extra>",
        ))

    figure.add_hline(y=0, line=dict(color=GRIS_REPERE, width=1))

    figure = _mise_en_page(figure, ylabel=ylabel, hauteur=320)
    figure.update_xaxes(range=[-0.5, 23.5], dtick=3, ticksuffix=" h")

    return figure

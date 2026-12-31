"""
Les figures de la comparaison des modalités, en Plotly.

Même habillage que `plot_plotly.py`, dont ce module réutilise la palette.
"""

import plotly.graph_objects as go

from plot_plotly import _ENCRE, _mise_en_page, couleur


def _transparente(teinte, opacite):

    r, v, b = (int(teinte[i:i + 2], 16) for i in (1, 3, 5))

    return f"rgba({r},{v},{b},{opacite})"


def courbes_par_modalite(moyennes, ylabel=None):
    """
    La moyenne de chaque modalité, et l'étendue de ses réplicats en bande.

    La bande va du plus petit au plus grand réplicat. À trois arbres, c'est
    plus honnête qu'un écart-type : on voit les arbres, pas une estimation.

    Parameters
    ----------
    moyennes : dict
        {modalité: DataFrame `moyenne`, `min`, `max`}.
    """

    figure = go.Figure()

    for rang, (nom, table) in enumerate(moyennes.items()):

        teinte = couleur(rang)

        # On réindexe au jour : sur un jour manquant, la ligne et la bande
        # s'interrompent au lieu de relier les bords du trou.
        for debut, morceau in enumerate(_sans_trou(table)):

            figure.add_trace(go.Scatter(
                x=list(morceau.index) + list(morceau.index[::-1]),
                y=list(morceau["max"]) + list(morceau["min"][::-1]),
                fill="toself", fillcolor=_transparente(teinte, 0.13),
                line=dict(width=0), hoverinfo="skip",
                legendgroup=nom, showlegend=False,
            ))

            figure.add_trace(go.Scatter(
                x=morceau.index, y=morceau["moyenne"], name=nom,
                mode="lines" if len(morceau) > 1 else "markers",
                line=dict(color=teinte, width=2),
                marker=dict(color=teinte, size=4),
                legendgroup=nom, showlegend=(debut == 0),
                hovertemplate="%{y:.3~g}<extra></extra>",
            ))

    return _mise_en_page(figure, ylabel=ylabel, hauteur=420)


def _sans_trou(table):
    """
    Découpe un tableau journalier en morceaux de jours consécutifs.
    """

    if table.empty:
        return []

    rupture = table.index.to_series().diff().dt.days.gt(1).cumsum()

    return [morceau for _, morceau in table.groupby(rupture)]


def points_par_modalite(valeurs, groupes, ylabel=None):
    """
    Un point par arbre, un trait à la moyenne de chaque modalité.

    Montrer les arbres plutôt que des barres : à trois réplicats, une moyenne
    peut ne tenir qu'à un seul d'entre eux, et c'est à voir avant la p.
    """

    figure = go.Figure()

    noms = list(dict.fromkeys(groupes[cle] for cle in valeurs.index))

    for rang, nom in enumerate(noms):

        siennes = valeurs[[groupes[cle] == nom for cle in valeurs.index]]
        teinte = couleur(rang)

        # Un léger décalage horizontal sépare deux arbres de même valeur.
        n = len(siennes)
        x = [rang + (i - (n - 1) / 2) * min(0.08, 0.4 / n) for i in range(n)]

        figure.add_trace(go.Scatter(
            x=x, y=siennes.values, mode="markers", name=nom,
            text=list(siennes.index), showlegend=False,
            marker=dict(color=teinte, size=10,
                        line=dict(color="white", width=1)),
            hovertemplate="%{text}<br>%{y:.4~g}<extra></extra>",
        ))

        figure.add_shape(
            type="line", x0=rang - 0.25, x1=rang + 0.25,
            y0=siennes.mean(), y1=siennes.mean(),
            line=dict(color=_ENCRE, width=2),
        )

    _mise_en_page(figure, ylabel=ylabel, hauteur=340)

    figure.update_layout(hovermode="closest")
    figure.update_xaxes(tickvals=list(range(len(noms))), ticktext=noms,
                        range=[-0.6, len(noms) - 0.4], showgrid=False)

    return figure

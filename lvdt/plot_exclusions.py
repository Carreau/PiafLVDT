"""
Les périodes exclues sur les figures Plotly.

Une seule fonction, appliquée à une figure déjà construite : les fonctions de
`plot_plotly.py` n'ont pas à connaître les exclusions.
"""

import numpy as np
import pandas as pd


GRIS_EXCLU = "rgba(120,130,122,0.16)"


def marquer_exclusions(figure, exclusions, debut=None, fin=None):
    """
    Grise les périodes exclues, et y interrompt les courbes concernées.

    Sans l'interruption, Plotly relierait les deux bords du trou par une
    droite, qui se lirait comme une mesure.

    Parameters
    ----------
    exclusions : dict
        {nom de la courbe: liste de `PeriodeExclue`}. Une courbe absente du
        dictionnaire n'est pas interrompue : une période peut ne viser que
        certaines séries.
    debut, fin : pandas.Timestamp, optional
        Bornes entre lesquelles griser. Par défaut, celles des courbes : une
        période exclue au tout début ou à la toute fin n'y apparaît pas.
    """

    periodes = {(p.debut, p.borne)
                for liste in exclusions.values() for p in liste}

    if not periodes or not figure.data:
        return figure

    premiers, derniers = [], []

    for trace in figure.data:

        x = pd.DatetimeIndex(trace.x)

        if not len(x):
            continue

        premiers.append(x.min())
        derniers.append(x.max())

        y = np.asarray(trace.y, dtype=float)

        for periode in exclusions.get(trace.name, []):

            rang = x.searchsorted(periode.debut)

            # Rien à couper si la période est hors de la courbe, ou si la
            # courbe y a encore des points : c'est alors qu'on veut la voir.
            if (rang in (0, len(x))) or x[rang] < periode.borne:
                continue

            x = x.insert(rang, periode.debut)
            y = np.insert(y, rang, np.nan)

        trace.x, trace.y = x, y

    if not premiers:
        return figure

    # Une bande qui dépasse des courbes élargirait l'axe des dates.
    gauche = min(premiers) if debut is None else debut
    droite = max(derniers) if fin is None else fin

    for depart, borne in sorted(periodes):

        depart, borne = max(depart, gauche), min(borne, droite)

        if depart < borne:
            figure.add_vrect(x0=depart, x1=borne, fillcolor=GRIS_EXCLU,
                             line_width=0, layer="below")

    return figure

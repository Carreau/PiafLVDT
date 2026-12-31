"""
Séparer les fluctuations journalières de la tendance à plus long terme.

La décomposition est additive et exacte :

    mesure = tendance + fluctuation

- la **tendance** est la moyenne glissante centrée sur 24 h. Une fenêtre d'un
  jour entier contient chaque heure exactement une fois : un cycle jour-nuit
  régulier s'y annule, quelle que soit sa forme ;
- la **fluctuation** est ce qui reste : le gonflement et la contraction du
  tronc au cours de la journée.

C'est la tendance de Feuer et al. (2025), déjà calculée par `dendro.trend()`
et sur laquelle reposent GRO et TWD : loin des lacunes, les deux coïncident à
un demi-pas de temps près, et la tendance vaut GRO − TWD.

Deux différences avec `dendro.trend()`, toutes deux voulues.

**Les lacunes et les bords.** `dendro` reporte la dernière valeur connue dans
les lacunes et accepte une fenêtre incomplète. Or une demi-fenêtre ne contient
que des nuits ou que des après-midi : le cycle ne s'y annule plus et passe
dans la tendance. Ici, la tendance n'est donnée que là où la fenêtre de 24 h
est complète. On perd douze heures de part et d'autre d'une longue lacune, et
aux deux bouts de la série ; en échange, aucune valeur n'est inventée.

**Le pas de temps.** La moyenne est prise sur le temps (l'aire sous la courbe
des mesures reliées par des segments) et non sur les points. Elle ne demande
donc aucune grille régulière : un horodatage qui flotte de quelques secondes
ou un pas de 7 min ne créent pas de fausses lacunes, et une lacune courte est
franchie en ligne droite sans traitement particulier.

Le module ne connaît aucune interface, comme `series.py`.
"""

import numpy as np
import pandas as pd


JOUR = pd.Timedelta(days=1)

# Écart maximal entre deux mesures pour que la moyenne le franchisse. Deux
# heures laissent passer une panne brève sans jamais couvrir une part notable
# du cycle journalier.
ECART_TOLERE = pd.Timedelta(hours=2)

# Au-delà, le cycle journalier n'est pas décrit : il n'y a rien à séparer.
PAS_MAXIMUM = pd.Timedelta(hours=4)

COLONNES = ("mesure", "tendance", "fluctuation")


def ecart_tolere(index):
    """
    L'écart au-delà duquel deux mesures successives encadrent une lacune.

    Pour un pas de plus de 80 min, `ECART_TOLERE` ferait d'une seule mesure
    un peu tardive une lacune : on suit alors le pas de la série.
    """

    if len(index) < 2:
        return ECART_TOLERE

    return max(ECART_TOLERE, 1.5 * pd.Series(index).diff().median())


def _moyenne_24h(instants, valeurs, tolere):
    """
    Moyenne temporelle sur les 24 h centrées sur chaque instant.

    `instants` est en jours, croissant, et `valeurs` sans vide. Le résultat
    est vide là où la fenêtre dépasse la série ou touche une lacune.
    """

    ecarts = np.diff(instants)
    niveau = valeurs.mean()
    y = valeurs - niveau

    # Aire cumulée sous la courbe, et nombre de lacunes rencontrées.
    aire = np.concatenate(
        [[0.0], np.cumsum(ecarts * (y[1:] + y[:-1]) / 2)]
    )
    lacunes = np.concatenate([[0], np.cumsum(ecarts > tolere)])

    def aire_jusqua(t):
        i = np.clip(np.searchsorted(instants, t, side="right") - 1,
                    0, len(instants) - 2)
        dt = t - instants[i]
        pente = (y[i + 1] - y[i]) / ecarts[i]
        return aire[i] + dt * (y[i] + pente * dt / 2)

    # L'epsilon (0,1 ms) absorbe l'arrondi des instants en jours, pour qu'une
    # fenêtre qui commence pile à la fin d'une lacune ne la touche pas.
    epsilon = 1e-9
    gauche, droite = instants - 0.5, instants + 0.5

    premier = np.searchsorted(instants, gauche + epsilon, side="right") - 1
    dernier = np.searchsorted(instants, droite - epsilon, side="left")

    dedans = (premier >= 0) & (dernier < len(instants))
    complete = dedans.copy()
    complete[dedans] = (lacunes[dernier[dedans]]
                        == lacunes[premier[dedans]])

    moyenne = np.full(len(instants), np.nan)
    moyenne[complete] = (niveau + aire_jusqua(droite[complete])
                         - aire_jusqua(gauche[complete]))

    return moyenne


def decomposer(valeurs):
    """
    Sépare une série en tendance et fluctuation journalière.

    Parameters
    ----------
    valeurs : pandas.Series
        Mesures à index temporel. Les lacunes peuvent être des NaN ou des
        lignes absentes : les valeurs établies sont les mêmes.

    Returns
    -------
    pandas.DataFrame
        Colonnes `COLONNES`, aux instants de la série. `tendance` et
        `fluctuation` sont vides là où elles ne peuvent pas être établies.
    """

    # Un horodatage en double compte pour une mesure, la moyenne des deux.
    mesure = valeurs.groupby(level=0).mean().astype(float)
    connues = mesure.dropna()

    if len(connues) < 2:
        raise ValueError("aucune mesure à séparer")

    pas = pd.Series(connues.index).diff().median()

    if pas > PAS_MAXIMUM:
        raise ValueError(
            "moins de six mesures par jour : le cycle journalier n'est pas "
            "décrit, il n'y a rien à séparer"
        )

    tendance = pd.Series(
        _moyenne_24h(
            ((connues.index - connues.index[0]) / JOUR).to_numpy(),
            connues.to_numpy(),
            ecart_tolere(connues.index) / JOUR + 1e-9,
        ),
        index=connues.index,
    )

    if not tendance.notna().any():
        raise ValueError(
            "aucune période de 24 h sans lacune : la tendance ne peut pas "
            "être établie"
        )

    return pd.DataFrame({
        "mesure": mesure,
        "tendance": tendance.reindex(mesure.index),
        "fluctuation": mesure - tendance.reindex(mesure.index),
    })


def _retablir_lacunes(valeurs, originales):
    """
    Vide les valeurs situées dans une lacune des mesures d'origine.

    Le nettoyage (étape 3) reporte la dernière valeur connue dans les lacunes.
    Sans ce rétablissement, une panne de trois jours passerait pour trois
    jours de mesures parfaitement plates.
    """

    connues = originales.dropna().index.unique().sort_values()

    if connues.empty:
        return valeurs

    # La mesure d'origine qui précède chaque instant, et celle qui le suit.
    avant = connues.searchsorted(valeurs.index, side="right") - 1
    apres = connues.searchsorted(valeurs.index, side="left")

    dedans = (avant >= 0) & (apres < len(connues))
    mesure = dedans.copy()
    mesure[dedans] = (connues[apres[dedans]] - connues[avant[dedans]]
                      <= ecart_tolere(connues))

    return valeurs.where(mesure)


def decomposer_serie(serie):
    """
    La décomposition d'une `Serie`, sur toute son étendue.

    La fenêtre de l'étape 2 ne sert qu'au tracé, comme pour l'écophysiologie :
    l'appliquer avant le calcul ferait perdre douze heures à chaque bout.
    """

    originales = serie.dataset.original_data[serie.colonne]

    return decomposer(_retablir_lacunes(serie.valeurs(), originales))


def pour_trace(colonne):
    """
    Une colonne prête à tracer : continue, sauf sur les vraies lacunes.

    Les vides isolés sont retirés, sans quoi un tracé en ligne n'affiche rien
    entre eux ; un point vide est ajouté dans chaque lacune, y compris quand
    ses lignes sont absentes du fichier, pour que la courbe s'y interrompe.
    """

    connues = colonne.dropna()

    if len(connues) < 2:
        return connues

    ecarts = pd.Series(connues.index).diff()
    apres = ecarts[ecarts > ecart_tolere(connues.index)]
    coupures = pd.DatetimeIndex(
        [connues.index[i] - ecart / 2 for i, ecart in apres.items()]
    )

    return pd.concat(
        [connues, pd.Series(np.nan, index=coupures, dtype=float)]
    ).sort_index()


def cycle_moyen(table):
    """
    La fluctuation moyenne à chaque heure de la journée, de 0 à 23.
    """

    fluctuation = table["fluctuation"]

    return fluctuation.groupby(fluctuation.index.hour).mean().dropna()


def amplitude_journaliere(table):
    """
    Maximum − minimum de la fluctuation, pour chaque jour sans lacune.

    Se distingue de l'amplitude de l'étape 4, prise sur la mesure : celle-ci
    contient en plus la croissance du jour. Un jour entamé par une lacune est
    écarté, son maximum ou son minimum ayant pu y tomber.
    """

    connues = table["fluctuation"].dropna()

    if connues.empty:
        return pd.Series(dtype=float)

    tolere = ecart_tolere(connues.index)
    instants = pd.Series(connues.index, index=connues.index)
    jour = connues.index.normalize()

    par_jour = instants.groupby(jour)
    complet = (
        (par_jour.min() - par_jour.min().index <= tolere)
        & (par_jour.min().index + JOUR - par_jour.max() <= tolere)
        & (par_jour.apply(lambda t: t.diff().max()) <= tolere)
    )

    valeurs = connues.groupby(jour)

    return (valeurs.max() - valeurs.min())[complet]


def resumer(table, debut, fin):
    """
    Les grandeurs qui résument une décomposition entre deux dates.

    Returns
    -------
    dict
        `variation` : dernière valeur de la tendance moins la première ;
        `amplitude` : médiane des amplitudes journalières ;
        `couverture` : part de la période où la tendance est établie, de 0
        à 1. Elle se rapporte à la période demandée et non aux lignes de la
        table, qui peuvent manquer.
        Les deux premières valent None quand rien ne permet de les établir.
    """

    table = table.loc[debut:fin]
    tendance = table["tendance"].dropna()
    amplitudes = amplitude_journaliere(table)

    ecarts = pd.Series(tendance.index).diff()
    couvert = ecarts[ecarts <= ecart_tolere(tendance.index)].sum()

    return {
        "variation": (float(tendance.iloc[-1] - tendance.iloc[0])
                      if len(tendance) else None),
        "amplitude": float(amplitudes.median()) if len(amplitudes) else None,
        "couverture": (couvert / (fin - debut)
                       if len(tendance) and fin > debut else 0.0),
    }

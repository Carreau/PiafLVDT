"""
Les modalités expérimentales : rassembler les réplicats d'un même traitement.

Une modalité est un simple nom porté par une série. Les noms sont rangés dans
`Session.groupes` (clé de série → modalité), et **pas** sur l'objet `Serie` :
recharger une série pour repartir de données propres fabrique un nouvel
objet, et l'affectation serait perdue alors que l'arbre, lui, n'a pas changé
de traitement.

Comme `series.py` et `indicateurs.py`, ce module ne connaît aucune interface.
"""

import re

import pandas as pd


def nettoyer_nom(nom):
    """
    Un nom de modalité sans espaces parasites ; chaîne vide si absent.

    « NLT » et « NLT  » saisis à la main doivent désigner la même modalité.
    """

    if nom is None or (isinstance(nom, float) and pd.isna(nom)):
        return ""

    return " ".join(str(nom).split())


def proposer_groupe(colonne):
    """
    La modalité que suggère le nom d'un capteur : ce nom sans son numéro.

    `NLAGF1`, `NLAGF2` et `NLAGF3` donnent `NLAGF`. Un nom sans numéro final,
    ou qui n'est qu'un numéro, ne suggère rien : mieux vaut une case vide
    qu'une modalité inventée.
    """

    trouve = re.fullmatch(r"(.*?)[\s_.\-]*\d+", colonne.strip())

    return trouve[1].strip() if trouve else ""


def proposer(session, cles):
    """
    Complète les modalités manquantes, sans toucher à celles déjà saisies.

    Returns
    -------
    int
        Le nombre de séries effectivement complétées.
    """

    completees = 0

    for cle in cles:

        if session.groupes.get(cle):
            continue

        nom = proposer_groupe(session.series[cle].colonne)

        if nom:
            session.groupes[cle] = nom
            completees += 1

    return completees


def membres(session, series=None):
    """
    Les séries de chaque modalité, dans l'ordre de chargement.

    Returns
    -------
    dict
        {modalité: [Serie, ...]}. Les séries sans modalité n'y figurent pas.
    """

    if series is None:
        series = session.series_selectionnees()

    groupes = {}

    for serie in series:

        nom = session.groupes.get(serie.cle)

        if nom:
            groupes.setdefault(nom, []).append(serie)

    return groupes


def moyenne_des_replicats(journalieres):
    """
    La courbe moyenne d'une modalité, et l'étendue de ses réplicats.

    Seuls les jours où **tous** les réplicats sont mesurés sont gardés : un
    capteur qui s'arrête changerait la composition de la moyenne, et la
    courbe ferait une marche qui n'a rien de biologique.

    Parameters
    ----------
    journalieres : list of pandas.Series
        Une série journalière par réplicat.

    Returns
    -------
    pandas.DataFrame
        Colonnes `moyenne`, `min` et `max`, indexées par jour.
    """

    table = pd.concat(journalieres, axis=1).dropna()

    return pd.DataFrame({
        "moyenne": table.mean(axis=1),
        "min": table.min(axis=1),
        "max": table.max(axis=1),
    })

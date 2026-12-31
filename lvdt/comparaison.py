"""
Comparer des modalités expérimentales : une valeur par arbre, puis des tests.

**L'unité statistique est l'arbre, pas le jour.** Les deux cents valeurs
journalières d'un même tronc ne sont pas deux cents observations
indépendantes : les tester comme telles (pseudo-réplication) rendrait
« significative » la moindre différence entre deux arbres. Chaque arbre est
donc d'abord résumé par **une seule valeur** par indicateur, et l'effectif
d'une modalité est son nombre d'arbres.

**Les tests sont choisis pour de petits effectifs**, trois arbres par
modalité étant le cas courant :

- *ANOVA de Welch* pour l'effet global, à partir de trois modalités. Elle ne
  suppose pas les variances égales. L'ANOVA classique, elle, dépasse le
  risque annoncé dès qu'une modalité est plus variable que les autres, et on
  ne peut pas le vérifier sur trois arbres. Sa limite est ailleurs : avec
  trois arbres et **au moins six** modalités, c'est elle qui dépasse (environ
  7 % à six, 11 % à huit). `comparer` le signale par `globale["fragile"]`, et
  les paires corrigées, qui n'ont pas ce défaut, sont alors à préférer ;
- *test t de Welch* pour chaque paire, avec la correction de *Holm* sur le
  nombre de paires. Holm tient seul le risque global : il n'est pas
  nécessaire que l'ANOVA soit significative pour lire les paires ;
- *permutation exacte* par paire, en contrôle, sans hypothèse de normalité.

Le test de Mann-Whitney n'est délibérément pas proposé : à trois arbres
contre trois, sa plus petite p possible est 0,10 et il ne peut **jamais**
conclure au seuil de 5 %. La permutation a la même limite, d'où la colonne
qui donne la plus petite p atteignable. Aucun test de normalité non plus : sur
trois valeurs, il ne détecte rien et rassurerait à tort.

Ce module ne connaît aucune interface.
"""

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy import stats

from indicateurs import ECOPHYSIO_AVEC_FENETRE


# ---------------------------------------------------------------------------
# Une valeur par arbre
# ---------------------------------------------------------------------------

# Source unique : clé → (libellé, source, colonne, résumé, unité).
#
# - source « journaliers » (étape 4), « ecophysio » (étape 5), « dates » ou
#   « dates_anciennes » (étape 7) ;
# - résumé « moyenne », « mediane », « maximum » ou « gain » (dernier jour
#   moins premier jour).
#
# Les niveaux (médiane, minimum, maximum du jour) sont résumés par leur gain
# et non par leur moyenne : le zéro d'un capteur dépend de sa pose, comparer
# des niveaux moyens comparerait des réglages d'aiguille.
#
# Les heures du minimum et du maximum n'y sont pas : une heure est circulaire,
# la moyenne de 23 h et de 1 h n'est pas midi.
RESUMES = {
    "gain_median": ("Gain de la médiane journalière", "journaliers",
                    "median", "gain", "µm"),
    "gain_mean": ("Gain de la moyenne journalière", "journaliers",
                  "mean", "gain", "µm"),
    "gain_min": ("Gain du minimum journalier", "journaliers",
                 "min", "gain", "µm"),
    "gain_max": ("Gain du maximum journalier", "journaliers",
                 "max", "gain", "µm"),
    "amplitude": ("Amplitude journalière moyenne", "journaliers",
                  "amplitude", "moyenne", "µm"),
    "std": ("Écart-type journalier moyen", "journaliers",
            "std", "moyenne", "µm"),
    "SRI": ("SRI moyen", "journaliers", "SRI", "moyenne", "µm / jour"),
    "median_diff": ("Variation moyenne de la médiane", "journaliers",
                    "median_diff", "moyenne", "µm / jour"),
    "min_diff": ("Variation moyenne du minimum", "journaliers",
                 "min_diff", "moyenne", "µm / jour"),
    "max_diff": ("Variation moyenne du maximum", "journaliers",
                 "max_diff", "moyenne", "µm / jour"),
    "Dephasage": ("Déphasage min − max médian", "journaliers",
                  "Dephasage", "mediane", "heures"),
    "Difference": ("Écart début − fin de journée moyen", "journaliers",
                   "Difference", "moyenne", "µm"),
    "GRO": ("Croissance irréversible sur la période (GRO)", "ecophysio",
            "GRO", "gain", "µm"),
    "TWD": ("Déficit hydrique moyen (TWD)", "ecophysio",
            "TWD", "moyenne", "µm"),
    "TWD_max": ("Déficit hydrique maximal (TWD)", "ecophysio",
                "TWD", "maximum", "µm"),
    "GRO_rate": ("Vitesse de croissance moyenne", "ecophysio",
                 "GRO_rate", "moyenne", "µm / jour"),
    "GRO_rate_max": ("Vitesse de croissance maximale", "ecophysio",
                     "GRO_rate", "maximum", "µm / jour"),
    "TREX": ("TREX moyen", "ecophysio", "TREX", "moyenne", "jours"),
    "TREX_max": ("TREX maximal", "ecophysio", "TREX", "maximum", "jours"),
    "omega": ("Ω moyen", "ecophysio", "omega", "moyenne", "fraction"),
    "debut": ("Début de croissance", "dates", "start", None,
              "jour de l'année"),
    "fin": ("Fin de croissance", "dates", "stop", None, "jour de l'année"),
    "duree": ("Durée de croissance", "dates", "duree", None, "jours"),
    "debut_ancien": ("Début de croissance, ancienne méthode",
                     "dates_anciennes", "start", None, "jour de l'année"),
    "fin_ancienne": ("Fin de croissance, ancienne méthode",
                     "dates_anciennes", "stop", None, "jour de l'année"),
    "duree_ancienne": ("Durée de croissance, ancienne méthode",
                       "dates_anciennes", "duree", None, "jours"),
}

# Les deux jeux de dates de l'étape 7. L'ancien n'est là que le temps de la
# transition (TRANSITION_DATES.md) : il dépend du zéro du capteur.
SOURCES_DATES = ("dates", "dates_anciennes")

# Les grandeurs dont le zéro dépend de la pose du capteur : seul leur écart à
# un jour de référence se compare d'un arbre à l'autre.
NIVEAUX = ("median", "mean", "min", "max", "GRO")

_CALCULS = {
    "moyenne": lambda v: v.mean(),
    "mediane": lambda v: v.median(),
    "maximum": lambda v: v.max(),
    "gain": lambda v: v.iloc[-1] - v.iloc[0],
}


def _table(serie, source):

    return {"journaliers": serie.indicateurs,
            "ecophysio": serie.ecophysio}[source]


def _dates(serie, source):

    return (serie.dates_croissance if source == "dates"
            else serie.dates_croissance_ancienne)


def resumes_disponibles(series):
    """
    Les résumés calculables sur au moins une des séries, dans l'ordre du
    catalogue.
    """

    def present(serie, source, colonne):
        if source in SOURCES_DATES:
            return _dates(serie, source) is not None
        table = _table(serie, source)
        return table is not None and colonne in table.columns

    return [cle for cle, (_, source, colonne, _, _) in RESUMES.items()
            if any(present(s, source, colonne) for s in series)]


def annees_des_dates(series):
    """
    Les années pour lesquelles des dates de croissance ont été calculées.
    """

    return sorted({int(an) for s in series
                   for an in (s.dates_croissance or {})})


def _jours_mesures(serie):
    """
    Les jours où le capteur a réellement mesuré quelque chose.

    On les lit sur la série **d'origine** : le nettoyage reporte la dernière
    valeur connue sur les trous (`fix_time_index`), et un capteur mort y passe
    pour un tronc immobile. La série courante compte aussi, au cas où des
    valeurs y auraient été écartées depuis.
    """

    jours = None

    for tableau in (serie.dataset.original_data, serie.dataset.data):
        presents = (tableau[serie.colonne].dropna().index.normalize()
                    .unique())
        jours = presents if jours is None else jours.intersection(presents)

    return jours


def valeurs_journalieres(serie, source, colonne, debut=None, fin=None):
    """
    Un indicateur au pas journalier, sur la fenêtre, jours sans mesure ôtés.

    Les indicateurs restent souvent définis quand le capteur ne mesure plus :
    GRO, maximum cumulé, continue à plat, et le nettoyage comble les trous.
    On écarte donc les jours sans aucune mesure, sinon un capteur mort
    passerait pour un arbre qui ne pousse pas.

    Returns
    -------
    pandas.Series ou None
        None si l'indicateur n'a pas été calculé pour cette série.
    """

    table = _table(serie, source)

    if table is None or colonne not in table.columns:
        return None

    valeurs = table[colonne].loc[debut:fin].dropna()

    if source == "ecophysio":
        valeurs = valeurs.resample("D").mean().dropna()

    # Une journée qui commence à 6 h reste la journée de sa date.
    valeurs.index = valeurs.index.normalize()

    return valeurs[valeurs.index.isin(_jours_mesures(serie))]


def reglages_differents(series, resume):
    """
    Vrai si les arbres n'ont pas été calculés avec les mêmes réglages.

    Un groupe calculé avec une fenêtre de 20 jours et l'autre de 90 donnent
    des vitesses maximales différentes pour un même arbre : l'écart trouvé
    serait celui du réglage.
    """

    _, source, colonne, _, _ = RESUMES[resume]

    def retenus(serie):

        if source == "journaliers":
            return serie.reglages.get("journaliers", {}).get("decalage")

        if source == "ecophysio":
            return (serie.reglages.get("ecophysio")
                    if colonne in ECOPHYSIO_AVEC_FENETRE else None)

        lissage = dict(serie.reglages.get("lissage", {}))

        # Les dates par défaut ne dépendent pas de la normalisation.
        if source == "dates":
            lissage.pop("normaliser", None)

        return serie.reglages.get("dates"), lissage

    calculees = [s for s in series
                 if (_dates(s, source) if source in SOURCES_DATES
                     else _table(s, source)) is not None]

    return any(retenus(s) != retenus(calculees[0]) for s in calculees[1:])


def alertes_dates(series, annee, source="dates"):
    """
    Ce qui rend des dates de croissance douteuses à comparer, en clair.

    Les dates viennent du modèle GAM de chaque arbre, ajusté sur sa propre
    période : la réduction aux jours communs ne s'y applique pas.
    """

    alertes, bornes, au_bord = [], set(), []

    for serie in series:

        if serie.ajustement is None or not _dates(serie, source):
            continue

        jours = pd.DatetimeIndex(serie.ajustement["x"])
        jours = jours[jours.year == annee]

        if not len(jours):
            continue

        bornes.add((jours.min().normalize(), jours.max().normalize()))

        debut = (_dates(serie, source).get(annee) or {}).get("start")

        if not pd.isna(debut) and debut - jours.min().dayofyear <= 1:
            au_bord.append(serie.cle)

    if len(bornes) > 1:
        alertes.append(
            "Les modèles n'ont pas été ajustés sur la même période pour tous "
            "les arbres : un arbre suivi moins longtemps donne une fin de "
            "croissance plus précoce sans que ce soit biologique."
        )

    if au_bord:
        alertes.append(
            f"Pour {len(au_bord)} arbre(s), le début détecté tombe sur le "
            "premier jour analysé : la croissance avait déjà commencé, ce "
            "n'est pas une date de début."
        )

    return alertes


def jours_partages(journalieres):
    """
    Les jours présents dans toutes les séries journalières données.
    """

    communs = None

    for v in journalieres:
        communs = v.index if communs is None else communs.intersection(v.index)

    return communs


def valeur_par_arbre(series, resume, debut=None, fin=None,
                     jours_communs=True, annee=None):
    """
    Réduit chaque série à une valeur pour un indicateur du catalogue.

    Parameters
    ----------
    jours_communs : bool
        Ne garder que les jours mesurés sur **toutes** les séries. Sans cela,
        un capteur arrêté en août serait comparé, sur sa demi-saison, à des
        arbres suivis jusqu'en novembre, et l'écart trouvé serait celui du
        calendrier.
    annee : int
        Pour les dates de croissance, qui sont calculées par année.

    Returns
    -------
    (pandas.Series, dict)
        Les valeurs indexées par clé de série, et un compte rendu :
        `absentes` (clés sans valeur), `debut`, `fin` et `jours` de la période
        réellement comparée (None pour les dates), `limitante` (la série qui a
        le moins de jours, si elle coûte plus d'un cinquième de la période aux
        autres), `disjointes` (vrai si aucun jour n'est commun à tous).
    """

    _, source, colonne, calcul, _ = RESUMES[resume]

    bilan = {"absentes": [], "debut": None, "fin": None, "jours": None,
             "limitante": None, "disjointes": False}

    if source in SOURCES_DATES:

        valeurs = {}

        for serie in series:

            bornes = (_dates(serie, source) or {}).get(annee) or {}
            depart, arrivee = bornes.get("start"), bornes.get("stop")

            if colonne == "duree":
                valeur = (None if pd.isna(depart) or pd.isna(arrivee)
                          else arrivee - depart)
            else:
                valeur = bornes.get(colonne)

            if pd.isna(valeur):
                bilan["absentes"].append(serie.cle)
            else:
                valeurs[serie.cle] = float(valeur)

        return pd.Series(valeurs, dtype=float), bilan

    journalieres = {}

    for serie in series:

        v = valeurs_journalieres(serie, source, colonne, debut, fin)

        # Un gain demande deux jours : sur un seul, il vaudrait zéro.
        if v is None or len(v) < (2 if calcul == "gain" else 1):
            bilan["absentes"].append(serie.cle)
        else:
            journalieres[serie.cle] = v

    if not journalieres:
        return pd.Series(dtype=float), bilan

    communs = jours_partages(journalieres.values())
    bilan["disjointes"] = not len(communs)

    if jours_communs:

        longueurs = pd.Series({c: len(v) for c, v in journalieres.items()})

        if len(communs) < 0.8 * longueurs.median():
            bilan["limitante"] = longueurs.idxmin()

        journalieres = {c: v.loc[communs] for c, v in journalieres.items()}
        bilan["jours"] = len(communs)

        if len(communs) < (2 if calcul == "gain" else 1):
            return pd.Series(dtype=float), bilan

    bilan["debut"] = min(v.index.min() for v in journalieres.values())
    bilan["fin"] = max(v.index.max() for v in journalieres.values())

    return pd.Series({c: float(_CALCULS[calcul](v))
                      for c, v in journalieres.items()}, dtype=float), bilan


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def anova_welch(echantillons):
    """
    ANOVA de Welch (1951) : égalité des moyennes sans égalité des variances.

    Returns
    -------
    (F, ddl1, ddl2, p)
        Des NaN si une modalité a une variance nulle : son poids serait
        infini, et le test n'est pas défini.
    """

    k = len(echantillons)

    n = np.array([len(e) for e in echantillons], dtype=float)
    moyennes = np.array([np.mean(e) for e in echantillons])
    variances = np.array([np.var(e, ddof=1) for e in echantillons])

    if _variance_negligeable(variances, moyennes).any():
        return np.nan, np.nan, np.nan, np.nan

    poids = n / variances
    total = poids.sum()
    centre = (poids * moyennes).sum() / total

    ecart = ((1 - poids / total) ** 2 / (n - 1)).sum()

    f = ((poids * (moyennes - centre) ** 2).sum() / (k - 1)
         / (1 + 2 * (k - 2) / (k ** 2 - 1) * ecart))

    ddl2 = (k ** 2 - 1) / (3 * ecart)

    return f, k - 1, ddl2, stats.f.sf(f, k - 1, ddl2)


def _variance_negligeable(variances, moyennes):
    """
    Vrai quand une variance n'est que l'erreur d'arrondi de la moyenne.
    """

    return np.asarray(variances) <= (1e-12 * np.abs(moyennes)) ** 2


def test_t_welch(a, b):
    """
    Test t de Welch : (différence, borne basse, borne haute, p).

    L'intervalle de confiance à 95 % est celui de la différence a − b.
    """

    difference = np.mean(a) - np.mean(b)

    variances = np.array([np.var(a, ddof=1), np.var(b, ddof=1)])

    # Deux modalités sans aucune variation (des dates identiques sur tous les
    # arbres) : le t serait infini, et la p de zéro ne voudrait rien dire.
    if _variance_negligeable(variances,
                             np.array([np.mean(a), np.mean(b)])).all():
        return difference, np.nan, np.nan, np.nan

    parts = variances / [len(a), len(b)]
    erreur = np.sqrt(parts.sum())

    # Degrés de liberté de Welch-Satterthwaite.
    ddl = parts.sum() ** 2 / (parts ** 2 / [len(a) - 1, len(b) - 1]).sum()

    marge = stats.t.ppf(0.975, ddl) * erreur
    p = 2 * stats.t.sf(abs(difference) / erreur, ddl)

    return difference, difference - marge, difference + marge, p


# Au-delà, on tire au sort au lieu d'énumérer.
_PERMUTATIONS_MAX = 20000


def test_permutation(a, b):
    """
    Test de permutation sur la différence des moyennes : (p, p minimale).

    Tous les partages possibles des arbres entre les deux modalités sont
    énumérés ; au-delà de 20 000, ils sont tirés au sort, avec une graine
    fixe pour que deux calculs donnent la même réponse.

    La p minimale est ce que le test peut donner de plus petit avec ces
    effectifs : 0,10 pour trois arbres contre trois.
    """

    ensemble = np.concatenate([a, b]).astype(float)
    n, total = len(a), len(a) + len(b)
    possibles = comb(total, n)

    exact = possibles <= _PERMUTATIONS_MAX

    if exact:
        tirages = np.array(list(combinations(range(total), n)))
    else:
        alea = np.random.default_rng(0)
        tirages = alea.random((_PERMUTATIONS_MAX, total)).argsort(axis=1)[:, :n]

    sommes = ensemble[tirages].sum(axis=1)
    ecarts = np.abs(sommes / n - (ensemble.sum() - sommes) / (total - n))
    observe = abs(np.mean(a) - np.mean(b))

    # Tolérance : le partage observé doit se compter lui-même, malgré les
    # erreurs d'arrondi.
    extremes = int((ecarts >= observe - 1e-9 * np.ptp(ensemble)).sum())

    if exact:
        # À effectifs égaux, chaque partage a son miroir, de même écart.
        return (extremes / possibles,
                (2 if len(a) == len(b) else 1) / possibles)

    return ((extremes + 1) / (_PERMUTATIONS_MAX + 1),
            1 / (_PERMUTATIONS_MAX + 1))


def corriger_holm(p):
    """
    Correction de Holm. Les p manquantes le restent et ne comptent pas.
    """

    p = np.asarray(p, dtype=float)
    corrigees = np.full(len(p), np.nan)

    valides = np.flatnonzero(~np.isnan(p))
    ordre = valides[np.argsort(p[valides])]

    precedent = 0.0

    for rang, i in enumerate(ordre):
        precedent = max(precedent, min(1.0, p[i] * (len(ordre) - rang)))
        corrigees[i] = precedent

    return corrigees


def comparer(valeurs, groupes, temoin=None):
    """
    Compare les modalités sur une valeur par arbre.

    Parameters
    ----------
    valeurs : pandas.Series
        Une valeur par clé de série.
    groupes : dict
        {clé de série: modalité}.
    temoin : str, optional
        Si donné, seules les paires « modalité − témoin » sont testées. Moins
        de paires, donc une correction de Holm moins coûteuse.

    Returns
    -------
    dict
        `descriptif` : effectif, moyenne, écart-type par modalité ;
        `ecartees` : modalités de moins de deux arbres, sans variance donc
        non testables ; `globale` : dict de l'ANOVA de Welch, ou None à moins
        de trois modalités ; `paires` : une ligne par comparaison.
    """

    echantillons = {}

    for cle, valeur in valeurs.items():
        echantillons.setdefault(groupes[cle], []).append(valeur)

    descriptif = pd.DataFrame([
        {"Modalité": nom, "Arbres": len(v), "Moyenne": np.mean(v),
         "Écart-type": np.std(v, ddof=1) if len(v) > 1 else np.nan,
         "Minimum": np.min(v), "Maximum": np.max(v)}
        for nom, v in echantillons.items()
    ])

    testables = {nom: np.array(v, dtype=float)
                 for nom, v in echantillons.items() if len(v) >= 2}

    ecartees = [nom for nom in echantillons if nom not in testables]

    globale = None

    if len(testables) >= 3:
        f, ddl1, ddl2, p = anova_welch(list(testables.values()))
        globale = {
            "F": f, "ddl1": ddl1, "ddl2": ddl2, "p": p,
            "fragile": (len(testables) >= 6
                        and min(map(len, testables.values())) <= 3),
        }

    if temoin is None:
        couples = list(combinations(testables, 2))
    elif temoin in testables:
        couples = [(nom, temoin) for nom in testables if nom != temoin]
    else:
        couples = []

    lignes = []

    for a, b in couples:

        difference, bas, haut, p = test_t_welch(testables[a], testables[b])
        p_perm, p_min = test_permutation(testables[a], testables[b])

        lignes.append({
            "Comparaison": f"{a} − {b}",
            "Différence": difference,
            "IC 95 % bas": bas,
            "IC 95 % haut": haut,
            "p (Welch)": p,
            "p corrigée (Holm)": np.nan,
            "p permutation": p_perm,
            "p permutation minimale": p_min,
        })

    paires = pd.DataFrame(lignes)

    if lignes:
        paires["p corrigée (Holm)"] = corriger_holm(paires["p (Welch)"])

    return {"descriptif": descriptif, "ecartees": ecartees,
            "globale": globale, "paires": paires}

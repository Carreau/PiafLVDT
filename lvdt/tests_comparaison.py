"""
Tests des modalités et de leur comparaison (`groupes.py`, `comparaison.py`).

À lancer depuis `lvdt/` : `python tests_comparaison.py`. Quelques secondes.

Les tests statistiques sont vérifiés contre des implémentations
indépendantes (scipy, statsmodels), pas contre des valeurs recopiées.
"""

import contextlib
import io
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

import comparaison as C
import groupes as G
from indicateurs import calculer_ecophysio, calculer_journaliers
from series import Session

FICHIER = "../data/dendro_pechers.csv"

_resultats = []


def verifier(nom, condition, detail=""):

    _resultats.append((nom, bool(condition)))

    print(f"  {'OK   ' if condition else 'ÉCHEC'}  {nom}"
          + (f"  [{detail}]" if detail else ""))


def session_de_test():

    session = Session()

    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session.ajouter_series(FICHIER, ["NLAGF1", "NLAGF2", "NLT1", "NLT2"])

        for serie in session.series.values():
            serie.indicateurs = calculer_journaliers(
                serie, ["median", "amplitude"], [])
            serie.ecophysio, _ = calculer_ecophysio(serie, ["GRO", "TWD"], 45)

    return session


def test_groupes():

    print("\nModalités")

    for nom, attendu in (("NLAGF1", "NLAGF"), ("NLT_02", "NLT"),
                         ("chêne 3", "chêne"), ("12", ""), ("Temoin", "")):
        verifier(f"« {nom} » suggère « {attendu} »",
                 G.proposer_groupe(nom) == attendu, G.proposer_groupe(nom))

    verifier("les espaces parasites ne créent pas de modalité",
             G.nettoyer_nom("  NL   T ") == "NL T"
             and G.nettoyer_nom(None) == "" and G.nettoyer_nom(np.nan) == "")

    session = Session()
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        session.ajouter_series(FICHIER, ["NLT1", "NLT2", "RMT1"])
        cles = list(session.series)
        session.groupes[cles[0]] = "témoin"
        n = G.proposer(session, cles)
        proposees = list(G.membres(session))
        session.ajouter_series(FICHIER, ["NLT1"])

    verifier("la proposition respecte ce qui est déjà saisi",
             n == 2 and proposees == ["témoin", "NLT", "RMT"],
             str(session.groupes))
    verifier("recharger une série garde sa modalité",
             session.groupes[cles[0]] == "témoin")

    session.retirer_series([cles[0]])
    verifier("retirer une série oublie sa modalité",
             cles[0] not in session.groupes)

    jours = pd.date_range("2025-06-01", periods=5)
    m = G.moyenne_des_replicats([
        pd.Series([1., 2, 3, 4, 5], jours),
        pd.Series([3., 4, np.nan, 6], jours[:4])])
    verifier("la moyenne ne porte que sur les jours complets",
             list(m["moyenne"]) == [2, 3, 5] and list(m["max"]) == [3, 4, 6],
             str(list(m["moyenne"])))


def test_valeur_par_arbre():

    print("\nUne valeur par arbre")

    session = session_de_test()
    series = list(session.series.values())

    verifier("seuls les indicateurs calculés sont proposés",
             C.resumes_disponibles(series)
             == ["gain_median", "amplitude", "GRO", "TWD", "TWD_max"],
             str(C.resumes_disponibles(series)))

    valeurs, bilan = C.valeur_par_arbre(series, "amplitude")
    attendu = [s.indicateurs["amplitude"].mean() for s in series]
    verifier("une valeur par arbre, égale à la moyenne journalière",
             np.allclose(valeurs, attendu) and len(valeurs) == 4)

    # Un capteur meurt : plus de mesures après le 1er août.
    muet = series[0]
    # Comme après un nettoyage : l'original a un trou, la série courante est
    # comblée par report de la dernière valeur.
    muet.dataset.original_data.loc["2025-08-01":] = np.nan
    muet.dataset.data.loc["2025-08-01":] = muet.dataset.data.loc[
        "2025-07-31"].iloc[-1, 0]
    muet.indicateurs.loc["2025-08-01":, "amplitude"] = 0.0

    gro, bilan = C.valeur_par_arbre(series, "GRO")
    verifier("un capteur muet borne la période comparée",
             bilan["fin"] == pd.Timestamp("2025-07-31"), str(bilan["fin"]))

    _, journalier = C.valeur_par_arbre(series, "amplitude")
    verifier("ni les indicateurs journaliers d'un trou comblé",
             journalier["fin"] == pd.Timestamp("2025-07-31"),
             str(journalier["fin"]))
    verifier("la série qui raccourcit la période est nommée",
             bilan["limitante"] == muet.cle, str(bilan["limitante"]))

    seul = C.valeurs_journalieres(muet, "ecophysio", "GRO")
    verifier("GRO n'est pas prolongé à plat après la dernière mesure",
             seul.index.max() == pd.Timestamp("2025-07-31"),
             str(seul.index.max()))

    _, libre = C.valeur_par_arbre(series, "GRO", jours_communs=False)
    verifier("sans les jours communs, chacun garde sa période",
             libre["fin"] > bilan["fin"] and libre["jours"] is None)

    fenetre, b = C.valeur_par_arbre(series, "amplitude", "2025-06-01",
                                    pd.Timestamp("2025-06-30 23:59"))
    verifier("la fenêtre d'analyse est respectée", b["jours"] == 30,
             str(b["jours"]))

    series[1].indicateurs = None
    _, b = C.valeur_par_arbre(series, "amplitude")
    verifier("une série non calculée est signalée, pas devinée",
             b["absentes"] == [series[1].cle])

    muet.indicateurs = muet.indicateurs.loc[:"2025-06-10"]
    series[2].indicateurs = series[2].indicateurs.loc["2025-06-20":]
    v, b = C.valeur_par_arbre(series, "amplitude")
    verifier("sans aucun jour commun, on ne compare rien",
             v.empty and b["jours"] == 0 and b["disjointes"])

    court = series[3].indicateurs
    series[3].indicateurs = court.iloc[:1]
    _, b = C.valeur_par_arbre([series[2], series[3]], "gain_median")
    verifier("un gain sur un seul jour est refusé, pas compté nul",
             b["absentes"] == [series[3].cle], str(b["absentes"]))
    series[3].indicateurs = court

    for s, jours in zip(series[:2], (20, 90)):
        s.reglages["ecophysio"] = {"fenetre": jours}
    verifier("des fenêtres différentes sont signalées, où elles comptent",
             C.reglages_differents(series[:2], "GRO_rate_max")
             and not C.reglages_differents(series[:2], "GRO"))

    x = pd.date_range("2025-04-10", "2025-11-30")
    series[0].ajustement = {"x": x}
    series[1].ajustement = {"x": x[:100]}
    series[0].dates_croissance = {2025: {"start": 100, "stop": 250}}
    series[1].dates_croissance = {2025: {"start": 130, "stop": 190}}
    # La transition entre les deux méthodes de datation.
    verifier("sans anciennes dates, elles ne sont pas proposées",
             "fin" in C.resumes_disponibles(series)
             and "fin_ancienne" not in C.resumes_disponibles(series))
    series[0].dates_croissance_ancienne = {2025: {"start": 140, "stop": 230}}
    v, b = C.valeur_par_arbre(series[:2], "fin_ancienne", annee=2025)
    verifier("l'ancienne méthode lit ses propres dates",
             list(v) == [230] and b["absentes"] == [series[1].cle], str(v))
    v, _ = C.valeur_par_arbre(series[:2], "fin", annee=2025)
    verifier("la méthode par défaut lit les nouvelles", list(v) == [250, 190])
    verifier("le début au bord se juge sur la méthode comparée",
             not C.alertes_dates(series[:1], 2025, "dates_anciennes"))
    for s, oui in zip(series[:2], (True, False)):
        s.reglages["lissage"] = {"normaliser": oui}
    series[1].dates_croissance_ancienne = {2025: {"start": 1, "stop": 2}}
    verifier("la normalisation ne compte que pour l'ancienne méthode",
             C.reglages_differents(series[:2], "fin_ancienne")
             and not C.reglages_differents(series[:2], "fin"))

    alertes = C.alertes_dates(series[:2], 2025)
    verifier("dates : périodes inégales et début au bord sont signalés",
             len(alertes) == 2 and "1 arbre" in alertes[1], str(alertes))

    series[0].dates_croissance = {2025: {"start": 100, "stop": 250}}
    series[1].dates_croissance = {2025: {"start": 110, "stop": None}}
    v, b = C.valeur_par_arbre(series[:2], "duree", annee=2025)
    verifier("une date non détectée est absente, pas nulle",
             list(v) == [150] and b["absentes"] == [series[1].cle], str(v))


def test_statistiques():

    print("\nTests statistiques")

    alea = np.random.default_rng(3)
    lots = [alea.normal(m, s, n) for m, s, n in
            ((0, 1, 3), (1, 2, 4), (3, .5, 3), (2, 1, 5))]

    f, d1, d2, p = C.anova_welch(lots)
    ref = anova_oneway(lots, use_var="unequal", welch_correction=True)
    verifier("ANOVA de Welch identique à statsmodels",
             np.allclose([f, d1, d2, p],
                         [ref.statistic, *ref.df, ref.pvalue]), f"p={p:.4f}")

    d, bas, haut, p = C.test_t_welch(lots[0], lots[1])
    ref = stats.ttest_ind(lots[0], lots[1], equal_var=False)
    ic = ref.confidence_interval()
    verifier("test t de Welch et son intervalle identiques à scipy",
             np.allclose([bas, haut, p], [ic.low, ic.high, ref.pvalue]),
             f"p={p:.4f}")

    ps = [.01, .04, .03, .5]
    verifier("Holm identique à statsmodels",
             np.allclose(C.corriger_holm(ps),
                         multipletests(ps, method="holm")[1]))

    c = C.corriger_holm([.01, np.nan, .04])
    verifier("une p manquante ne compte pas dans la correction",
             np.allclose(c[[0, 2]], [.02, .04]) and np.isnan(c[1]))

    for a, b in ((lots[0], lots[2]), (lots[1], lots[3]), (lots[0], lots[1])):
        p, _ = C.test_permutation(a, b)
        ref = stats.permutation_test(
            (a, b), lambda x, y, axis: abs(x.mean(axis) - y.mean(axis)),
            vectorized=True, n_resamples=np.inf, alternative="greater").pvalue
        verifier(f"permutation exacte {len(a)} contre {len(b)} identique à "
                 "scipy", np.isclose(p, ref), f"p={p:.4f}")

    p, mini = C.test_permutation([1, 2, 3], [11, 12, 13])
    verifier("trois contre trois : la p minimale est 0,10",
             np.isclose(p, .1) and np.isclose(mini, .1))

    p, mini = C.test_permutation([1, 2], [11, 12, 13])
    verifier("deux contre trois : la p minimale est 0,10",
             np.isclose(p, .1) and np.isclose(mini, .1), f"{p}, {mini}")

    a, b = alea.normal(0, 1, 12), alea.normal(0, 1, 12)
    verifier("au-delà de l'énumération, le tirage est reproductible",
             C.test_permutation(a, b) == C.test_permutation(a, b))


def alea_fixe(n):

    return np.random.default_rng(1).normal(size=n)


def test_comparer():

    print("\nComparaison complète")

    valeurs = pd.Series({"a1": 1., "a2": 2., "a3": 3., "b1": 11., "b2": 12.,
                         "b3": 13., "c1": 1.5, "c2": 2.5, "c3": 2., "d1": 9.})
    groupes = {c: c[0] for c in valeurs.index}

    r = C.comparer(valeurs, groupes)
    verifier("toutes les paires testables, et elles seules",
             list(r["paires"]["Comparaison"]) == ["a − b", "a − c", "b − c"],
             str(list(r["paires"]["Comparaison"])))
    verifier("la modalité d'un seul arbre est écartée et nommée",
             r["ecartees"] == ["d"] and len(r["descriptif"]) == 4)
    verifier("un écart de dix écarts-types ressort après correction",
             list(r["paires"]["p corrigée (Holm)"] < .05)
             == [True, False, True])
    verifier("la différence tombe dans son intervalle",
             ((r["paires"]["IC 95 % bas"] < r["paires"]["Différence"])
              & (r["paires"]["Différence"] < r["paires"]["IC 95 % haut"]))
             .all())

    t = C.comparer(valeurs, groupes, temoin="c")
    verifier("avec un témoin, seules ses paires sont testées",
             list(t["paires"]["Comparaison"]) == ["a − c", "b − c"])

    t = C.comparer(valeurs, groupes, temoin="d")
    verifier("un témoin d'un seul arbre ne donne aucune paire",
             t["paires"].empty)

    deux = C.comparer(valeurs[["a1", "a2", "b1", "b2"]], groupes)
    verifier("à deux modalités, pas d'effet global",
             deux["globale"] is None and len(deux["paires"]) == 1)

    six = pd.Series(alea_fixe(18), index=[f"{g}{i}" for g in "abcdef"
                                          for i in range(3)])
    r = C.comparer(six, {c: c[0] for c in six.index})
    verifier("six modalités de trois arbres : test global dit fragile",
             r["globale"]["fragile"] and not C.comparer(
                 valeurs, groupes)["globale"]["fragile"])

    # Des dates de croissance peuvent tomber le même jour sur tous les arbres.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        egal = C.comparer(pd.Series({"a1": 100., "a2": 100., "b1": 120.,
                                     "b2": 120., "c1": 99., "c2": 104.}),
                          groupes)
    verifier("sans aucune variation, la p est absente et non nulle",
             np.isnan(egal["globale"]["p"])
             and np.isnan(egal["paires"]["p corrigée (Holm)"].iloc[0])
             and egal["paires"]["p corrigée (Holm)"].iloc[1:].notna().all())


def test_risque_tenu():
    """
    Sans aucun effet, le test ne doit pas conclure plus souvent qu'annoncé.

    C'est la raison du choix de Welch : trois arbres par modalité, dont une
    trois fois plus variable. L'ANOVA classique dépasse nettement 5 %.
    """

    print("\nRisque de faux positif, à trois arbres par modalité")

    alea = np.random.default_rng(0)
    tirages = 3000

    welch = classique = paires = 0

    for _ in range(tirages):

        lots = [alea.normal(0, s, 3) for s in (1, 1, 1, 3)]

        welch += C.anova_welch(lots)[3] < .05
        classique += stats.f_oneway(*lots).pvalue < .05

        ps = [C.test_t_welch(a, b)[3]
              for i, a in enumerate(lots) for b in lots[i + 1:]]
        paires += C.corriger_holm(ps).min() < .05

    verifier("l'ANOVA de Welch reste proche de 5 %",
             welch / tirages < .075, f"{welch / tirages:.1%}")
    verifier("les paires corrigées restent sous 5 %",
             paires / tirages < .05, f"{paires / tirages:.1%}")
    verifier("l'ANOVA classique, elle, dépasse",
             classique / tirages > .08, f"{classique / tirages:.1%}")


if __name__ == "__main__":

    for test in (test_groupes, test_valeur_par_arbre, test_statistiques,
                 test_comparer, test_risque_tenu):
        test()

    echecs = [nom for nom, ok in _resultats if not ok]

    print("\n" + "-" * 70)

    if echecs:
        print(f"{len(echecs)} échec(s) sur {len(_resultats)} vérifications :")
        for nom in echecs:
            print(f"  - {nom}")
        raise SystemExit(1)

    print(f"Les {len(_resultats)} vérifications passent.")

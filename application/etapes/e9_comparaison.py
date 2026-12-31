"""
Étape 9 — modalités expérimentales et tests statistiques.

Trois temps : dire quel arbre appartient à quelle modalité, regarder la
courbe moyenne de chacune, puis tester les écarts.

L'étape ne calcule aucun indicateur : elle compare ceux des étapes 4, 5 et 7.
Les réglages (fenêtre glissante, heure de début de journée, seuils) y restent
donc à un seul endroit.

L'unité statistique est l'arbre, jamais le jour : voir `comparaison.py`, qui
porte aussi le choix des tests et ses raisons.
"""

import numpy as np
import pandas as pd
import streamlit as st

import composants
import etat
import plot_comparaison as tracer
from comparaison import (
    NIVEAUX,
    RESUMES,
    SOURCES_DATES,
    alertes_dates,
    annees_des_dates,
    comparer,
    jours_partages,
    reglages_differents,
    resumes_disponibles,
    valeur_par_arbre,
    valeurs_journalieres,
)
from groupes import membres, moyenne_des_replicats, nettoyer_nom, proposer
from indicateurs import ETIQUETTES


SEUIL = 0.05


def afficher():

    session = etat.session()

    st.title("Modalités et comparaison")
    st.caption(
        "Rassemblez les réplicats d'une même modalité expérimentale, puis "
        "comparez les modalités sur les indicateurs déjà calculés."
    )

    if not etat.exiger(
        bool(session.series_selectionnees()),
        "Cochez au moins une série « Analysée » à gauche.",
    ):
        return

    _modalites(session)

    groupes = membres(session)

    if not etat.exiger(
        len(groupes) >= 2,
        "Il faut au moins deux modalités pour comparer. Donnez une modalité "
        "aux séries ci-dessus, puis enregistrez.",
    ):
        return

    series = [s for siennes in groupes.values() for s in siennes]

    if not etat.exiger(
        bool(resumes_disponibles(series)),
        "Calculez d'abord des indicateurs, aux étapes 4, 5 ou 7 : c'est sur "
        "eux que porte la comparaison.",
    ):
        return

    _courbes(session, groupes)
    _tests(session, groupes, series)


# -- 1. les modalités -------------------------------------------------------

def _modalites(session):

    st.subheader("Modalités")

    cles = list(session.selection)

    gauche, droite, _ = st.columns([2, 1, 2])

    if gauche.button("Proposer d'après les noms", icon=":material/label:",
                     width="stretch",
                     help="NLT1, NLT2 et NLT3 deviennent la modalité NLT. "
                          "Les modalités déjà saisies ne changent pas."):
        completees = proposer(session, cles)
        etat.retenir("e9_modalites",
                     f"{completees} série(s) complétée(s). Vérifiez la "
                     "proposition avant de comparer." if completees else
                     "Aucune modalité à proposer : elles sont déjà saisies, "
                     "ou les noms ne se terminent pas par un numéro.")
        _renouveler_tableau()
        st.rerun()

    if droite.button("Tout effacer", icon=":material/clear:",
                     width="stretch"):
        for cle in cles:
            session.groupes.pop(cle, None)
        etat.oublier("e9_modalites")
        _renouveler_tableau()
        st.rerun()

    st.caption("Une série compte pour **un arbre**. Deux capteurs du même "
               "arbre, ou le même arbre sur deux années, ne sont pas deux "
               "réplicats : n'en gardez qu'un, ou laissez l'autre sans "
               "modalité.")

    # Un formulaire : sans lui, chaque case modifiée relancerait la page et
    # changerait le tableau de départ sous l'éditeur, qui perdrait une saisie
    # sur deux.
    with st.form("e9_formulaire", border=False):

        saisie = st.data_editor(
            pd.DataFrame({
                "Série": cles,
                "Modalité": [session.groupes.get(c, "") for c in cles],
            }),
            disabled=["Série"], hide_index=True, width="stretch",
            key=f"e9_tableau_{etat.rappeler('e9_version', 0)}",
        )

        if st.form_submit_button("Enregistrer les modalités",
                                 icon=":material/save:"):

            for cle, nom in zip(cles, saisie["Modalité"]):

                nom = nettoyer_nom(nom)

                if nom:
                    session.groupes[cle] = nom
                else:
                    session.groupes.pop(cle, None)

            etat.retenir("e9_modalites", "Modalités enregistrées.")
            _renouveler_tableau()
            st.rerun()

    message = etat.rappeler("e9_modalites")

    if message:
        st.caption(message)

    groupes = membres(session)

    if groupes:
        # `text` et non `markdown` : les noms sont saisis à la main, une
        # étoile ou un crochet y serait interprété.
        st.text(" · ".join(f"{nom} : {len(siennes)} arbre(s)"
                           for nom, siennes in groupes.items()))

    noms = [(nom, s.colonne) for nom, siennes in groupes.items()
            for s in siennes]
    doubles = sorted({colonne for nom, colonne in noms
                      if noms.count((nom, colonne)) > 1})

    if doubles:
        st.warning(
            "Même nom de capteur dans plusieurs fichiers d'une modalité : "
            + ", ".join(f"`{c}`" for c in doubles)
            + ". Si c'est le même arbre, il compterait plusieurs fois.",
            icon=":material/warning:",
        )

    sans = [c for c in cles if c not in session.groupes]

    if sans and groupes:
        st.caption(f"{len(sans)} série(s) sans modalité : elles sont "
                   "laissées de côté dans la comparaison.")


def _renouveler_tableau():
    """
    Change la clé de l'éditeur, qui repart alors des modalités enregistrées.
    """

    etat.retenir("e9_version", etat.rappeler("e9_version", 0) + 1)


# -- 2. les courbes ---------------------------------------------------------

def _courbes(session, groupes):

    st.subheader("Courbe moyenne par modalité")

    series = [s for siennes in groupes.values() for s in siennes]

    variables = {
        colonne: source
        for source, tables in (
            ("journaliers", [s.indicateurs for s in series]),
            ("ecophysio", [s.ecophysio for s in series]),
        )
        for table in tables if table is not None
        for colonne in table.columns
    }

    if not variables:
        st.caption("Les courbes demandent des indicateurs journaliers ou "
                   "écophysiologiques (étapes 4 et 5).")
        return

    variable = st.selectbox(
        "Grandeur à tracer", options=list(variables), index=None,
        format_func=lambda v: ETIQUETTES.get(v, v),
        placeholder="Choisir une grandeur", key="e9_courbe",
    )

    if variable is None:
        return

    par_groupe, incompletes = {}, []

    for nom, siennes in groupes.items():

        journalieres = [
            v for v in (
                valeurs_journalieres(s, variables[variable], variable,
                                     session.date_debut, session.date_fin)
                for s in siennes
            ) if v is not None and not v.empty
        ]

        if len(journalieres) < len(siennes):
            incompletes.append(f"{nom} ({len(journalieres)} sur "
                               f"{len(siennes)})")

        if journalieres:
            par_groupe[nom] = journalieres

    if incompletes:
        st.warning("Certaines séries n'ont pas cet indicateur : "
                   + ", ".join(_neutre(i) for i in incompletes) + ".",
                   icon=":material/warning:")

    libelle = ETIQUETTES.get(variable, variable)

    # Un niveau dépend du zéro du capteur : on trace l'écart à un même jour
    # pour tous, sinon l'écart entre modalités serait celui des poses.
    if variable in NIVEAUX and par_groupe:

        communs = jours_partages(
            [v for siennes in par_groupe.values() for v in siennes])

        if not len(communs):
            st.info("Aucun jour n'est mesuré sur tous les arbres : sans jour "
                    "de référence commun, les niveaux ne se comparent pas.",
                    icon=":material/info:")
            return

        origine = communs.min()
        par_groupe = {nom: [v - v.loc[origine] for v in siennes]
                      for nom, siennes in par_groupe.items()}
        libelle += f" — écart au {origine:%d/%m/%Y}"

    moyennes = {nom: table for nom, siennes in par_groupe.items()
                if not (table := moyenne_des_replicats(siennes)).empty}

    if not moyennes:
        st.info("Aucun jour n'est mesuré sur tous les réplicats d'une "
                "modalité.", icon=":material/info:")
        return

    st.plotly_chart(
        tracer.courbes_par_modalite(moyennes,
                                    ylabel=libelle),
        width="stretch", config={"displaylogo": False}, key="e9_fig_courbe",
    )

    st.caption("Trait : moyenne des arbres. Bande : du plus petit au plus "
               "grand réplicat. Seuls les jours mesurés sur tous les "
               "réplicats d'une modalité sont tracés.")


# -- 3. les tests -----------------------------------------------------------

def _tests(session, groupes, series):

    st.subheader("Tests entre modalités")

    disponibles = resumes_disponibles(series)
    annees = annees_des_dates(series)

    choisis = st.multiselect(
        "Indicateurs à comparer", options=disponibles,
        placeholder="Choisir des indicateurs",
        format_func=lambda r: RESUMES[r][0], key="e9_resumes",
        help="Seuls les indicateurs calculés aux étapes 4, 5 et 7 sont "
             "proposés.",
    )

    c1, c2 = st.columns(2)

    toutes = "Toutes les paires"

    temoin = c1.selectbox(
        "Paires à tester", options=[toutes, *groupes],
        format_func=lambda n: n if n == toutes else f"Chacune contre {n}",
        key="e9_temoin",
        help="Désigner un témoin réduit le nombre de paires, donc la "
             "sévérité de la correction. À décider avant de voir les "
             "résultats.",
    )

    annee = None

    if annees:
        annee = c2.selectbox("Année des dates de croissance", options=annees,
                             key="e9_annee")

    communs = st.checkbox(
        "Ne comparer que les jours mesurés sur tous les arbres",
        value=True, key="e9_communs",
        help="Sans cela, un capteur arrêté en août serait comparé, sur sa "
             "demi-saison, à des arbres suivis jusqu'en novembre. Sans "
             "effet sur les dates de croissance, qui viennent du modèle "
             "ajusté sur toute la période de chaque arbre.",
    )

    _methode()

    if st.button("Comparer", type="primary", icon=":material/science:",
                 disabled=not choisis):
        _calculer(session, series, choisis,
                  None if temoin == toutes else temoin, communs, annee)

    _montrer(session, series)


def _methode():

    with st.expander("Ce qui est testé, et comment lire le résultat"):

        composants.tableau_definitions(
            ["Élément", "Explication"],
            [
                ["Une valeur par arbre",
                 "Chaque arbre est résumé par une seule valeur sur la "
                 "période. Les jours d'un même arbre ne sont pas des "
                 "réplicats indépendants : les compter comme tels rendrait "
                 "tout significatif."],
                ["Effet global",
                 "ANOVA de Welch, à partir de trois modalités : l'une au "
                 "moins diffère-t-elle des autres ? Ne suppose pas les "
                 "variances égales."],
                ["Paires",
                 "Test t de Welch, avec l'intervalle de confiance à 95 % de "
                 "la différence. L'intervalle n'est pas corrigé pour le "
                 "nombre de paires."],
                ["p corrigée (Holm)",
                 "C'est la valeur à lire. Elle tient compte du nombre de "
                 "paires testées pour cet indicateur."],
                ["p permutation",
                 "Contrôle sans hypothèse de normalité, non corrigé. Sa plus "
                 "petite valeur possible dépend du nombre d'arbres : 0,10 à "
                 "trois contre trois, où elle ne peut donc pas passer sous "
                 "0,05."],
            ],
            largeurs=["22%", "78%"],
        )

        st.caption(
            "Une p élevée ne prouve pas l'absence d'effet : à trois arbres "
            "par modalité, seuls de très grands écarts sont détectables. "
            "L'intervalle de confiance dit quels écarts restent plausibles."
        )


def _empreinte(session, series):
    """
    Ce dont dépend un résultat déjà affiché, pour signaler qu'il a vieilli.
    """

    return {
        "groupes": {s.cle: session.groupes.get(s.cle) for s in series},
        "periode": (session.date_debut, session.date_fin),
        # Les objets eux-mêmes, comparés par identité : un indicateur
        # recalculé est un nouveau tableau.
        "tables": [t for s in series for t in
                   (s.indicateurs, s.ecophysio, s.dates_croissance,
                    s.dates_croissance_ancienne)],
    }


def _a_change(avant, apres):

    return (
        avant["groupes"] != apres["groupes"]
        or avant["periode"] != apres["periode"]
        or len(avant["tables"]) != len(apres["tables"])
        or any(a is not b for a, b in zip(avant["tables"], apres["tables"]))
    )


def _calculer(session, series, choisis, temoin, communs, annee):

    resultats, refus = {}, []

    for resume in choisis:

        source = RESUMES[resume][1]

        try:
            valeurs, bilan = valeur_par_arbre(
                series, resume, session.date_debut, session.date_fin,
                jours_communs=communs, annee=annee,
            )

            if valeurs.empty:
                refus.append(
                    f"**{RESUMES[resume][0]}** : "
                    + ("trop peu de jours mesurés sur tous les arbres à la "
                       "fois" if bilan["jours"] is not None else
                       "aucune valeur sur cette période"))
                continue

            alertes = _alertes(session, series, resume, bilan)

            if source in SOURCES_DATES:
                alertes += alertes_dates(series, annee, source)

            resultats[resume] = {
                "alertes": alertes,
                "valeurs": valeurs, "bilan": bilan,
                "annee": annee if source in SOURCES_DATES else None,
                "temoin": temoin,
                "tests": comparer(valeurs, session.groupes, temoin),
            }

        except Exception as erreur:
            # Un indicateur bancal ne doit pas emporter les autres.
            refus.append(f"**{RESUMES[resume][0]}** : "
                         f"{type(erreur).__name__} — {erreur}")

    etat.retenir("e9_resultats", {
        "par_resume": resultats, "refus": refus,
        "groupes": dict(session.groupes),
        "empreinte": _empreinte(session, series),
    })


def _alertes(session, series, resume, bilan):
    """
    Ce qui, en amont, rendrait la comparaison trompeuse.
    """

    source = RESUMES[resume][1]
    alertes = []

    if reglages_differents(series, resume):
        alertes.append(
            "Les arbres n'ont pas tous été calculés avec les mêmes réglages : "
            "l'écart peut venir du réglage. Recalculez-les ensemble à "
            "l'étape correspondante."
        )

    if bilan["disjointes"]:
        alertes.append(
            "Aucun jour n'est commun à tous les arbres : ils sont comparés "
            "sur des périodes différentes, et l'écart peut venir de la "
            "saison ou de l'année."
        )

    if bilan["limitante"]:
        alertes.append(
            f"`{bilan['limitante']}` a peu de jours mesurés et réduit "
            "la période comparée pour tous. Décochez-la à gauche pour "
            "retrouver une période plus longue."
        )

    par_dates = source in SOURCES_DATES
    etape = "lissage" if par_dates else source

    # L'écophysiologie porte sur toute la série : la période n'y change rien.
    if source != "ecophysio" and any(
        not _couvre(s.reglages[etape]["periode"], session, par_dates)
        for s in series if etape in s.reglages
    ):
        alertes.append(
            "La période de l'étape 2 a changé depuis le calcul de cet "
            "indicateur. Recalculez-le à l'étape "
            + ("4." if source == "journaliers" else "6, puis 7.")
        )

    return alertes


def _couvre(calculee, session, exactement):
    """
    La période du calcul couvre-t-elle la fenêtre actuelle ?

    Un tableau journalier plus long que la fenêtre convient, il sera coupé.
    Un modèle GAM, lui, doit avoir été ajusté sur la fenêtre exacte.
    """

    etendue = session.etendue()

    def bornes(periode):
        return tuple(pd.Timestamp(b if b is not None else e).normalize()
                     for b, e in zip(periode, etendue))

    avant = bornes(calculee)
    voulue = bornes((session.date_debut, session.date_fin))

    if exactement:
        return avant == voulue

    return avant[0] <= voulue[0] and avant[1] >= voulue[1]


def _neutre(texte):
    """
    Un texte saisi, sans effet de mise en forme dans du markdown.
    """

    return "".join("\\" + c if c in r"\`*_{}[]()#+-.!|~<>$:" else c
                   for c in str(texte))


def _p(p):
    """
    Une p lisible, sans jamais afficher zéro.
    """

    if p is None or pd.isna(p):
        return "—"

    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _nombre(valeur):

    return "—" if pd.isna(valeur) else f"{valeur:.4g}"


def _montrer(session, series):

    memoire = etat.rappeler("e9_resultats")

    if memoire is None:
        st.caption("Choisissez des indicateurs, puis cliquez sur "
                   "« Comparer ».")
        return

    if _a_change(memoire["empreinte"], _empreinte(session, series)):
        st.warning(
            "Les modalités, la période, les séries ou les indicateurs ont "
            "changé depuis ce calcul : ses résultats ne sont plus affichés. "
            "Cliquez de nouveau sur « Comparer ».",
            icon=":material/warning:",
        )
        return

    if memoire["refus"]:
        st.warning("Non comparé(s) :\n- " + "\n- ".join(memoire["refus"]))

    resultats = memoire["par_resume"]

    if not resultats:
        return

    if len(resultats) > 1:
        st.info(
            f"{len(resultats)} indicateurs comparés. La correction vaut à "
            "l'intérieur de chaque indicateur, pas entre eux : plus on en "
            "teste, plus l'un d'eux risque de sortir par hasard. Annoncez "
            "l'indicateur principal avant de regarder.",
            icon=":material/info:",
        )

    for resume, resultat in resultats.items():
        _montrer_un(resume, resultat, memoire["groupes"])

    st.download_button(
        "Télécharger les résultats (CSV)",
        data=_export(resultats, memoire["groupes"]),
        file_name="piaflvdt_comparaison.csv", mime="text/csv",
        icon=":material/download:",
    )


def _montrer_un(resume, resultat, groupes):

    libelle, _, _, _, unite = RESUMES[resume]
    bilan, tests = resultat["bilan"], resultat["tests"]

    if resultat["annee"] is not None:
        libelle += f" {resultat['annee']}"

    st.markdown(f"#### {libelle} ({unite})")

    if bilan["debut"] is not None:
        texte = (f"Du {bilan['debut']:%d/%m/%Y} au {bilan['fin']:%d/%m/%Y}")
        if bilan["jours"] is not None:
            texte += f", sur {bilan['jours']} jours communs à tous les arbres"
        st.caption(texte + ".")

    for alerte in resultat["alertes"]:
        st.warning(alerte, icon=":material/warning:")

    if RESUMES[resume][1] == "dates_anciennes":
        st.warning(
            "Ancienne méthode : la série est divisée par son maximum sans "
            "retirer son niveau de départ. Ces dates dépendent en partie du "
            "zéro du capteur, ce qui peut ressembler à un effet de la "
            "modalité. Elles servent à comparer avec des résultats "
            "antérieurs ; pour conclure, préférez les dates par défaut.",
            icon=":material/warning:",
        )

    if bilan["absentes"]:
        st.warning("Sans valeur pour cet indicateur, donc hors du test : "
                   + ", ".join(f"`{c}`" for c in bilan["absentes"]) + ".",
                   icon=":material/warning:")

    if tests["ecartees"]:
        st.warning("Modalité(s) d'un seul arbre, non testable(s) : "
                   + ", ".join(_neutre(n) for n in tests["ecartees"]) + ".",
                   icon=":material/warning:")

    faibles = tests["descriptif"].query("Arbres == 2")["Modalité"]

    if len(faibles):
        st.warning("Deux arbres seulement : "
                   + ", ".join(_neutre(n) for n in faibles)
                   + ". La variance y est très mal estimée, les p sont "
                     "indicatives.", icon=":material/warning:")

    st.plotly_chart(
        tracer.points_par_modalite(resultat["valeurs"], groupes,
                                   ylabel=unite),
        width="stretch", config={"displaylogo": False},
        key=f"e9_fig_{resume}",
    )

    descriptif = tests["descriptif"].copy()

    for colonne in ("Moyenne", "Écart-type", "Minimum", "Maximum"):
        descriptif[colonne] = descriptif[colonne].map(_nombre)

    st.dataframe(descriptif, width="stretch", hide_index=True)

    globale = tests["globale"]

    if globale is not None:

        if np.isnan(globale["p"]):
            st.markdown("**Effet global :** non calculable, une modalité n'a "
                        "aucune variation entre ses arbres.")
        else:
            st.markdown(
                f"**Effet global (ANOVA de Welch) :** "
                f"F({globale['ddl1']}, {globale['ddl2']:.1f}) = "
                f"{globale['F']:.2f}, p = {_p(globale['p'])}"
                .replace("= <", "<")
            )

            if globale["fragile"]:
                st.caption(
                    "Avec six modalités ou plus et trois arbres ou moins, "
                    "ce test global conclut trop souvent (environ 7 % de "
                    "faux positifs à six modalités, 11 % à huit, au lieu de "
                    "5 %). Fiez-vous plutôt aux paires corrigées."
                )

    paires = tests["paires"]

    if paires.empty:
        st.info("Aucune paire testable : il faut au moins deux arbres dans "
                "chacune des modalités comparées.", icon=":material/info:")
        return

    st.dataframe(
        pd.DataFrame({
            "Comparaison": paires["Comparaison"],
            "Différence": paires["Différence"].map(_nombre),
            "IC 95 %": [
                "—" if pd.isna(bas) else f"[{_nombre(bas)} ; {_nombre(haut)}]"
                for bas, haut in zip(paires["IC 95 % bas"],
                                     paires["IC 95 % haut"])],
            "p corrigée (Holm)": paires["p corrigée (Holm)"].map(_p),
            "p (Welch)": paires["p (Welch)"].map(_p),
            "p permutation (minimum possible)": [
                f"{_p(p)} ({_p(m)})" for p, m in
                zip(paires["p permutation"],
                    paires["p permutation minimale"])],
        }),
        width="stretch", hide_index=True,
    )

    nettes = paires[paires["p corrigée (Holm)"] < SEUIL]["Comparaison"]

    if len(nettes):
        st.success("Écart significatif à 5 % après correction : "
                   + " ; ".join(_neutre(n) for n in nettes) + ".")
    else:
        st.caption("Aucune paire significative à 5 % après correction. Ce "
                   "n'est pas la preuve d'une absence d'effet.")


def _pour_tableur(valeur):
    """
    Empêche un tableur de lire un nom comme « +N » pour une formule.
    """

    if isinstance(valeur, str) and valeur.startswith(("=", "+", "-", "@")):
        return "'" + valeur

    return valeur


def _export(resultats, groupes):
    """
    Tout dans un seul CSV, au format du projet : une ligne par arbre, par
    effet global et par paire, repérées par la colonne « Type ».
    """

    lignes = []

    for resume, resultat in resultats.items():

        libelle, _, _, _, unite = RESUMES[resume]
        bilan, tests = resultat["bilan"], resultat["tests"]

        commun = {
            "Indicateur": libelle, "Unité": unite,
            "Année": resultat["annee"],
            "Début": bilan["debut"], "Fin": bilan["fin"],
            "Jours communs": bilan["jours"],
        }

        for cle, valeur in resultat["valeurs"].items():
            lignes.append({**commun, "Type": "arbre", "Série": cle,
                           "Modalité": groupes[cle], "Valeur": valeur})

        if tests["globale"] is not None:
            g = tests["globale"]
            lignes.append({**commun, "Type": "effet global (ANOVA de Welch)",
                           "F": g["F"], "ddl1": g["ddl1"], "ddl2": g["ddl2"],
                           "p": g["p"]})

        for paire in tests["paires"].to_dict("records"):
            lignes.append({**commun, "Type": "paire", **paire})

    lignes = [{c: _pour_tableur(v) for c, v in ligne.items()}
              for ligne in lignes]

    return pd.DataFrame(lignes).to_csv(sep=";", index=False).encode(
        "utf-8-sig")

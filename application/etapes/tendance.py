"""
Étape « Tendance et fluctuations ».

Sépare le cycle jour-nuit de l'évolution à plus long terme. La méthode et le
traitement des lacunes sont décrits dans `lvdt/tendance.py`.

Le module ne porte pas de numéro : l'étape est facultative, aucune autre n'en
dépend, et la numéroter obligerait à renuméroter les renvois « étape N ».
"""

import pandas as pd
import streamlit as st

import composants
import etat
import plot_tendance as tracer
from tendance import cycle_moyen, decomposer_serie, resumer


UNITE = "unité du fichier"


def afficher():

    session = etat.session()

    st.title("Tendance et fluctuations")
    st.caption(
        "Sépare le gonflement et la contraction journaliers du tronc de son "
        "évolution à plus long terme. Calculé pour toutes les séries cochées "
        "« Analysée »."
    )

    if not etat.exiger(
        bool(session.series_selectionnees()),
        "Cochez au moins une série « Analysée » à gauche.",
    ):
        return

    _definitions()

    if st.button("Séparer", type="primary", icon=":material/call_split:"):
        _calculer(session)

    _montrer(session)


def _definitions():

    with st.expander("Définitions et mode de calcul"):

        composants.tableau_definitions(
            ["Grandeur", "Colonne", "Mode de calcul"],
            [
                ["Tendance", "tendance",
                 "moyenne glissante centrée sur 24 h. Chaque heure de la "
                 "journée y compte une fois : le cycle jour-nuit s'annule"],
                ["Fluctuation journalière", "fluctuation",
                 "mesure − tendance. Positive quand le tronc est plus gonflé "
                 "que sa moyenne sur 24 h, négative quand il est contracté"],
            ],
            largeurs=["22%", "14%", "64%"],
        )

        st.caption(
            "La tendance est celle de Feuer et al. (2025), "
            "doi:10.1111/pce.15604, dont sont tirés GRO et TWD à l'étape 5. "
            "Elle garde les variations de plusieurs jours, comme une "
            "sécheresse ou une pluie ; l'étape 5 les distingue de la "
            "croissance.\n\n"
            "**Lacunes.** La tendance n'est donnée que là où les 24 h qui "
            "l'entourent sont complètes, donc ni dans les douze heures qui "
            "bordent une lacune, ni aux deux bouts de la série. Les lacunes "
            "de deux heures au plus sont franchies en ligne droite.\n\n"
            "**Sauts d'aiguille.** Un saut non corrigé se retrouve dans les "
            "deux courbes : nettoyez les séries à l'étape 3 d'abord."
        )


def _calculer(session):

    with st.spinner("Calcul…"):

        for serie in session.series_selectionnees():

            try:
                serie.tendance = decomposer_serie(serie)
                serie.tendance_refus = None

            except Exception as erreur:
                serie.tendance = None
                serie.tendance_refus = str(erreur)


def _montrer(session):

    retenues = session.series_selectionnees()

    # Les refus sont portés par les séries, et non retenus à part : ils
    # disparaissent avec la série, ou dès qu'elle est modifiée.
    refus = [f"**{s.cle}** : {s.tendance_refus}" for s in retenues
             if s.tendance_refus]

    if refus:
        st.warning("Non calculé :\n- " + "\n- ".join(refus))

    calculees = [s for s in retenues if s.tendance is not None]
    en_attente = [s.cle for s in retenues
                  if s.tendance is None and not s.tendance_refus]

    if en_attente and calculees:
        st.info(
            "Pas encore calculées, ou modifiées depuis : "
            + ", ".join(en_attente) + ". Cliquez sur « Séparer ».",
            icon=":material/info:",
        )

    if not calculees:
        if en_attente:
            st.caption("Cliquez sur « Séparer » pour obtenir les deux "
                       "composantes.")
        return

    # Le résumé et les tracés suivent la fenêtre de l'étape 2 ; le calcul,
    # lui, a porté sur toute la série.
    premier, dernier = session.etendue()
    debut = session.date_debut if session.date_debut is not None else premier
    fin = session.date_fin if session.date_fin is not None else dernier

    _resume(calculees, debut, fin)

    fenetres = {s.cle: s.tendance.loc[debut:fin] for s in calculees}

    affichees = {s.cle for s in session.series_affichees()}
    tables = {cle: table for cle, table in fenetres.items()
              if cle in affichees and table["tendance"].notna().any()}

    if not tables:
        st.info(
            "Aucune série à afficher : aucune série calculée n'est cochée "
            "« Affichée », ou la période choisie ne contient aucune tendance.",
            icon=":material/visibility_off:",
        )
        return

    teintes = etat.teintes()

    for nom, titre, note, figure in (
        ("tendance", "Tendance",
         "En trait pâle, la mesure ; en trait plein, sa tendance.",
         tracer.signal_et_tendance(tables, teintes, f"Variation ({UNITE})")),
        ("fluctuation", "Fluctuations journalières",
         "Écart entre la mesure et la tendance.",
         tracer.fluctuations(tables, teintes, f"Fluctuation ({UNITE})")),
        ("cycle", "Journée moyenne",
         "Fluctuation moyenne à chaque heure, sur la période affichée.",
         tracer.cycles_moyens(
             {cle: cycle_moyen(table) for cle, table in tables.items()},
             teintes, f"Fluctuation ({UNITE})")),
    ):
        st.subheader(titre)
        st.caption(note)
        st.plotly_chart(figure, width="stretch",
                        config={"displaylogo": False},
                        key=f"tendance_fig_{nom}")


def _resume(calculees, debut, fin):

    lignes = []

    for serie in calculees:

        resume = resumer(serie.tendance, debut, fin)

        lignes.append({
            "Série": serie.cle,
            f"Variation de la tendance ({UNITE})": resume["variation"],
            f"Amplitude journalière médiane ({UNITE})": resume["amplitude"],
            "Période couverte (%)": 100 * resume["couverture"],
        })

    tableau = pd.DataFrame(lignes)

    st.dataframe(
        tableau, width="stretch", hide_index=True,
        column_config={
            nom: st.column_config.NumberColumn(format="%.1f")
            for nom in tableau.columns[1:]
        },
    )

    if tableau.iloc[:, 1:3].isna().any(axis=None):
        st.caption("Une case vide : aucune tendance, ou aucun jour sans "
                   "lacune, sur la période choisie.")

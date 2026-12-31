"""
Étape 3 bis — périodes exclues de l'analyse.

Panne de capteur, intervention sur l'arbre, épisode de gel : des journées
mesurées dont on ne veut pas dans les résultats. Elles sont écartées des
étapes 4 à 7, sans être effacées : retirer une période de la liste rend la
série telle qu'elle était.

Par défaut, une période vaut pour **toutes** les séries, comme la fenêtre de
dates de l'étape 2. On peut aussi n'en viser que certaines : une panne ne
touche qu'un capteur, et priver les autres arbres de ces journées serait
perdre de bonnes mesures.

L'étape vient après le nettoyage et ne l'influence pas. Un saut d'aiguille
permanent décale toute la suite de la série, même quand il se produit dans
une période exclue : il doit être corrigé quand même.

Le graphique se dessine sans bouton, contrairement aux autres étapes : il ne
porte que des médianes journalières, et il faut voir la bande grise se poser
pour savoir qu'on a exclu les bons jours.
"""

import pandas as pd
import streamlit as st

import etat
import plot_plotly as tracer
from exclusions import PeriodeExclue, part_exclue
from plot_exclusions import marquer_exclusions


def afficher():

    session = etat.session()

    st.title("Périodes exclues")
    st.caption(
        "Les journées à écarter de l'analyse : panne de capteur, "
        "intervention, gel… Les mesures ne sont pas effacées, et une période "
        "peut être rétablie à tout moment."
    )

    if not etat.exiger(
        bool(session.series),
        "Chargez d'abord des séries, à l'étape « Données ».",
    ):
        return

    _montrer_message()
    _ajouter(session)
    _liste(session)
    _bilan(session)
    _tracer(session)


def _montrer_message():

    message = etat.rappeler("e3b_message")

    if not message:
        return

    niveau, texte = message
    {"ok": st.success, "attention": st.warning}[niveau](texte)
    etat.oublier("e3b_message")


def _ajouter(session):

    premier, dernier = (borne.date() for borne in session.etendue())

    # La fenêtre de l'étape 2 peut déborder des séries encore chargées.
    propose = (session.date_debut or pd.Timestamp(premier)).date()
    propose = min(max(propose, premier), dernier)

    # Un formulaire : rien ne se redessine tant que la saisie n'est pas finie.
    with st.form("e3b_formulaire"):

        c1, c2, c3 = st.columns([1, 1, 2])

        debut = c1.date_input("Premier jour exclu", value=propose,
                              min_value=premier, max_value=dernier)
        fin = c2.date_input("Dernier jour exclu", value=propose,
                            min_value=premier, max_value=dernier,
                            help="Ce jour est exclu lui aussi, en entier.")
        motif = c3.text_input("Motif (facultatif)",
                              placeholder="capteur débranché, gel…")

        visees = st.multiselect(
            "Séries concernées", options=list(session.series),
            placeholder="Toutes les séries",
            help="Laissez vide pour exclure la période de toutes les séries, "
                 "y compris celles que vous chargerez ensuite.",
        )

        if not st.form_submit_button("Exclure cette période", type="primary",
                                     icon=":material/event_busy:"):
            return

    if fin < debut:
        st.error("Le dernier jour exclu précède le premier : rien n'a été "
                 "exclu.")
        return

    periode = PeriodeExclue(debut, fin, motif.strip(), tuple(visees) or None)

    if any((p.debut, p.fin, p.series)
           == (periode.debut, periode.fin, periode.series)
           for p in session.exclusions):
        st.warning("Cette période est déjà exclue pour ces séries.")
        return

    session.exclusions.append(periode)
    session.exclusions.sort(key=lambda p: (p.debut, p.fin))

    _appliquer(session, [periode], f"{_dates(periode)} : période exclue.")


def _appliquer(session, periodes, texte):
    """
    Oublie les résultats que ce changement rend faux, et relance.
    """

    touchees = [s for s in session.series.values()
                if any(p.concerne(s.cle) for p in periodes)]

    calculees = [s.cle for s in touchees
                 if any(r is not None for r in
                        (s.indicateurs, s.ecophysio, s.ajustement))]

    for serie in touchees:
        serie.reinitialiser_resultats()

    etat.oublier_series([s.cle for s in touchees])

    if calculees:
        texte += (" Les étapes 4 à 7 sont à relancer pour "
                  + ", ".join(f"`{c}`" for c in calculees) + ".")

    etat.retenir("e3b_message", ("attention" if calculees else "ok", texte))

    st.rerun()


def _dates(periode):

    if periode.jours == 1:
        return f"{periode.debut:%d/%m/%Y}"

    return f"Du {periode.debut:%d/%m/%Y} au {periode.fin:%d/%m/%Y}"


def _liste(session):

    if not session.exclusions:
        st.info("Aucune période exclue : toutes les mesures de la fenêtre "
                "d'analyse sont utilisées.", icon=":material/info:")
        return

    st.subheader(f"{len(session.exclusions)} période(s) exclue(s)")

    for rang, periode in enumerate(session.exclusions):

        texte, action = st.columns([5, 1], vertical_alignment="center")

        visees = ("toutes les séries" if periode.series is None
                  else ", ".join(f"`{c}`" for c in periode.series))

        texte.markdown(f"**{_dates(periode)}** ({periode.jours} j), {visees}")

        # Le motif est une saisie libre : `st.text` n'y interprète rien.
        if periode.motif:
            texte.text(periode.motif)

        if action.button("Rétablir", key=f"e3b_retablir_{rang}",
                         icon=":material/undo:", width="stretch",
                         help="Réintégrer ces journées dans l'analyse"):
            session.exclusions.pop(rang)
            _appliquer(session, [periode],
                       f"{_dates(periode)} : période rétablie.")


def _bilan(session):
    """
    Ce que les exclusions coûtent à chaque série, sur la fenêtre d'analyse.
    """

    if not session.exclusions:
        return

    lignes = []

    for serie in session.series_selectionnees():

        exclus, total = part_exclue(serie, session.date_debut,
                                    session.date_fin)
        lignes.append({
            "Série": serie.cle,
            "Jours mesurés": total,
            "Jours exclus": exclus,
            "Part exclue": f"{100 * exclus / total:.0f} %" if total else "—",
        })

        if total and exclus == total:
            st.warning(f"`{serie.cle}` n'a plus aucun jour à analyser.",
                       icon=":material/warning:")

    if lignes:
        st.dataframe(pd.DataFrame(lignes), width="stretch", hide_index=True)


def _tracer(session):

    teintes = etat.teintes()

    affichees = session.series_affichees()

    courbes = [
        (serie.cle,
         serie.medianes_journalieres(session.date_debut, session.date_fin),
         teintes[serie.cle])
        for serie in affichees
    ]

    if not any(len(valeurs) for _, valeurs, _ in courbes):
        return

    # On grise jusqu'aux bords de ce qui est mesuré : la bande confirme la
    # saisie, même quand la période exclue ouvre ou ferme la série.
    premier, dernier = session.etendue()
    debut = max(session.date_debut or premier, premier)
    fin = min(session.date_fin or dernier, dernier)

    st.subheader("Médianes journalières retenues")

    st.plotly_chart(
        marquer_exclusions(
            tracer.superposer(courbes, ylabel="Variation (unité du fichier)",
                              hauteur=400),
            {s.cle: s.periodes_exclues() for s in affichees},
            debut=debut, fin=fin,
        ),
        width="stretch", config={"displaylogo": False}, key="e3b_figure",
    )

    st.caption(
        "En gris, les périodes exclues ; seules les courbes concernées y sont "
        "interrompues. Le survol donne la date exacte, pour régler une "
        "période au jour près.\n\n"
        "Exclure une période **ne recale pas** la suite de la série : si le "
        "capteur a été déplacé, le décalage se corrige à l'étape 3."
    )

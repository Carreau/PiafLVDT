"""
D'où viennent les fichiers de mesures.

Tout l'accès aux fichiers est enfermé ici, et le reste de l'application ne
manipule que des **chemins**. C'est ce qui permettra de passer de l'exécution
locale, où l'on parcourt les dossiers `data/` du projet, à un hébergement sur
serveur, où l'équipe téléversera ses fichiers : seul ce module changera.

Les deux modes fonctionnent déjà. En local, la liste des dossiers sert de
point de départ ; un fichier déposé dans la zone de téléversement est écrit
dans un dossier temporaire propre à la session et devient un chemin comme un
autre.
"""

import os
import tempfile
from pathlib import Path

import streamlit as st

from amorce import RACINE


# Extensions que `DendroDataset.load` et `catalogue` savent lire.
EXTENSIONS = (".csv", ".txt", ".dat", ".xlsx", ".xls")

_CLE_DEPOT = "piaflvdt_depot"


def dossiers_par_defaut():
    """
    Les dossiers de données du projet.

    Mêmes dossiers que le notebook, pour que les deux interfaces proposent
    les mêmes fichiers.
    """

    return [RACINE / "data", RACINE / "data2", RACINE / "data_fruitiers"]


def fichiers_disponibles(dossiers=None):
    """
    Les fichiers de mesures trouvés dans ces dossiers, triés.
    """

    trouves = []

    for dossier in (dossiers or dossiers_par_defaut()):

        if not dossier.is_dir():
            continue

        for chemin in sorted(dossier.iterdir()):
            if chemin.suffix.lower() in EXTENSIONS:
                trouves.append(chemin)

    return trouves


def libelle(chemin):
    """
    Le nom court d'un fichier, tel qu'on le montre dans une liste.
    """

    chemin = Path(chemin)

    return f"{chemin.parent.name} / {chemin.name}"


def acces_local():
    """
    Vrai si l'utilisateur est devant la machine qui exécute l'application.

    Lire un chemin quelconque ou écrire dans un dossier de la machine n'est
    acceptable que dans ce cas : sur un serveur, ce serait ouvrir le disque du
    serveur à tout visiteur. Le défaut est donc « non », et c'est
    `lancer_application.sh` qui dit « oui ». Un réglage oublié sur un serveur
    n'ouvre ainsi rien.
    """

    return os.environ.get("PIAFLVDT_LOCAL") == "1"


def _dossier_depot():
    """
    Le dossier où atterrissent les fichiers téléversés, propre à la session.

    Un dossier commun à tout le processus mélangerait les visiteurs d'un même
    serveur : deux fichiers de même nom s'y écraseraient, et l'un analyserait
    sans le savoir les mesures de l'autre.

    L'objet `TemporaryDirectory` est rangé dans l'état de la session : le
    dossier disparaît avec elle.
    """

    if _CLE_DEPOT not in st.session_state:
        st.session_state[_CLE_DEPOT] = tempfile.TemporaryDirectory(
            prefix="piaflvdt_", ignore_cleanup_errors=True,
        )

    return Path(st.session_state[_CLE_DEPOT].name)


def _nom_sur(nom):
    """
    Le nom d'un fichier téléversé, réduit à son dernier élément.

    Ce nom est fourni par le navigateur, donc par n'importe qui : avec des
    « ../ », il désignerait un emplacement hors du dossier de dépôt.
    """

    court = Path(str(nom).replace("\\", "/")).name

    if court in ("", ".", "..") or "\0" in court:
        raise ValueError(f"nom de fichier refusé : {nom!r}")

    return court


def enregistrer_televersement(fichier):
    """
    Écrit un fichier téléversé sur le disque et renvoie son chemin.

    L'objet reçu est celui de `st.file_uploader`. Le reste de l'application
    ne voit qu'un chemin, exactement comme pour un fichier choisi dans
    `data/` — c'est tout l'intérêt de passer par ici.
    """

    cible = _dossier_depot() / _nom_sur(fichier.name)

    cible.write_bytes(fichier.getbuffer())

    return cible

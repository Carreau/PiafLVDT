#!/usr/bin/env bash
#
# Lance l'interface web PiafLVDT dans le navigateur.
#
#   ./lancer_application.sh
#
# Le notebook reste disponible en parallèle : les deux interfaces partagent
# les mêmes modules métier et ne se gênent pas.
#
# L'environnement du projet doit être actif (conda « dendro » ou le venv du
# guide d'installation). `app.py` et son thème (.streamlit/config.toml)
# sont à la racine du projet, c'est donc depuis la racine qu'on le lance.

set -euo pipefail

cd "$(dirname "$0")"

if ! python -c "import streamlit" 2>/dev/null; then
    echo "Streamlit n'est pas installé dans l'environnement actif." >&2
    echo "Activez l'environnement du projet, puis :" >&2
    echo "    python -m pip install streamlit plotly" >&2
    exit 1
fi

# Lecture d'un chemin saisi et écriture dans un dossier de la machine : permis
# ici parce que l'utilisateur est devant sa propre machine. Ne pas définir
# cette variable sur un serveur. L'écoute se limite à la machine elle-même.
export PIAFLVDT_LOCAL=1

exec python -m streamlit run app.py --server.address localhost "$@"

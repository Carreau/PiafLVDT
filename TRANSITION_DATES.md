# Dates de croissance : passage à la nouvelle normalisation

Les dates de début et de fin de croissance sont désormais calculées sur
l'amplitude de chaque année. Les dates de l'ancienne méthode restent affichées
et exportées à côté, inchangées, le temps que l'équipe compare.

## Ce qui change

| | Ancienne méthode | Nouvelle méthode, par défaut |
|---|---|---|
| Calcul | valeur / maximum de la série | (valeur − minimum de l'année) / (maximum − minimum de l'année) |
| Seuil de fin à 0,95 | 95 % de la valeur maximale | 95 % de la croissance de l'année |
| Zéro du capteur | déplace les dates | sans effet |
| Plusieurs années | un seul maximum pour toutes | chaque année à part |

Les seuils (0,005 et 0,95) et le lissage sont les mêmes.

## Effet sur les fichiers d'exemple

Sans nettoyage, réglages par défaut, saison 2025.

- **Pêchers, douze séries.** Les débuts sont identiques. Les fins aussi, sauf
  NLAGF3 (jour 321 → 310) et NLT1 (303 → 302).
- **Fichier 450.** « LVDT corrigé » et « Diamètre (mm) » sont le même signal,
  décalé de 10,58 mm. L'ancienne méthode donne 99 à 353 pour l'un, aucun début
  et une fin au jour 284 pour l'autre. La nouvelle donne 105 à 350 pour les
  deux.

## Où lire les deux dates

| | Nouvelle | Ancienne |
|---|---|---|
| Tableau de l'étape 7 | Début, Fin | Ancien début, Ancienne fin, et l'écart en jours |
| Graphiques | tirets verts et rouges | pointillés gris, quand la date diffère |
| Export web | `start`, `stop` | `start_ancienne`, `stop_ancienne` |
| Export notebook | `onset_DOY`, `cessation_DOY` | `onset_DOY_ancienne`, `cessation_DOY_ancienne` |

**Attention :** les colonnes `start`, `stop`, `onset_DOY` et `cessation_DOY`
gardent leur nom mais contiennent maintenant les nouvelles dates. Un script qui
prolonge une ancienne série de résultats doit lire les colonnes `_ancienne`.
Le taux de croissance maximal est, lui aussi, exprimé en part de l'amplitude
de l'année.

## Plan

1. **Maintenant : les deux méthodes côte à côte.** La nouvelle est le défaut.
   Une publication indique laquelle elle emploie.
2. **Comparer sur les campagnes passées.** Relancer les séries déjà publiées
   et relever les écarts de plus de quelques jours. Un grand écart signale en
   général un capteur dont le zéro était loin du début de saison.
3. **Décider.** L'équipe valide la nouvelle méthode, ou demande une
   correction, une fois ces écarts expliqués.
4. **Retirer l'ancienne.** Après cette validation, et quand plus aucune analyse
   en cours ne s'appuie sur elle : supprimer `dates_croissance_ancienne`, ses
   colonnes et la case « Normaliser ». Les anciens résultats restent
   reproductibles avec la version du code antérieure.

## Limites à connaître

- Une année de moins de 30 jours mesurés n'est pas datée.
- Le minimum de l'année peut venir d'une contraction de gel en janvier ou
  février. Il abaisse alors un peu le zéro ; la période d'analyse, à l'étape 2,
  permet de l'écarter.
- Une année interrompue en pleine croissance reçoit tout de même une date de
  fin, tirée du maximum atteint. C'était déjà le cas avant.

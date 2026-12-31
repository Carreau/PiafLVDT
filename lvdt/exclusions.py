"""
Les périodes exclues de l'analyse.

Une panne de capteur, une intervention sur l'arbre, un épisode de gel : ces
journées sont mesurées, mais elles ne disent rien de la croissance. Ce module
porte ce qu'est une période exclue et ce que chaque calcul doit en faire. Il
ne connaît aucune interface, comme `series.py` et `indicateurs.py`.

Trois partis pris.

**Les données ne sont jamais modifiées.** `dataset.data` garde toutes ses
mesures ; l'exclusion s'applique à la lecture. Retirer une période rend donc
exactement la série d'avant, et le nettoyage, qui a besoin de la série
continue pour raccorder les sauts permanents, n'est pas concerné.

**On exclut des journées entières.** Un jour amputé de quelques heures
donnerait une amplitude, un minimum ou une médiane faux sans que rien ne le
signale.

**Une journée exclue est absente, pas nulle.** Aucun indicateur n'y est
fourni, et les écarts d'un jour à l'autre ne sont pas calculés par-dessus le
trou : la croissance de trois semaines ne doit pas être attribuée à un jour.
"""

import copy
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from dendro import dendro


_JOUR = pd.Timedelta(days=1)


@dataclass(frozen=True)
class PeriodeExclue:
    """
    Une période écartée de l'analyse, du premier au dernier jour **inclus**.

    `series` vaut None quand la période concerne toutes les séries, y compris
    celles qui seront chargées plus tard ; sinon, le tuple des clés visées.
    """

    debut: pd.Timestamp
    fin: pd.Timestamp
    motif: str = ""
    series: tuple | None = None

    def __post_init__(self):

        # Des jours, quelle que soit l'heure reçue.
        object.__setattr__(self, "debut", pd.Timestamp(self.debut).normalize())
        object.__setattr__(self, "fin", pd.Timestamp(self.fin).normalize())

        if self.fin < self.debut:
            raise ValueError("la fin de la période précède son début")

    @property
    def borne(self):
        """
        Le minuit qui suit le dernier jour exclu, lui-même non exclu.
        """

        return self.fin + _JOUR

    @property
    def jours(self):

        return (self.borne - self.debut).days

    def concerne(self, cle):

        return self.series is None or cle in self.series


def sans_series(periodes, cles):
    """
    Les périodes, une fois ces séries oubliées.

    Celles qui ne visaient qu'elles disparaissent.
    """

    restantes = []

    for periode in periodes:

        if periode.series is not None:

            visees = tuple(c for c in periode.series if c not in cles)

            if not visees:
                continue

            periode = replace(periode, series=visees)

        restantes.append(periode)

    return restantes


def masque(index, periodes):
    """
    Vrai aux instants exclus.
    """

    index = pd.DatetimeIndex(index)

    exclus = np.zeros(len(index), dtype=bool)

    for periode in periodes:
        exclus |= (index >= periode.debut) & (index < periode.borne)

    return exclus


def _masque_journees(index, periodes, decalage=0):
    """
    Vrai pour les mesures des journées de 24 h qui touchent une période.

    Quand la journée commence à 6 h, une période exclue de minuit à minuit
    entame deux journées, une à chaque bout. On les écarte entières : une
    statistique calculée sur leurs heures restantes serait fausse.
    """

    index = pd.DatetimeIndex(index)

    offset = pd.Timedelta(hours=decalage)
    debuts = (index - offset).normalize() + offset

    exclus = np.zeros(len(index), dtype=bool)

    for periode in periodes:
        exclus |= ((debuts < periode.borne)
                   & (debuts + _JOUR > periode.debut))

    return exclus


def dataset_retenu(serie, decalage=0):
    """
    Le dataset d'une série, sans les journées exclues.

    Sans exclusion, c'est le dataset lui-même. Sinon, une copie légère dont
    seul `data` diffère : toutes ses méthodes de calcul journalier s'y
    appliquent telles quelles.
    """

    periodes = serie.periodes_exclues()

    if not periodes:
        return serie.dataset

    donnees = serie.dataset.data
    donnees = donnees[~_masque_journees(donnees.index, periodes, decalage)]

    if donnees[serie.colonne].dropna().empty:
        raise ValueError("toutes les mesures de cette série sont exclues")

    retenu = copy.copy(serie.dataset)
    retenu.data = donnees
    # La copie est superficielle : elle partagerait le cache de l'original,
    # et y rangerait des indicateurs calculés sur des données tronquées.
    retenu._dendro_cache = {}

    return retenu


def retirer_journees(table, periodes, decalage=0):
    """
    Un tableau journalier, sans les lignes des journées exclues.
    """

    if not periodes:
        return table

    return table[~_masque_journees(table.index, periodes, decalage)]


# -- écophysiologie ---------------------------------------------------------

class _DendroAvecExclusions(dendro):
    """
    Les indicateurs de Feuer et al., sur une série à périodes exclues.

    `dendro` comble les trous par la dernière valeur connue. Sur une période
    exclue, cela fausserait trois choses, corrigées ici sans toucher au code
    de référence :

    - la moyenne sur 24 h mêlerait, aux bords, des mesures et des valeurs
      inventées. Un palier posé sur un maximum de la nuit suffirait à relever
      GRO, donc TWD, pour toute la suite : on ne garde la tendance que là où
      sa fenêtre est entièrement mesurée ;
    - GRO resterait plat puis sauterait d'un coup. La vitesse, qui est une
      pente, est donc estimée sur un GRO interpolé au travers du trou, et
      seulement entre la première et la dernière mesure retenues : un palier
      ajouté au bout de la série la diviserait par deux à son voisinage ;
    - Ω compterait chaque jour exclu comme un jour sans expansion.

    TREX n'a pas besoin de correction : le déficit étant figé, le compteur
    est suspendu pendant la période et reprend ensuite.
    """

    def __init__(self, donnees, periodes, points_per_day):

        self._periodes = periodes

        super().__init__(
            donnees.mask(masque(donnees.index, periodes)),
            units="um", metric="diameter", points_per_day=points_per_day,
        )

        # Un capteur qui tombe en panne se tait souvent ensuite. Les mesures
        # manquantes qui touchent une période exclue la prolongent : sinon la
        # dernière valeur d'avant la panne y serait reportée.
        vides = self.na_flags
        blocs = (vides != vides.shift()).cumsum()
        exclus = pd.Series(masque(vides.index, periodes), index=vides.index)

        self._absents = vides & exclus.groupby(blocs).transform("any")

        # La moyenne sur 24 h n'est pas entièrement mesurée à moins d'une
        # demi-journée d'un trou.
        demi = self.points_per_day // 2

        self._incertains = self._absents.astype(float).rolling(
            2 * demi + 1, center=True, min_periods=1).max() > 0

    def trend(self):

        return super().trend().mask(self._incertains)

    def GRO(self, trend=True):

        return (super().GRO(trend).mask(self._incertains)
                .interpolate(method="time", limit_area="inside"))

    def GRO_rate(self, days_in_window=45, trend=True):

        gro = self.GRO(trend).dropna()

        vitesse = savgol_filter(
            gro, window_length=int(self.points_per_day * days_in_window),
            polyorder=1, deriv=1,
        ) * self.points_per_day

        return pd.Series(vitesse, index=gro.index,
                         name="GRO_rate").reindex(self.data.index)

    def omega(self, days_in_window=45):

        journalier = self.data.resample("1D").first().ffill()
        journalier = journalier.mask(self._absents.resample("1D").min())

        return journalier.rolling(
            window=f"{int(days_in_window)}D", center=True,
        ).apply(self.fraction_of_expanding_days)

    def fraction_of_expanding_days(self, data_segment):
        """
        Comme la référence, sans compter les jours dont la veille est exclue.

        La référence divise par le nombre de jours de la fenêtre, dont le
        premier n'a jamais de veille : d'où le « + 1 », qui redonne le même
        résultat quand rien ne manque.
        """

        ecarts = data_segment.diff()

        return (ecarts > 0).sum() / (ecarts.notna().sum() + 1)

    def vider_exclusions(self, table):
        """
        Le tableau des indicateurs, sans valeur sur les périodes exclues.

        GRO et TWD perdent aussi les 12 heures qui les bordent.
        """

        table = table.astype(float)
        table.loc[masque(table.index, self._periodes)] = np.nan

        if "GRO" in table.columns:
            table["GRO"] = table["GRO"].mask(self._incertains)

        return table


def objet_dendro(serie):
    """
    L'objet qui calcule les indicateurs écophysiologiques d'une série.

    Sans exclusion, c'est celui du dataset, à l'identique.
    """

    periodes = serie.periodes_exclues()

    if not periodes:
        return serie.dataset.get_series(serie.colonne)

    donnees = serie.dataset.data[serie.colonne]

    if donnees[~masque(donnees.index, periodes)].dropna().empty:
        raise ValueError("toutes les mesures de cette série sont exclues")

    return _DendroAvecExclusions(donnees, periodes,
                                 serie.dataset.points_per_day)


# -- lissage GAM ------------------------------------------------------------

def ajuster_gam(serie, valeurs, n_splines=None, year=None):
    """
    Ajuste le GAM d'une série, en tenant compte de ses périodes exclues.

    `evaluate_gcv_pygam2` numérote les jours **disponibles** : 0, 1, 2… Un
    mois exclu y deviendrait un seul pas, et toute la croissance de ce mois
    celle d'une journée. La dérivée y culminerait, et le début de croissance
    avec elle. On ajuste donc sur le vrai numéro de jour, puis on prédit
    **tous** les jours : la courbe rendue est au pas d'un jour, et la dérivée
    calculée en aval reste par jour.

    Sur une période exclue, la courbe est ainsi une interpolation du modèle.
    Le tracé et l'étape des dates le signalent.
    """

    if year is not None:
        valeurs = valeurs[valeurs.index.year == year]

    # Une période qui ne retire aucune mesure entre le premier et le dernier
    # jour ajustés ne doit rien changer à l'ajustement.
    if len(valeurs):
        mesures = serie.dataset.data[serie.colonne].loc[
            valeurs.index[0]:valeurs.index[-1]].dropna()
        troue = masque(mesures.index, serie.periodes_exclues()).any()
    else:
        troue = False

    if not troue:
        return serie.dataset.evaluate_gcv_pygam2(
            x=valeurs.index, y=valeurs.values, n_splines=n_splines, year=year,
        )

    from gcv_pygam import evaluate_gcv_pygam2

    jours = (valeurs.index - valeurs.index[0]).days.to_numpy()

    ajustement = evaluate_gcv_pygam2(
        valeurs.index, valeurs.values, n_splines=n_splines, x_model=jours,
    )

    tous = np.arange(jours[-1] + 1)

    ajustement.update(
        year=year,
        x=pd.date_range(valeurs.index[0], valeurs.index[-1],
                        freq="D").to_numpy(),
        x_model=tous,
        smoothed=ajustement["model"].predict(tous.reshape(-1, 1)),
    )

    return ajustement


def jour_exclu(date, periodes):
    """
    Vrai si cette date tombe dans une période exclue.
    """

    return bool(masque([pd.Timestamp(date)], periodes)[0])


# -- bilan et export --------------------------------------------------------

def part_exclue(serie, debut=None, fin=None):
    """
    Les jours mesurés sur la fenêtre d'analyse, et ceux qui sont exclus.

    Returns
    -------
    (int, int)
        Nombre de jours exclus, nombre de jours mesurés.
    """

    mesures = serie.dataset.data[serie.colonne].loc[debut:fin].dropna()
    jours = mesures.index.normalize().unique()

    return int(masque(jours, serie.periodes_exclues()).sum()), len(jours)


def en_tableau(periodes):
    """
    Les périodes d'une série, dans la forme écrite à l'export.
    """

    return pd.DataFrame([
        {"start": f"{p.debut:%Y-%m-%d}", "stop": f"{p.fin:%Y-%m-%d}",
         "days": p.jours, "reason": p.motif}
        for p in periodes
    ])

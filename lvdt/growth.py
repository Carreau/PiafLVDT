import pandas as pd 
import os
'''def get_dates_of_growth_start_and_stop(splines, names, years,
                                       start_threshold=0.005,
                                       stop_threshold=0.95,
                                       DOY_start_min=80,
                                       r_th = None,
                                       growth_th = None):
    """Return the dates of growth onset and cessation.

    Paramters
    ---------
    - splines : dictionary
        A dictionary of dictionary with the smoothing splines
        computed from normalized daily median.
        The top-level dictionary has years as keys.
        The embedded dictionary has names as keys.
        spline = splines[year][name]

    Returns
    -------
    
    """
    start_stop_times_dict = {}
    for year in years:
        print(year)
        start_stop_times_dict[year] = {}
        for name in names:
            #print(name)
            spline_data = splines[year][name]
            if spline_data is not None:

                spline = spline_data["spline"]

                dspline = spline.spline.derivative(1)
                ddspline = spline.spline.derivative(2)

                start_solutions = dspline.solve(r_th)
                t_start = [sol for sol in start_solutions
                           if sol >= DOY_start_min and ddspline(sol) > 0]
                if t_start:
                    start_time = t_start[0]
                    if ddspline(start_time) < 0:
                        print(name)
                        print(start_time)
                        print(ddspline(start_time))
                else:
                    start_time = None
                stop_solutions = spline.spline.solve(growth_th)
                t_stop = [sol for sol in stop_solutions
                          if sol >= DOY_start_min and dspline(sol) > 0]
                if t_stop:
                    stop_time = t_stop[0]
                else:
                    stop_time = None
            else:
                start_time = None
            start_stop_times_dict[year][name] = {"start": start_time,
                                                 "stop": stop_time}
    return start_stop_times_dict'''

#Quand la croissance du tronc commence-t-elle et quand s'arrête-t-elle au cours de l'année ?
def get_dates_of_growth_start_and_stop(
    splines,
    years,
    start_threshold=0.005,
    stop_threshold=0.95,
    DOY_start_min=80,
):

    start_stop_times_dict = {}

    for year in years:

        # -----------------------------
        # CAS 1 : dict multi-année
        # -----------------------------
        if isinstance(splines, dict) and year in splines:
            spline = splines[year]

        # -----------------------------
        # CAS 2 : déjà une seule année
        # -----------------------------
        elif isinstance(splines, dict) and "spline" in splines:
            spline = splines

        else:
            spline = None

        # -----------------------------
        # sécurité
        # -----------------------------
        if spline is None:
            start_stop_times_dict[year] = {
                "start": None,
                "stop": None
            }
            continue

        cspline = spline["spline"]
        dspline = cspline.spline.derivative(1)
        ddspline = cspline.spline.derivative(2)

        # onset
        start_solutions = dspline.solve(start_threshold)
        t_start = [
            sol for sol in start_solutions
            if sol >= DOY_start_min and ddspline(sol) > 0
        ]
        start_time = t_start[0] if t_start else None

        # stop
        stop_solutions = cspline.spline.solve(stop_threshold)
        t_stop = [
            sol for sol in stop_solutions
            if sol >= DOY_start_min and dspline(sol) > 0
        ]
        stop_time = t_stop[0] if t_stop else None

        start_stop_times_dict[year] = {
            "start": start_time,
            "stop": stop_time
        }

    return start_stop_times_dict



import pandas as pd
import numpy as np
import os


def normalize_daily_series(daily_data):
    """
    Normalise une série journalière par son maximum.

    C'est la normalisation attendue par la branche GAM : les seuils
    `stop_threshold` de `get_dates_of_growth_start_and_stop_pygam` comparent
    directement `y_pred` à une fraction de 1, ce qui n'a de sens que sur une
    série ramenée à un maximum unitaire.

    Parameters
    ----------
    daily_data : pandas.Series
        Série journalière (typiquement les médianes).

    Returns
    -------
    pandas.Series
        Série divisée par son maximum. Renvoyée telle quelle si le maximum
        est nul ou non fini, pour éviter une division qui produirait des NaN.
    """

    maximum = daily_data.max()

    if not np.isfinite(maximum) or maximum == 0:
        return daily_data

    return daily_data / maximum


# En dessous, une année n'est pas rapportée à son amplitude : quelques jours de
# janvier, étirés de 0 à 1, passeraient pour une saison de croissance.
JOURS_MINIMUM_PAR_ANNEE = 30


def rapporter_a_l_amplitude(courbe, mesures):
    """
    Ramène chaque année d'une courbe entre 0 et 1, sur l'amplitude mesurée.

    0 est le minimum des mesures de l'année, 1 leur maximum : 0,95 y désigne
    95 % de la croissance de l'année, où que soit le zéro du capteur. Diviser
    par le seul maximum, l'ancienne méthode, n'a ce sens que si la série part
    de zéro : posé à 10 000 µm, un arbre qui grandit de 3 000 µm « finit »
    après 78 % de sa croissance.

    Une année sans amplitude, ou qui compte moins de
    `JOURS_MINIMUM_PAR_ANNEE` jours mesurés, donne des NaN, donc aucune date.

    Parameters
    ----------
    courbe : pandas.Series
        Le lissage, indexé par date.
    mesures : pandas.Series
        Les médianes journalières qu'il ajuste, dans la même unité.
    """

    annees = courbe.index.year
    par_an = mesures.groupby(mesures.index.year)

    minimum = annees.map(par_an.min()).to_numpy(dtype=float)
    maximum = annees.map(par_an.max()).to_numpy(dtype=float)

    amplitude = maximum - minimum
    amplitude[annees.map(par_an.count()) < JOURS_MINIMUM_PAR_ANNEE] = np.nan
    amplitude[~(amplitude > 0)] = np.nan

    return (courbe - minimum) / amplitude


def courbe_rapportee(serie):
    """
    Le lissage d'une série, chaque année ramenée entre 0 et 1.

    Aucun modèle n'est réajusté. Multiplier une série par une constante, ou la
    décaler, multiplie ou décale son lissage d'autant : on défait donc la
    division par le maximum, puis on rapporte la courbe à l'amplitude de
    chaque année. Un seul ajustement sert ainsi aux deux méthodes.
    """

    mesures = serie.serie_journaliere
    echelle = 1.0

    if serie.normalisee:
        maximum = mesures.max()
        # Le cas où `normalize_daily_series` rend la série telle quelle.
        if np.isfinite(maximum) and maximum != 0:
            echelle = maximum

    courbe = pd.Series(
        serie.ajustement["smoothed"],
        index=pd.DatetimeIndex(serie.ajustement["x"]),
    )

    return rapporter_a_l_amplitude(courbe * echelle, mesures)


def _par_annee(courbe):
    """
    Les années d'une courbe rapportée, chacune à part.

    La courbe change d'échelle chaque 1er janvier : dérivée d'un seul tenant,
    ce saut y ferait une fausse pointe de croissance.
    """

    return {
        int(an): morceau
        for an, morceau in courbe.groupby(courbe.index.year)
        if len(morceau) > 1
    }


def taux_par_annee(courbe):
    """
    Taux de croissance d'une courbe rapportée, par jour, année par année.
    """

    return pd.concat([
        pd.Series(derivee_par_jour(morceau, morceau.index),
                  index=morceau.index)
        for morceau in _par_annee(courbe).values()
    ])


def couper_aux_annees(courbe):
    """
    La même courbe, interrompue entre deux années, pour le tracé.

    Sans coupure, le retour à zéro du 1er janvier se lirait comme une chute
    du diamètre.
    """

    debuts = pd.DatetimeIndex([
        morceau.index[0] for _, morceau in
        list(courbe.groupby(courbe.index.year))[1:]
    ])
    coupures = pd.Series(np.nan, index=debuts - pd.Timedelta(seconds=1))

    return pd.concat([courbe, coupures]).sort_index()


def dater_croissance(serie, **seuils):
    """
    Range sur une série ses dates de croissance, selon les deux méthodes.

    - `dates_croissance` : la méthode par défaut, chaque année rapportée à son
      amplitude ;
    - `dates_croissance_ancienne` : la série divisée par son maximum, pour
      rester comparable aux résultats d'avant janvier 2027. None si le
      lissage n'a pas été normalisé : le seuil de fin n'y aurait pas de sens.

    `seuils` est transmis tel quel aux deux. Voir TRANSITION_DATES.md.
    """

    ancienne = pd.Series(
        serie.ajustement["smoothed"],
        index=pd.DatetimeIndex(serie.ajustement["x"]),
    )
    annees = [int(an) for an in sorted(ancienne.index.year.unique())]
    par_annee = _par_annee(courbe_rapportee(serie))

    serie.dates_croissance = {
        an: {"start": None, "stop": None} for an in annees
    }

    for an, courbe in par_annee.items():
        serie.dates_croissance.update(
            get_dates_of_growth_start_and_stop_pygam(
                courbe, courbe.to_numpy(), [an], **seuils
            )
        )

    serie.dates_croissance_ancienne = (
        get_dates_of_growth_start_and_stop_pygam(
            ancienne, ancienne.to_numpy(), annees, **seuils
        ) if serie.normalisee else None
    )

    # Une année sans amplitude n'a pas de taux maximal.
    resumes = [
        growth_rate_summary_pygam(courbe, courbe.to_numpy(), [an])
        for an, courbe in par_annee.items() if courbe.notna().any()
    ]

    serie.resume_croissance = pd.concat(
        resumes, ignore_index=True) if resumes else None


def ecart_en_jours(serie, annee, borne):
    """
    Date par défaut moins ancienne date, en jours. None si l'une manque.
    """

    nouvelle = (serie.dates_croissance or {}).get(annee, {}).get(borne)
    ancienne = (serie.dates_croissance_ancienne or {}).get(annee, {}).get(borne)

    if nouvelle is None or ancienne is None:
        return None

    return int(nouvelle) - int(ancienne)


def derivee_par_jour(valeurs, index):
    """
    Dérivée d'une courbe journalière, par jour réellement écoulé.

    `np.gradient(valeurs)` seul dérive par ligne : après un trou de 30 jours,
    il attribuerait à un seul jour la croissance de tout le mois.
    """

    index = pd.DatetimeIndex(index)

    return np.gradient(
        np.asarray(valeurs), (index - index[0]) / pd.Timedelta(days=1)
    )


def growth_rate_summary_pygam(daily_data, y_pred, years):
    """
    Taux de croissance maximal et jour du maximum, par année.

    Reprend le calcul mené à la main dans les notebooks : dérivée de la courbe
    GAM, puis maximum annuel.

    Returns
    -------
    pandas.DataFrame
        Colonnes `Year`, `Maximum growth rate`, `Day of maximum growth`.
    """

    growth_rate = derivee_par_jour(y_pred, daily_data.index)

    data = pd.DataFrame({
        "date": daily_data.index,
        "growth_rate": growth_rate
    })

    data["year"] = data["date"].dt.year
    data["DOY"] = data["date"].dt.dayofyear

    rows = []

    for year in years:

        year_data = data[data["year"] == year]

        if year_data.empty:
            continue

        idx_max = year_data["growth_rate"].idxmax()

        rows.append({
            "Year": year,
            "Maximum growth rate": round(
                year_data.loc[idx_max, "growth_rate"], 4
            ),
            "Day of maximum growth": int(
                year_data.loc[idx_max, "DOY"]
            )
        })

    return pd.DataFrame(rows)


def get_dates_of_growth_start_and_stop_pygam(
    daily_data,
    y_pred,
    years,
    start_threshold=0.005,
    stop_threshold=0.95,
    DOY_start_min=80,
    edge_margin_days=0,
):
    """
    Dates de début et de fin de croissance à partir d'un ajustement GAM.

    Parameters
    ----------
    edge_margin_days : int, default 0
        Nombre de jours écartés au début de la fenêtre analysée, pour chaque
        année, avant de chercher le début de croissance.

        Ce garde-fou existe parce que `DOY_start_min` est inopérant dès que la
        série a déjà été tronquée plus tard que lui : après un retrait de la
        période de gel au 1er avril (jour 91), un `DOY_start_min` de 80 ne
        filtre rien et le début détecté est le premier jour disponible, qui
        est un artefact de bord du GAM et non une détection.

        La valeur 0 reproduit le comportement historique.
    """

    # ---------------------------------
    # Dérivée de la courbe GAM
    # ---------------------------------
    growth_rate = derivee_par_jour(y_pred, daily_data.index)

    # ---------------------------------
    # Préparation des données
    # ---------------------------------
    data = pd.DataFrame({
        "date": daily_data.index,
        "y_pred": y_pred,
        "growth_rate": growth_rate
    })

    data["year"] = data["date"].dt.year
    data["DOY"] = data["date"].dt.dayofyear

    start_stop_times_dict = {}

    for year in years:

        year_data = data[
            (data["year"] == year) &
            (data["DOY"] >= DOY_start_min)
        ].copy()

        # On écarte les premiers jours de la fenêtre réellement disponible,
        # là où la dérivée du GAM est peu fiable.
        if edge_margin_days > 0 and not year_data.empty:

            first_DOY = year_data["DOY"].iloc[0]

            year_data = year_data[
                year_data["DOY"] >= first_DOY + edge_margin_days
            ]

        if year_data.empty:
            start_stop_times_dict[year] = {
                "start": None,
                "stop": None
            }
            continue

        # ---------------------------------
        # START : dérivée > start_threshold
        # ---------------------------------
        start_data = year_data[
            year_data["growth_rate"] > start_threshold
        ]

        if not start_data.empty:
            start_time = start_data["DOY"].iloc[0]
        else:
            start_time = None

        # ---------------------------------
        # STOP : courbe GAM > stop_threshold
        # ---------------------------------
        stop_data = year_data[
            (year_data["y_pred"] >= stop_threshold) &
            (year_data["growth_rate"] > 0)
        ]

        if not stop_data.empty:
            stop_time = stop_data["DOY"].iloc[0]
        else:
            stop_time = None

        # ---------------------------------
        # Résultat
        # ---------------------------------
        start_stop_times_dict[year] = {
            "start": start_time,
            "stop": stop_time
        }

    return start_stop_times_dict


def put_start_stop_dates_in_dataframe(start_stop_dates_dict, name_col="name"):
    """
    The input dictionary should be of the form:
    dict[name] = {'start':start, 'stop':stop}

    `name_col` nomme la première colonne : « name » pour un dictionnaire
    indexé par capteur, « year » pour un dictionnaire indexé par année.
    """
    dict_out = {name_col: [], 'onset_DOY': [], 'cessation_DOY': []}
    for name, name_dict in start_stop_dates_dict.items():
        dict_out[name_col].append(name)
        start, stop = name_dict['start'], name_dict['stop']
        if start is not None:
            start = int(name_dict['start'])
        if stop is not None:
            stop = int(name_dict['stop'])
        dict_out['onset_DOY'].append(start)
        dict_out['cessation_DOY'].append(stop)
    df = pd.DataFrame(dict_out)
    return df


import os

def write_start_stop_dates_in_csv(start_stop_dates_dict, target_folder,
                                  multiyear=False,
                                  file_name="growth_onset_cessation.csv",
                                  anciennes=None):
    """
    The input dictionary should be of the form:
    dict[year][name] = {'start':start, 'stop':stop}

    `file_name` nomme le fichier écrit en mode non-multiyear. Le mode
    multiyear écrit un fichier par année et l'ignore.

    `anciennes`, de même forme, ajoute les dates de l'ancienne normalisation
    dans des colonnes suffixées `_ancienne`.
    """

    # Crée le dossier s'il n'existe pas
    os.makedirs(target_folder, exist_ok=True)

    if multiyear:
        for year, yearly_dict in start_stop_dates_dict.items():
            df = put_start_stop_dates_in_dataframe(yearly_dict)
            nom_annuel = f"growth_onset_cessation_{year}.csv"
            df.to_csv(os.path.join(target_folder, nom_annuel),
                      sep=';', index=False)
    else:
        # La forme simple (branche GAM) est indexée par année : la première
        # colonne porte l'année, pas un nom de capteur.
        df = put_start_stop_dates_in_dataframe(start_stop_dates_dict,
                                               name_col="year")

        if anciennes is not None:
            avant = put_start_stop_dates_in_dataframe(anciennes,
                                                      name_col="year")
            df = df.merge(avant, on="year", how="left",
                          suffixes=("", "_ancienne"))

        df.to_csv(os.path.join(target_folder, file_name),
                  sep=';', index=False)
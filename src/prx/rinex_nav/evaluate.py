import logging
from enum import Enum, IntEnum
from functools import lru_cache
from typing import NamedTuple

import pandas as pd
import numpy as np
from pathlib import Path
import scipy
from joblib import Parallel, delayed
import polars as pl
from prx import util
from prx import constants
from prx.constants import cMetersPerKilometer
from prx.rinex_nav.parser import edf
from prx.util import (
    timeit,
    try_repair_with_gfzrnx,
    timedelta_2_seconds,
    compute_gps_utc_leap_seconds,
)
from prx.rinex_nav import parser

log = logging.getLogger(__name__)

TIMESCALE_TO_WEEK_FIELD = {
    "GPST": edf.GPSWeek,
    "GST": edf.GALWeek,
    "BDT": edf.BDTWeek,
    "SBAST": edf.GPSWeek,
    "QZSST": edf.GPSWeek,
    "IRNSST": edf.GPSWeek,
}

CONSTELLATION_TO_ORBIT_TYPE = {
    "C": "kepler",
    "G": "kepler",
    "E": "kepler",
    "J": "kepler",
    "S": "sbas",
    "R": "glonass",
    "I": "irnss",
}

records_schema = {
    "sv": pl.String,
    "constellation": pl.String,
    "ephemeris_reference_time_isagpst": pl.Duration("ns"),
    "clock_reference_time_isagpst": pl.Duration("ns"),
    "fnav_or_inav": pl.Int32,
    "ephemeris_hash": pl.Int64,
    "TransTime": pl.Int64,
}

class FnavOrInav(IntEnum):
    FNAV = 1
    INAV = 2
    NOT_GALILEO = 3

def set_time_of_validity(df: pl.DataFrame):
    def validity_bound(i: int) -> pl.Expr:  # 0: start, 1: end
        expr = pl.when(False).then(None)
        for (
            constellation,
            interval,
        ) in constants.constellation_2_ephemeris_validity_interval.items():
            expr = expr.when(pl.col("constellation") == constellation).then(interval[i])
        return expr

    df = df.with_columns(
        validity_start=pl.col("ephemeris_reference_time_isagpst") + validity_bound(0),
        validity_end=pl.col("ephemeris_reference_time_isagpst") + validity_bound(1),
    )
    return df


@timeit
def augment_records(df: pl.DataFrame):
    df = df.with_columns(
        time_scale=pl.col("constellation").replace_strict(
            constants.constellation_2_system_time_scale
        )
    )
    # Keep only SBAS ephemerides with low URA, these are based on SBAS message type 9, while those with large URA are
    # based on message type 17 which only contains almanac-like coarse satellite position estimates.
    keep = (~(pl.col("constellation") == "S")) | (
        pl.col(edf.URA) < constants.cSbasURALimit
    )
    df = df.filter(keep)
    # Compute ephemeris and clock offset reference times
    time_range = (df["time"].min(), df["time"].max())
    ls_start = compute_gps_utc_leap_seconds(
        time_range[0].year, time_range[0].timetuple().tm_yday
    )
    ls_end = compute_gps_utc_leap_seconds(
        time_range[1].year, time_range[1].timetuple().tm_yday
    )
    assert ls_start == ls_end, (
        "Not ready to handle leap seconds within set of ephemerides."
    )
    leap_seconds = ls_start
    df = df.with_columns(
        time_scale=pl.col("constellation").replace_strict(
            constants.constellation_2_system_time_scale
        )
    )
    df = df.with_columns(
        ephemeris_reference_time_system_time=pl.when(
            # For SBAS and GLONASS there are no separate ephemeris reference time fields
            pl.col("time_scale").is_in(["GLONASST", "SBAST"])
        )
        .then(pl.col("time"))
        .otherwise(
            pl.coalesce(
                [
                    pl.when(pl.col("time_scale") == time_scale).then(
                        pl.lit(
                            constants.system_time_scale_rinex_utc_epoch[time_scale]
                        ).cast(pl.Datetime("ns"))
                        + pl.duration(
                            seconds=pl.col(week_column) * constants.cSecondsPerWeek
                            + pl.col(edf.t_oe),
                            time_unit="ns",
                        )
                    )
                    for time_scale, week_column in TIMESCALE_TO_WEEK_FIELD.items()
                ]
            )
        ),
        SVclockDrift=pl.when(pl.col("time_scale").is_in(["GLONASST", "SBAST"]))
        # The first derivative of the clock offset is in a different field for SBAS and GLONASS than for the other
        # constellations
        .then(pl.col(edf.SVrelFreqBias))
        .otherwise(pl.col(edf.SVclockDrift)),
        # And the second derivative is zero, i.e. the constellation ground segment uses a first-order clock model
        SVclockDriftRate=pl.when(pl.col("time_scale").is_in(["GLONASST", "SBAST"]))
        .then(pl.lit(0.0))
        .otherwise(pl.col(edf.SVclockDriftRate)),
        clock_offset_reference_time_system_time=pl.col("time"),
        # To make this a bit less confusing, also add a column with the clock offset intersect
        SVclockBias=pl.col(edf.SVclockBias),
    )
    df = df.with_columns(
        time_scale_integer_second_offset_wrt_gpst=pl.when(pl.col("time_scale") == "BDT")
        .then(pl.duration(seconds=-14, time_unit="ns"))
        .when(pl.col("time_scale") == "GLONASST")
        .then(pl.duration(seconds=-leap_seconds, time_unit="ns"))
        .otherwise(pl.duration(seconds=0, time_unit="ns"))
    )

    df = df.with_columns(
        ephemeris_reference_time_isagpst=pl.col("ephemeris_reference_time_system_time")
        - pl.col("time_scale_integer_second_offset_wrt_gpst")
    )
    df = df.with_columns(
        clock_reference_time_isagpst=pl.col("clock_offset_reference_time_system_time")
        - pl.col("time_scale_integer_second_offset_wrt_gpst")
    )
    df = df.with_columns(
        orbit_type=pl.col("constellation").replace_strict(CONSTELLATION_TO_ORBIT_TYPE)
    )

    df = set_time_of_validity(df)
    df = compute_gal_inav_fnav_indicators(df)
    df = df.with_columns(
        frequency_slot=pl.when(pl.col("constellation") == "R")
        .then(pl.col(edf.FreqNum))
        .otherwise(1)
        .cast(int)
    )
    df = df.with_columns(ephemeris_hash=df.hash_rows().cast(pl.String))
    df = df.with_columns(
        [
            pl.when(pl.col("constellation").is_in(["R", "S"]))
            .then(pl.col(c) * cMetersPerKilometer)
            .otherwise(pl.col(c))
            .alias(c)
            for c in [
                edf.X,
                edf.dX,
                edf.dX2,
                edf.Y,
                edf.dY,
                edf.dY2,
                edf.Z,
                edf.dZ,
                edf.dZ2,
            ]
        ]
    )
    return df


class NavFile(NamedTuple):
    records: pl.DataFrame
    header: dict
    source: Path
    ionospheric_corr_GPS: list


@lru_cache
def cached_load(rinex_file_path: Path, file_hash: str) -> NavFile:
    try_repair_with_gfzrnx(rinex_file_path)
    header, df = parser.parse(rinex_file_path)
    df = augment_records(df)
    gpsa = [
        cor["parameters"]
        for cor in header["iono_corrections"]
        if cor["correction_type"] == "GPSA"
    ][0]
    gpsb = [
        cor["parameters"]
        for cor in header["iono_corrections"]
        if cor["correction_type"] == "GPSB"
    ][0]
    return NavFile(
        source=rinex_file_path,
        header=header,
        records=df,
        ionospheric_corr_GPS=gpsa + gpsb,
    )


@timeit
def parse_rinex_nav_file(rinex_file: Path) -> NavFile:
    t0 = pd.Timestamp.now()
    file_content_hash = util.hash_of_file_content(rinex_file)
    hash_time = pd.Timestamp.now() - t0
    if hash_time > pd.Timedelta(seconds=1):
        log.info(
            f"Hashing file content took {hash_time}, we might want to partially hash the file"
        )
    return cached_load(rinex_file, file_content_hash)


def time_scale_integer_second_offset_wrt_gpst(
    time_scale: str, utc_gpst_leap_seconds: int = None
):
    if time_scale in ["GPST", "SBAST", "QZSST", "IRNSST", "GST"]:
        return pl.duration(seconds=0)
    if time_scale == "BDT":
        return pl.duration(seconds=-14)
    if time_scale == "GLONASST":
        assert utc_gpst_leap_seconds is not None, (
            "Need GPST-UTC leap seconds to compute GLONASST integer second offset w.r.t. GPST"
        )
        return pl.duration(seconds=-utc_gpst_leap_seconds)
    raise AssertionError(f"Unexpected time scale: {time_scale}")


def glonass_xdot_rtklib(x: pl.DataFrame, acc_sun_moon: pl.DataFrame):
    p = x.select(["X", "Y", "Z"])
    v = x.select(["dX", "dY", "dZ"])
    GM_e = 398600.4418 * 1e9
    R_e = 6378136.0
    J_2 = 1.0826257 * 1e-3
    omega_e = 7.292115 * 1e-5
    xdot = x.clone().with_columns(
        X=v["dX"],
        Y=v["dY"],
        Z=v["dZ"],
    )
    r = np.linalg.norm(p.to_numpy(), axis=1)
    # How
    # https://github.com/tomojitakasu/RTKLIB/blob/71db0ffa0d9735697c6adfd06fdf766d0e5ce807/src/ephemeris.c#L261
    # computes it:
    a = 1.5 * J_2 * GM_e * (R_e**2 / r**5)
    b = 5 * p["Z"].to_numpy() ** 2 / r**2
    c = -GM_e / r**3 - a * (1 - b)
    xdot = xdot.with_columns(
        dX = (
        (c + omega_e**2) * p["X"]
        + 2 * omega_e * v["dY"]
        + acc_sun_moon["dX2"]
    ),
        dY = (
        (c + omega_e**2) * p["Y"]
        - 2 * omega_e * v["dX"]
        + acc_sun_moon["dY2"]
    ),
        dZ = (c - 2 * a) * p[ "Z"] + acc_sun_moon["dZ2"]
    )
    return xdot


def glonass_xdot_montenbruck(x, acc_sun_moon):
    p = x[["X", "Y", "Z"]]
    v = x[["dX", "dY", "dZ"]]
    GM_e = 398600.4418 * 1e9
    R_e = 6378136.0
    J_2 = 1.0826257 * 1e-3
    omega_e = 7.292115 * 1e-5
    xdot = x.copy() * np.nan
    xdot[["X", "Y", "Z"]] = x[["dX", "dY", "dZ"]]
    r = np.linalg.norm(p.to_numpy(), axis=1)
    # How Montenbruck, 2017, Handbook of GNSS, section 3.3.3 computes it:
    c1 = -GM_e / r**3
    c2 = -(3 / 2) * J_2 * GM_e * (R_e**2 / r**5) * (1 - (5 * p.loc[:, "Z"] ** 2) / r**2)
    xdot.loc[:, "dX"] = (
        c1 * p.loc[:, "X"]
        + c2 * p.loc[:, "X"]
        + omega_e**2 * p.loc[:, "X"]
        + 2 * omega_e * v.loc[:, "dY"]
        + acc_sun_moon.loc[:, "dX2"]
    )
    xdot.loc[:, "dY"] = (
        c1 * p.loc[:, "Y"]
        + c2 * p.loc[:, "Y"]
        + omega_e**2 * p.loc[:, "Y"]
        - 2 * omega_e * v.loc[:, "dX"]
        + acc_sun_moon.loc[:, "dY2"]
    )
    xdot.loc[:, "dZ"] = (
        c1 * p.loc[:, "Z"] + c2 * p.loc[:, "Z"] + acc_sun_moon.loc[:, "dZ2"]
    )
    return xdot


def sbas_orbit_position_and_velocity(df):
    # Based on Montenbruck, 2017, Handbook of GNSS, section 3.3.3, eq. 3.59
    t_query = df["query_time_wrt_ephemeris_reference_time_s"].values.reshape(-1, 1)
    df[["sat_pos_x_m", "sat_pos_y_m", "sat_pos_z_m"]] = (
        df[["X", "Y", "Z"]].values
        + df[["dX", "dY", "dZ"]].mul(t_query, axis=0).values
        + 0.5 * df[["dX2", "dY2", "dZ2"]].mul(t_query**2, axis=0).values
    )
    df[["sat_vel_x_mps", "sat_vel_y_mps", "sat_vel_z_mps"]] = (
        df[["dX", "dY", "dZ"]].values
        + df[["dX2", "dY2", "dZ2"]].mul(t_query, axis=0).values
    )

    df["relativistic_clock_effect_m"] = 0  # already contained in satellite clock
    return df


def glonass_orbit_position_and_velocity(df):
    # Based on Montenbruck, 2017, Handbook of GNSS, section 3.3.3
    pv = df.select([edf.X, edf.Y, edf.Z, edf.dX, edf.dY, edf.dZ]).rename(
        {edf.X: "X", edf.Y: "Y", edf.Z: "Z",
         edf.dX: "dX", edf.dY: "dY", edf.dZ: "dZ"}
    )
    a = df.select([edf.dX2, edf.dY2, edf.dZ2]).rename(
        {edf.dX2: "dX2", edf.dY2: "dY2", edf.dZ2: "dZ2" }

    )
    t = df["query_time_wrt_ephemeris_reference_time_s"] * 0
    t_query = df["query_time_wrt_ephemeris_reference_time_s"]

    while True:
        # We integrate in fixed steps until the last step, which is the time between the next-to-last integrated state
        # and the query time.
        fixed_integration_time_step = 60
        h = (t_query - t).clip(0, fixed_integration_time_step)
        if (h == 0).all():
            df = df.with_columns(
                sat_pos_x_m=pv["X"],
                sat_pos_y_m=pv["Y"],
                sat_pos_z_m=pv["Z"],
                sat_vel_x_mps=pv["dX"],
                sat_vel_y_mps=pv["dY"],
                sat_vel_z_mps=pv["dZ"],
            relativistic_clock_effect_m = pl.lit(
                0  # already contained in satellite clock
            ))
            return df
        # One step of 4th order Runge-Kutta integration:
        glonass_xdot = glonass_xdot_rtklib
        k1 = glonass_xdot(pv, a)
        k2 = glonass_xdot(pv + k1.select(pl.all() * pl.lit(h/2)), a)
        k3 = glonass_xdot(pv + k2.select(pl.all() * pl.lit(h/2)), a)
        k4 = glonass_xdot(pv + k3.select(pl.all() * pl.lit(h)), a)
        pv = pv + (k1 + 2 * k2 + 2 * k3 + k4).select(pl.all() * pl.lit(h/6))
        t = t + h


def eccentric_anomaly(M, e, tol=1e-5, max_iter=10):
    E = M.copy()
    for iterations in range(0, max_iter):
        delta_E = -(E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E += delta_E
        if np.max(np.abs(delta_E)) < tol and iterations > 1:
            return E

    assert False, f"Eccentric Anomaly may not have converged: delta_E = {delta_E}"


def is_bds_geo(constellation, inclination_rad, semi_major_axis_m):
    # IGSO and MEO satellites have an inclination of 55 degrees, so we can
    # use that as a threshold to distinguish GEO from IGSO satellites.
    # TODO Ok to ignore eccentricity here?
    # From BDS-SIS-ICD-2.0, 2013-12, section 3.1
    inclination_igso_and_meo_rad = util.deg_2_rad(55)
    geo_and_igso_approximate_radius_m = (
        35786 * constants.cMetersPerKilometer + constants.cBdsCgcs2000SmiMajorAxis_m
    )
    meo_approximate_radius_m = (
        21528 * constants.cMetersPerKilometer + constants.cBdsCgcs2000SmiMajorAxis_m
    )
    radius_threshold_m = (
        meo_approximate_radius_m + geo_and_igso_approximate_radius_m
    ) / 2
    inclination_threshold_rad = inclination_igso_and_meo_rad / 2
    is_geo = (
        (semi_major_axis_m > radius_threshold_m)
        & (inclination_rad < inclination_threshold_rad)
        & (constellation == "C")
    )
    return is_geo



def position_in_orbital_plane(eph: pl.DataFrame) -> pl.DataFrame:
    # Semi-major axis
    eph = eph.with_columns((pl.col(edf.sqrtA) ** 2).alias("A"))
    # Computed mean motion
    n_0 = (pl.col("MuEarthIcd_m3ps2") / (pl.col("A") ** 3)).sqrt()
    # Time since ephemeris reference epch
    eph = eph.with_columns(
        pl.col("query_time_wrt_ephemeris_reference_time_s").alias("t_k")
    )
    # Corrected mean motion
    eph = eph.with_columns((n_0 + pl.col(edf.deltaN)).alias("n"))
    # Computed mean anomaly
    M_k = pl.col(edf.M_0) + (pl.col("n") * pl.col("t_k"))
    # Eccentric Anomaly
    eph = eph.with_columns(
        pl.Series(
            "E_k",
            eccentric_anomaly(
                eph.select(M_k.alias("M_k"))["M_k"].to_numpy(),
                eph[edf.e].to_numpy(),
            ),
        )
    )
    # Computed true anomaly
    eph = eph.with_columns(
        (
            2
            * (
                ((1 + pl.col(edf.e)) / (1 - pl.col(edf.e))).sqrt()
                * (pl.col( "E_k") / 2).tan()
            ).arctan()
        ).alias("nu_k")
    )
    # Computed argument of latitude
    eph = eph.with_columns((pl.col("nu_k") + pl.col(edf.omega)).alias("phi_k"))
    # Argument of latitude correction
    delta_u_k = (
        pl.col(edf.C_us) * (2 * pl.col("phi_k")).sin()
        + pl.col(edf.C_uc) * (2 * pl.col("phi_k")).cos()
    )
    # Radius correction
    delta_r_k = (
        pl.col(edf.C_rs) * (2 * pl.col("phi_k")).sin()
        + pl.col(edf.C_rc) * (2 * pl.col("phi_k")).cos()
    )
    # Inclination correction
    delta_i_k = (
        pl.col(edf.C_is) * (2 * pl.col("phi_k")).sin()
        + pl.col(edf.C_ic) * (2 * pl.col("phi_k")).cos()
    )
    # Corrected argument of latitude
    eph = eph.with_columns((pl.col("phi_k") + delta_u_k).alias("u_k"))
    # Corrected radius
    eph = eph.with_columns(
        (pl.col("A") * (1 - pl.col(edf.e) * pl.col("E_k").cos()) + delta_r_k).alias("r_k")
    )
    # Corrected inclination
    eph = eph.with_columns(
        (pl.col(edf.i_0) + pl.col(edf.IDOT) * pl.col("t_k") + delta_i_k).alias("i_k")
    )
    # Satellite positions in the orbital plane
    eph = eph.with_columns((pl.col("r_k") * pl.col("u_k").cos()).alias("x_k"))
    eph = eph.with_columns((pl.col("r_k") * pl.col("u_k").sin()).alias("y_k"))
    # Derivatives for velocity computation, from
    # IS-GPS-200N, Table 20-IV
    eph = eph.with_columns(
        (pl.col( "n") / (1 - pl.col(edf.e) * pl.col("E_k").cos())).alias("dE_k")
    )
    eph = eph.with_columns(
        (
            pl.col("dE_k")
            * (1 - pl.col(edf.e) ** 2).sqrt()
            / (1 - pl.col(edf.e) * pl.col("E_k").cos())
        ).alias("dnu_k")
    )
    eph = eph.with_columns(
        (
            pl.col(edf.IDOT)
            + 2
            * pl.col("dnu_k")
            * (
                pl.col(edf.C_is) * (2.0 * pl.col("phi_k")).cos()
                - pl.col(edf.C_ic) * (2.0 * pl.col("phi_k")).sin()
            )
        ).alias("di_k")
    )
    eph = eph.with_columns(
        (
            pl.col("dnu_k")
            + 2
            * pl.col("dnu_k")
            * (
                pl.col(edf.C_us) * (2.0 * pl.col("phi_k")).cos()
                - pl.col(edf.C_uc) * (2.0 * pl.col("phi_k")).sin()
            )
        ).alias("du_k")
    )
    eph = eph.with_columns(
        (
            (pl.col(edf.e) * pl.col("A") * pl.col("dE_k") * pl.col("E_k").sin())
            + 2
            * pl.col("dnu_k")
            * (
                pl.col(edf.C_rs) * (2.0 * pl.col("phi_k")).cos()
                - pl.col(edf.C_rc) * (2.0 * pl.col("phi_k")).sin()
            )
        ).alias("dr_k")
    )
    eph = eph.with_columns(
        (
            pl.col("dr_k") * pl.col("u_k").cos()
            - pl.col("r_k") * pl.col("du_k") * pl.col("u_k").sin()
        ).alias("dx_k")
    )
    eph = eph.with_columns(
        (
            pl.col("dr_k") * pl.col("u_k").sin()
            + pl.col("r_k") * pl.col("du_k") * pl.col("u_k").cos()
        ).alias("dy_k")
    )
    # We need to know which orbits are Beidou GEOs later on
    eph = eph.with_columns(
        is_bds_geo(eph["constellation"], eph["i_k"], eph["A"]).alias("is_bds_geo")
    )

    # relativistic clock effect
    # Use the formula using osculating parameters, not . See GNSS DATA PROCESSING, Vol 1, ESA, p 105, footnote 17)
    eph = eph.with_columns(
        (
            -2
            * (pl.col("MuEarthIcd_m3ps2") * pl.col("A")).sqrt()
            * pl.col(edf.e)
            * pl.col("E_k").sin()
            / constants.cGpsSpeedOfLight_mps  # not squared, because expressed in meters, not seconds
        ).alias("relativistic_clock_effect_m")
    )
    return eph



def orbital_plane_to_earth_centered_cartesian(eph: pl.DataFrame) -> pl.DataFrame:
    # Corrected longitude of ascending node in ECEF
    eph = eph.with_columns(pl.when(pl.col("is_bds_geo")).then(
        pl.col(edf.Omega_0)
        + pl.col(edf.OmegaDot) - pl.col("t_k")
        - pl.col("OmegaEarthIcd_rps") * pl.col(edf.t_oe)
    ).otherwise(
        pl.col(edf.Omega_0)
        + pl.col(edf.OmegaDot) - pl.col("OmegaEarthIcd_rps") * pl.col("t_k")
        - pl.col("OmegaEarthIcd_rps") * pl.col(edf.t_oe)
    ).alias("Omega_k"))
    eph = eph.with_columns(pl.when(pl.col("is_bds_geo")).then(
        pl.col(edf.OmegaDot)
    ).otherwise(
        + pl.col(edf.OmegaDot) - pl.col("OmegaEarthIcd_rps")
    ).alias("dOmega_k"))
    ...
    # Satellite positions in cartesian frame (for BDS GEOs this is a particular inertial
    # frame, for others the system ECEF frame)
    # For BDS GEOs we apply an additional rotation later-on to compute their position in Beidou's ECEF frame.
    eph = eph.with_columns(
        X_k=pl.col("x_k") * pl.col("Omega_k").cos() - pl.col("y_k") * pl.col("i_k").cos()  * pl.col("Omega_k").sin(),
        Y_k = pl.col("x_k") * pl.col("Omega_k").sin() + pl.col("y_k") * pl.col("i_k").cos() * pl.col("Omega_k").cos(),
        Z_k = pl.col("y_k") * pl.col("i_k").sin()
    )
    # ECEF velocity, from
    # IS-GPS-200N, Table 20-IV
    eph = eph.with_columns(
        dX_k=(
                -pl.col("x_k") * pl.col("dOmega_k") * pl.col("Omega_k").sin()
                + pl.col("dx_k") * pl.col("Omega_k").cos()
                - pl.col("dy_k") * pl.col("Omega_k").sin() * pl.col("i_k").cos()
                - pl.col("y_k") * pl.col("dOmega_k") * pl.col("Omega_k").cos() * pl.col("i_k").cos()
                + pl.col("y_k") * pl.col("di_k") * pl.col("Omega_k").sin() * pl.col("i_k").sin()
        ),
        dY_k=(
                pl.col("x_k") * pl.col("dOmega_k") * pl.col("Omega_k").cos()
                - pl.col("y_k") * pl.col("dOmega_k") * pl.col("Omega_k").sin() * pl.col("i_k").cos()
                - pl.col("y_k") * pl.col("di_k") * pl.col("Omega_k").cos() * pl.col("i_k").sin()
                + pl.col("dx_k") * pl.col("Omega_k").sin()
                + pl.col("dy_k") * pl.col("Omega_k").cos() * pl.col("i_k").cos()
        ),
        dZ_k=(
                pl.col("y_k") * pl.col("di_k") * pl.col("i_k").cos()
                + pl.col("dy_k") * pl.col("i_k").sin()
        ),
    )
    return eph


@timeit
def handle_bds_geos(eph: pl.DataFrame) -> pl.DataFrame:
    df_indexed = eph.with_row_index("_idx")
    geos = df_indexed.filter(pl.col("is_bds_geo"))
    # Do special rotation from inertial to BDCS (ECEF) frame for Beidou GEO satellites, see
    # Beidou_ICD_B3I_v1.0, Table 5-11
    if geos.is_empty():
        return eph
    P_GK = np.reshape(geos.select(["X_k", "Y_k", "Z_k"]).to_numpy(), (-1, 1))
    V_GK = np.reshape(geos.select(["dX_k", "dY_k", "dZ_k"]).to_numpy(), (-1, 1))
    z_angles = geos["OmegaEarthIcd_rps"] * geos["t_k"]
    rotation_matrices = []
    x_angle = util.deg_2_rad(-5.0)
    Rx = np.array(
        [
            [1, 0, 0],
            [0, np.cos(x_angle), np.sin(x_angle)],
            [0, -np.sin(x_angle), np.cos(x_angle)],
        ]
    )
    for i, z_angle in enumerate(z_angles):
        Rz = np.array(
            [
                [np.cos(z_angle), np.sin(z_angle), 0],
                [-np.sin(z_angle), np.cos(z_angle), 0],
                [0, 0, 1],
            ]
        )
        rotation_matrices.append(np.matmul(Rz, Rx))
    R = scipy.sparse.block_diag(rotation_matrices)
    P_K = R @ P_GK
    P_K = np.reshape(P_K, (-1, 3))
    geos = geos.with_columns(
        X_k=P_K[:, 0],
        Y_k=P_K[:, 1],
        Z_k=P_K[:, 2],
    )
    # Velocity in inertial frame that coincides with BDCS at this time, ie a "frozen" ECEF frame
    V_K_frozen = R @ V_GK
    V_K_frozen = np.reshape(V_K_frozen, (-1, 3))
    geos = geos.with_columns(
        dX_k=V_K_frozen[:, 0],
        dY_k=V_K_frozen[:, 1],
        dZ_k=V_K_frozen[:, 2],
    )

    # Add term due to ECEFs angular velocity w.r.t. the frozen frame
    # Leverage the fact that there are only BDS GEOs
    assert geos["OmegaEarthIcd_rps"].n_unique() == 1
    OmegaEarthIcd_rps = geos["OmegaEarthIcd_rps"][0]
    ddP = np.cross(
        np.array([0, 0, -OmegaEarthIcd_rps]), geos[["X_k", "Y_k", "Z_k"]].to_numpy()
    )
    geos = geos.with_columns(
        X_k=pl.col("X_k") + ddP[:, 0],
        Y_k=pl.col("Y_k") + ddP[:, 1],
        Z_k=pl.col("Z_k") + ddP[:, 2],
    )
    eph = (
        df_indexed.update(geos.select("_idx", "X_k", "Y_k", "Z_k", "dX_k", "dY_k", "dZ_k"), on="_idx", how="left")
        .drop("_idx")
    )
    return eph


# Adapted from gnss_lib_py's find_sat()
def kepler_orbit_position_and_velocity(eph):
    eph = eph.with_columns(
        pl.col(edf.GPSWeek).alias("gps_week"),
        pl.col("constellation").alias("gnss_id"),
        pl.col("sv").alias("sv_id"),
        pl.col("constellation")
        .replace_strict(
            {
                "C": constants.cBdsOmegaDotEarth_rps,
                "G": constants.cGpsOmegaDotEarth_rps,
                "E": constants.cGalOmegaDotEarth_rps,
                "J": constants.cQzssOmegaDotEarth_rps,
            },
            default=None,
            return_dtype=pl.Float64,
        )
        .alias("OmegaEarthIcd_rps"),
        pl.col("constellation")
        .replace_strict(
            {
                "C": constants.cBdsMuEarth_m3ps2,
                "G": constants.cGpsMuEarth_m3ps2,
                "E": constants.cGalMuEarth_m3ps2,
                "J": constants.cQzssMuEarth_m3ps2,
            },
            default=None,
            return_dtype=pl.Float64,
        )
        .alias("MuEarthIcd_m3ps2"),
    )
    eph = position_in_orbital_plane(eph)
    eph = orbital_plane_to_earth_centered_cartesian(eph)
    eph = handle_bds_geos(eph)
    eph = eph.rename({
        "X_k": "sat_pos_x_m",
        "Y_k": "sat_pos_y_m",
        "Z_k": "sat_pos_z_m",
        "dX_k": "sat_vel_x_mps",
        "dY_k": "sat_vel_y_mps",
        "dZ_k": "sat_vel_z_mps",
    })
    return eph


def compute_gal_inav_fnav_indicators(df):
    """
    See RINEX 3.05, section A8
    """
    df = df.with_columns(
        fnav_or_inav_indicator=pl.when(pl.col("constellation") == "E").then(
            pl.col(edf.DataSrc).cast(pl.UInt64) & 0b111
        )
    )
    df = df.with_columns(
        fnav_or_inav=pl.when(pl.col("fnav_or_inav_indicator").is_in([1, 4, 5]))
        .then(pl.lit(FnavOrInav.INAV))
        .when(pl.col("fnav_or_inav_indicator").is_in([2]))
        .then(pl.lit(FnavOrInav.FNAV))
        .otherwise(pl.lit(FnavOrInav.NOT_GALILEO))
    )
    # We expect only the following navigation message types for Galileo:
    assert df["fnav_or_inav_indicator"].drop_nulls().unique().is_in({1, 2, 4, 5}).all()
    return df


@timeit
def select_ephemerides(df, query):
    df = df.drop_nulls(subset="ephemeris_reference_time_isagpst")
    # Add Galileo fnav/inav indicator to query in order to select the FNAV ephemeris for E5b signals, and INAV for other signals
    is_fnav = (pl.col("sv").str.slice(0, 1) == "E") & (
        pl.col("signal").str.slice(1, 1) == "5"
    )
    is_inav = (pl.col("sv").str.slice(0, 1) == "E") & (
        pl.col("signal").str.slice(1, 1) != "5"
    )
    query = query.with_columns(
        fnav_or_inav=pl.when(is_fnav)
        .then(pl.lit(FnavOrInav.FNAV))
        .when(is_inav)
        .then(pl.lit(FnavOrInav.INAV))
        # join_asof does not join on null values, so populate rows of other constellations:
        .otherwise(pl.lit(FnavOrInav.NOT_GALILEO))
    )
    query = query.sort("query_time_isagpst").join_asof(
        df.sort("ephemeris_reference_time_isagpst"),
        left_on="query_time_isagpst",
        right_on="ephemeris_reference_time_isagpst",
        by=["sv", "fnav_or_inav"],
        strategy="backward",
    )
    # Compute times w.r.t. orbit and clock reference times used by downstream computations
    query = query.with_columns(
        query_time_wrt_ephemeris_reference_time_s = timedelta_2_seconds(
            query["query_time_isagpst"] - query["ephemeris_reference_time_isagpst"]),
        query_time_wrt_clock_reference_time_s=timedelta_2_seconds(
            query["query_time_isagpst"] - query["clock_reference_time_isagpst"]),
        ephemeris_valid=(pl.col("query_time_isagpst") < pl.col("validity_end")) &
            (pl.col("query_time_isagpst") > pl.col("validity_start") ))
    return query


def extract_health_flag_from_query(query):
    """
    Extracts the health flag for each row of a query from a `query` DataFrame containing ephemeris data.

    Args:
    query (pd.DataFrame): DataFrame containing at least the 'sv' column and the constellation-specific health flag columns.

    Returns:
    List: List of health indicators associated with each row of the query.
    """
    # get health flag, according to constellations
    """
    Health flag according to constellations :
        "G", "E", "S", "R", "J", "I" : "health"
        "C" : "SatH1"
    """

    query = query.copy()
    query["constellation"] = query["sv"].str[0]

    query["health_flag"] = query["health"]
    if "C" in query["constellation"].unique():
        query.loc[query.constellation == "C", "health_flag"] = query.loc[
            query.constellation == "C", "SatH1"
        ]

    return query["health_flag"]


def compute_clock_offsets(df):
    df = df.with_columns(
        sat_clock_offset_m = constants.cGpsSpeedOfLight_mps * (
        pl.col("SVclockBias")
        + pl.col("SVclockDrift") * pl.col("query_time_wrt_clock_reference_time_s")
        + pl.col("SVclockDriftRate") * pl.col("query_time_wrt_clock_reference_time_s") ** 2
    ),
        sat_clock_drift_mps = constants.cGpsSpeedOfLight_mps * (
        pl.col("SVclockDrift")
        + 2 * pl.col("SVclockDriftRate") * pl.col("query_time_wrt_clock_reference_time_s")
    ))
    return df


def compute_parallel(
    rinex_nav_file_path,
    per_signal_query,
    is_query_corrected_by_sat_clock_offset=False,
    joblib_backend: str = "threading",
):
    # Warm up nav file parser cache so that we don't parse the file multiple times
    _ = parse_rinex_nav_file(rinex_nav_file_path)
    parallel = Parallel(n_jobs=-2, backend=joblib_backend)
    # split dataframe into `n_chunks` smaller dataframes
    n_chunks = min(len(per_signal_query.index), 4)
    chunks = np.array_split(per_signal_query, n_chunks)
    processed_chunks = parallel(
        delayed(compute)(
            rinex_nav_file_path, chunk, is_query_corrected_by_sat_clock_offset
        )
        for chunk in chunks
    )
    return pd.concat(processed_chunks)


def compute(
    rinex_nav_file_path: Path,
    per_signal_query: pl.DataFrame,
    is_query_corrected_by_sat_clock_offset=False,
):
    query_columns = per_signal_query.columns
    columns_to_keep = [
        "sv",
        "sat_pos_x_m",
        "sat_pos_y_m",
        "sat_pos_z_m",
        "sat_vel_x_mps",
        "sat_vel_y_mps",
        "sat_vel_z_mps",
        "query_time_isagpst",
        "ephemeris_hash",
        "health_flag",
        "relativistic_clock_effect_m",
    ]
    rinex_nav_file_path = Path(rinex_nav_file_path)
    ephemerides = parse_rinex_nav_file(rinex_nav_file_path)
    # Group delays and clock offsets can be signal-specific, so we need to match ephemerides to code signals,
    # not only to satellites
    # Example: Galileo transmits E5a clock and group delay parameters in the F/NAV message, but parameters for other
    # signals in the I/NAV message
    per_signal_query = select_ephemerides(ephemerides.records, per_signal_query)
    # if no valid ephemerides correspond to any query roq, add expected columns filled with nan values
    if not per_signal_query["ephemeris_valid"].any():
        columns_to_keep += ["sat_clock_offset_m", "sat_clock_drift_mps"]
        if "signal" in per_signal_query.columns:
            columns_to_keep = ["signal", "sat_code_bias_m"] + columns_to_keep
        per_signal_query = per_signal_query.with_columns(
            [pl.lit(np.nan).alias(column_name) for column_name in columns_to_keep])
        return per_signal_query

    # compute satellite clock bias
    if is_query_corrected_by_sat_clock_offset:
        per_signal_query = compute_clock_offsets(per_signal_query)
    else:  # compute satellite clock offset iteratively
        t = per_signal_query["query_time_wrt_clock_reference_time_s"]
        for _ in range(2):
            per_signal_query = compute_clock_offsets(per_signal_query)
            per_signal_query = per_signal_query.with_columns(
            query_time_wrt_clock_reference_time_s =
                t - pl.col("sat_clock_offset_m") / constants.cGpsSpeedOfLight_mps
            )
        # Apply sat clock correction to the query time for satellite position computation
        per_signal_query = per_signal_query.with_columns(
            query_time_wrt_ephemeris_reference_time_s = pl.col("query_time_wrt_ephemeris_reference_time_s") -
            pl.col("sat_clock_offset_m") / constants.cGpsSpeedOfLight_mps)

    # Compute orbital states for each (satellite,ephemeris) pair only once:
    ...
    '''
    per_sat_eph_query = (
        per_signal_query.groupby(["sv", "query_time_isagpst", "ephemeris_hash"])
        .first()
        .reset_index()
    )
    per_sat_eph_query = per_sat_eph_query.drop(
        columns=["sat_clock_offset_m", "sat_clock_drift_mps"]
    )
    '''

    #per_sat_eph_query = per_sat_eph_query.groupby("orbit_type")[
    #    per_sat_eph_query.columns
    #].apply(evaluate_orbit)
    ROW_IDX_COL = "__row_idx__"
    OUTPUT_COLS = ["x_m", "y_m", "z_m", "dx_mps", "dy_mps", "dz_mps"]
    indexed = per_signal_query.with_row_index(ROW_IDX_COL)
    partitions = indexed.partition_by("orbit_type", as_dict=True, maintain_order=True)
    evaluated: list[pl.DataFrame] = []
    for (orbit_type,), sub_df in partitions.items():
        evaluator = {
            "kepler": kepler_orbit_position_and_velocity,
            "glonass": glonass_orbit_position_and_velocity,
            "sbas": sbas_orbit_position_and_velocity,
        }.get(orbit_type)
        if not evaluator:
            constellation = sub_df["constellation"][0]
            log.info(
                "Ephemeris evaluation not implemented or under development "
                f"for constellation {constellation}, skipping"
            )
            evaluated.append(sub_df.with_columns(
                [pl.lit(None, dtype=pl.Float64).alias(col) for col in OUTPUT_COLS]
            ))
            continue
        evaluated.append(evaluator(sub_df))

    per_signal_query = pl.concat(evaluated, how="diagonal_relaxed").sort(ROW_IDX_COL).drop(ROW_IDX_COL)

    per_sat_eph_query["health_flag"] = extract_health_flag_from_query(per_sat_eph_query)
    per_sat_eph_query = per_sat_eph_query[columns_to_keep]
    # Merge the computed satellite states into the larger signal-specific query dataframe
    #per_signal_query = per_signal_query.merge(
    #    per_sat_eph_query, on=["sv", "query_time_isagpst", "ephemeris_hash"]
    #)
    columns_to_keep = [
        "sat_clock_offset_m",
        "sat_clock_drift_mps",
    ] + columns_to_keep
    per_signal_query = compute_total_group_delays(per_signal_query)

    if "signal" in per_signal_query.columns:
        columns_to_keep = ["signal", "sat_code_bias_m"] + columns_to_keep
    columns_to_keep.append("frequency_slot")
    computed_columns_to_keep = [
        col for col in columns_to_keep if col not in query_columns
    ]
    per_signal_query.loc[
        ~per_signal_query.ephemeris_valid, computed_columns_to_keep
    ] = np.nan
    per_signal_query = per_signal_query[columns_to_keep].reset_index(drop=True)
    return per_signal_query


def compute_total_group_delays(
    query,
):
    """
    This computes TGD terms, not ISCs, which are not captured by RINEX 3 - we'll have them with RINEX 4.
    References:
    - GPS: IS-GPS-200N, §20.3.3.3.3.2, IS-GPS-705J, §20.3.3.3.1.2.
    - Galileo: Galileo_OS_SIS_ICD_v2.0, §5.1.5
    - QZSS: is-qzss-pnt-005 §5.8.2
    - Beidou B1I, B2I, B3I: Beidou_ICD_B1I_v3.0, §5.2.4.10
    - Beidou B1Cp, B1Cd: Beidou_ICD_B1C_v1.0, §7.6.2 (not supported by rnx3)
    - Beidou B2bi: Beidou_ICD_B2b_v1.0, §7.5.2 (not supported by rnx3)
    """
    if "signal" not in query.columns:
        query["group_delay"] = np.nan
        return query
    query["constellation"] = query["sv"].str[0]
    query["frequency_code"] = query["signal"].str[1]
    query["speedOfLightIcd_mps"] = query.constellation.map(
        {
            "C": constants.cBdsSpeedOfLight_mps,
            "G": constants.cGpsSpeedOfLight_mps,
            "E": constants.cGalSpeedOfLight_mps,
            "J": constants.cQzssSpeedOfLight_mps,
        }
    )

    def compute_tgds(df):
        assert len(df.constellation.unique()) == 1
        assert len(df.signal.unique()) == 1

        df["gamma"] = np.nan
        df["tgd"] = np.nan

        match df.at[df.index[0], "constellation"]:
            case "G":
                df.tgd = df.TGD.values
                match df.at[df.index[0], "frequency_code"]:
                    case "1":
                        df.gamma = 1
                    case "2":
                        df.gamma = (
                            constants.carrier_frequencies_hz()["G"]["L1"][1]
                            / constants.carrier_frequencies_hz()["G"]["L2"][1]
                        ) ** 2
            case "J":
                df.tgd = df.TGD.values
                df.gamma = 1
            case "E":
                match df.at[df.index[0], "frequency_code"]:
                    case "1":
                        df.tgd = df.BGDe5b.values
                        df.gamma = 1
                    case "5":
                        df.tgd = df.BGDe5a.values
                        df.gamma = (
                            constants.carrier_frequencies_hz()["E"]["L1"][1]
                            / constants.carrier_frequencies_hz()["E"]["L5"][1]
                        ) ** 2
                    case "7":
                        df.tgd = df.BGDe5b.values
                        df.gamma = (
                            constants.carrier_frequencies_hz()["E"]["L1"][1]
                            / constants.carrier_frequencies_hz()["E"]["L7"][1]
                        ) ** 2
            case "C":
                df.gamma = 1
                match df.at[df.index[0], "signal"]:
                    case "C2I":  # called B1I in Beidou ICD
                        df.tgd = df.TGD1.values
                    case "C7I":  # called B2I in Beidou ICD
                        df.tgd = df.TGD2.values
                    case "C6I":  # called B3I in Beidou ICD
                        df.tgd = 0
        df["sat_code_bias_m"] = df.tgd * df.gamma * df.speedOfLightIcd_mps
        return df

    query = query.groupby(["signal", "constellation"])[query.columns].apply(
        compute_tgds
    )
    return query


if __name__ == "main":
    pass

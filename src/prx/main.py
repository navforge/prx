import argparse
import json
import logging
import sys
from pathlib import Path
import georinex
import pandas as pd
import polars as pl
import numpy as np
import git
import prx.util as util
from prx import atmospheric_corrections as atmo
from prx.constants import carrier_frequencies_hz, cDegPerRad
from prx.rinex_obs.parser import parse_rinex_obs_file, get_glonass_slot
from prx.util import is_rinex_3_obs_file, is_rinex_3_nav_file, configure_logging
from prx.rinex_nav import nav_file_discovery
from prx import constants, converters, user
from prx.rinex_nav import evaluate as rinex_evaluate
from prx.rinex_nav.evaluate import parse_rinex_nav_file
from prx.precise_corrections.sp3 import evaluate as sp3_evaluate
from prx.precise_corrections.sp3 import sp3_file_discovery
from prx.precise_corrections.antex import antex_file_discovery

log = logging.getLogger(__name__)


@util.timeit
def write_prx_file(
    prx_header: dict,
    prx_records_pd: pd.DataFrame,
    file_name_without_extension: Path,
):
    output_file = Path(f"{str(file_name_without_extension)}.csv")
    prx_records = pl.from_pandas(prx_records_pd)
    prx_records = prx_records.with_columns(
        (pl.col("elevation_rad") * cDegPerRad).alias("sat_elevation_deg"),
        (pl.col("azimuth_rad") * cDegPerRad).alias("sat_azimuth_deg"),
    )

    prx_records = prx_records.drop(["elevation_rad", "azimuth_rad"])
    # Re-arrange records to have one line per code observation, with the associated carrier phase and
    # Doppler observation, and auxiliary information such as satellite position, velocity, clock offset, etc.
    # write records
    # Start with code observations, as they have TGDs, and merge in other observation types one by one
    prx_records = prx_records.with_columns(
        pl.col("observation_type").str.slice(1, 2).alias("tracking_id")
    )
    records = prx_records.filter(pl.col("observation_type").str.starts_with("C"))
    records = records.with_columns(pl.col("observation_value").alias("C_obs_m"))
    records = records.drop(["observation_value", "observation_type"])
    type_2_unit = {"D": "hz", "L": "cycles", "S": "dBHz", "C": "m"}
    for obs_type in ["D", "L", "S"]:
        obs = prx_records.filter(
            pl.col("observation_type").str.starts_with(obs_type)
            & (pl.col("observation_type").str.len_chars() == 3)
        ).select(
            [
                "satellite",
                "time_of_reception_in_receiver_time",
                "observation_value",
                "tracking_id",
            ]
        )
        obs = obs.rename(
            {"observation_value": f"{obs_type}_obs_{type_2_unit[obs_type]}"}
        )
        if obs_type == "L":
            # add LLI as new column
            obs_lli = prx_records.filter(
                pl.col("observation_type").str.contains("lli")
            ).select(
                [
                    "satellite",
                    "time_of_reception_in_receiver_time",
                    "observation_value",
                    "tracking_id",
                ]
            )
            obs = obs.join(
                obs_lli,
                on=["satellite", "time_of_reception_in_receiver_time", "tracking_id"],
                how="left",
            )
            obs = obs.rename({"observation_value": "LLI"})
        records = records.join(
            obs,
            on=["satellite", "time_of_reception_in_receiver_time", "tracking_id"],
            how="left",
        )
    records = records.with_columns(
        pl.col("satellite").str.slice(0, 1).alias("constellation"),
        pl.col("satellite").str.slice(1).alias("prn"),
    )

    records = records.rename({"tracking_id": "rnx_obs_identifier"})
    records = records.drop(
        [
            "satellite",
            "time_of_emission_isagpst",
        ]
    )
    records = records.sort(
        by=[
            "time_of_reception_in_receiver_time",
            "constellation",
            "prn",
            "rnx_obs_identifier",
        ]
    )
    # Keep only records with valid sat states
    records = records.filter(pl.col("sat_clock_offset_m").is_not_nan())
    # write header
    prx_header["processing_start_time"] = (
        prx_header["processing_start_time"]
        .round(freq="ms")
        .strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    )
    with open(output_file, "w", encoding="utf-8") as file:
        file.write(f"# {json.dumps(prx_header)}\n")

    records = records.with_columns(
        pl.col(pl.Datetime).dt.strftime("%Y-%m-%d %H:%M:%S.%6f")
    )
    with open(output_file, "a", encoding="utf-8") as file:
        records.write_csv(
            file,
            include_header=True,
            float_precision=6,
        )
    log.info(f"Generated CSV prx file: {file}")
    return output_file


def _antenna_metadata(obs_header):
    """Read RINEX 3 observation header offsets and directions in their native frames."""
    antenna = {}
    for label, key in (
        ("ANTENNA: DELTA H/E/N", "delta_hen_m"),
        ("ANTENNA: DELTA X/Y/Z", "delta_xyz_m"),
        ("ANTENNA: B.SIGHT XYZ", "boresight_xyz"),
        ("ANTENNA: ZERODIR XYZ", "zero_direction_xyz"),
        ("ANTENNA: ZERODIR AZI", "zero_direction_azimuth_deg"),
        ("ANTENNA: PHASECENTER", "phase_centers"),
    ):
        # georinex joins repeated 60-column records with one space.
        raw = obs_header.get(label, "")
        for start in range(0, len(raw), 61):
            line = raw[start : start + 60]
            if not line.strip():
                continue
            try:
                if key == "zero_direction_azimuth_deg":
                    values = [float(line[:14])]
                else:
                    # The system and observation code take the first five
                    # columns of a phase-center record (RINEX 3.05, Table A2).
                    first = 5 if key == "phase_centers" else 0
                    values = [
                        float(line[first:14]),
                        float(line[14:28]),
                        float(line[28:42]),
                    ]
                if not np.isfinite(values).all():
                    raise ValueError
                if key == "phase_centers":
                    system, code = line[0], line[2:5].strip()
                    if not system.strip() or not code:
                        raise ValueError
                    antenna.setdefault(key, []).append(
                        {"system": system, "observation_code": code, "offset_m": values}
                    )
                else:
                    antenna[key] = values[0] if len(values) == 1 else values
            except ValueError:
                log.warning("Ignoring malformed %s record", label)
    return antenna


def build_metadata(input_files):
    # convert input_files to a list of files
    files = []
    files.append(input_files["obs_file"])
    files.extend([file for file in input_files["nav_file"]])

    prx_metadata = {}
    obs_header = georinex.rinexheader(input_files["obs_file"])
    antenna = _antenna_metadata(obs_header)
    if antenna:
        prx_metadata["antenna"] = antenna
    prx_metadata["approximate_receiver_ecef_position_m"] = (
        np.fromstring(obs_header["APPROX POSITION XYZ"], sep=" ")
    ).tolist()
    if prx_metadata["approximate_receiver_ecef_position_m"] == [0, 0, 0]:
        # compute position with first epoch
        logging.info(
            "Compute approximate position from first epoch with at least 4 GPS satellites"
        )
        prx_metadata["approximate_receiver_ecef_position_m"] = (
            user.bootstrap_coarse_receiver_position(
                input_files["obs_file"], input_files["nav_file"]
            ).tolist()
        )

    prx_metadata["input_files"] = [
        {
            "name": file.name,
            "murmur3_hash": util.hash_of_file_content(file),
        }
        for file in files
    ]
    try:
        prx_metadata["prx_git_commit_id"] = (
            util.git_sha_of_this_package()
            or util.git_sha_from_dist_info("prx")
            or "unknown"
        )
    except git.exc.InvalidGitRepositoryError:
        prx_metadata["prx_git_commit_id"] = "not_a_git_repository"
    return prx_metadata


def check_assumptions(
    rinex_3_obs_file,
):
    obs_header = georinex.rinexheader(rinex_3_obs_file)
    if "RCV CLOCK OFFS APPL" in obs_header.keys():
        assert obs_header["RCV CLOCK OFFS APPL"].strip() == "0", (
            "Handling of 'RCV CLOCK OFFS APPL' != 0 not implemented yet."
        )
    assert obs_header["TIME OF FIRST OBS"].split()[-1].strip() == "GPS", (
        "Handling of observation files using time scales other than GPST not implemented yet."
    )


def parse_rinex_nav_or_obs_file(rinex_file_path: Path):
    if is_rinex_3_obs_file(rinex_file_path):
        return parse_rinex_obs_file(rinex_file_path)
    elif is_rinex_3_nav_file(rinex_file_path):
        return parse_rinex_nav_file(rinex_file_path)
    assert False, (
        f"File {rinex_file_path} appears to be neither RINEX 3 OBS nor NAV file."
    )


def warm_up_parser_cache(rinex_files):
    _ = [parse_rinex_nav_or_obs_file(file) for file in rinex_files]


def assign_carrier_frequencies(flat_obs):
    freq_dict = pd.json_normalize(carrier_frequencies_hz(), sep="_").to_dict(
        orient="records"
    )[0]
    freq_dict[None] = None
    keys = (
        flat_obs["satellite"].str.slice(0, 1)
        + "_L"
        + flat_obs["observation_type"].str.slice(1, 1)
        + "_"
        + flat_obs["frequency_slot"].cast(int).cast(str)
    )
    flat_obs = flat_obs.with_columns(
        keys.replace(freq_dict).cast(float).alias("carrier_frequency_hz")
    )
    return flat_obs


@util.timeit
def build_records_levels_12(
    rinex_3_obs_file,
    rinex_3_ephemerides_files,
    approximate_receiver_ecef_position_m,
    prx_level,
    model_tropo,
    joblib_backend: str = "loky",
):
    """
    Creates a flat_obs dataframe including columns for prx processing levels 1 and 2.
    See ./documents/dev_status.md for details on the columns.
    """

    warm_up_parser_cache([rinex_3_obs_file] + rinex_3_ephemerides_files)
    approximate_receiver_ecef_position_m = np.array(
        approximate_receiver_ecef_position_m
    )
    check_assumptions(rinex_3_obs_file)
    flat_obs = parse_rinex_obs_file(rinex_3_obs_file)

    flat_obs = flat_obs.rename(
        {
            "time": "time_of_reception_in_receiver_time",
            "sv": "satellite",
            "obs_value": "observation_value",
            "obs_type": "observation_type",
        },
    )

    log.info("Computing times of emission in satellite time")
    per_sat = flat_obs.pivot(
        index=["time_of_reception_in_receiver_time", "satellite"],
        columns=["observation_type"],
        values="observation_value",
    )
    per_sat = per_sat.with_columns(
        pl.col("satellite")
        .str.slice(0, 1)
        .replace(constants.constellation_2_system_time_scale)
        .alias("time_scale"),
    )
    per_sat = per_sat.with_columns(
        pl.col("time_scale")
        .replace_strict(
            constants.system_time_scale_rinex_utc_epoch,
            default=None,
            return_dtype=pl.Datetime("ns"),
        )
        .alias("system_time_scale_epoch"),
    )

    # When calling georinex.load() with useindicators=True, there are additional ssi columns such as C1Cssi.
    # To exclude them, we check the length of the column name
    code_phase_columns = [c for c in per_sat.columns if c[0] == "C" and len(c) == 3]
    # TODO Find a more self-explanatory name for the following variable
    #
    #  The following term contains, for each satellite
    #  - time-of-flight: around 70 ms for MEO orbits. This includes small
    #  terms (up to tens of meters in units of distance, ten meters correspond to 34 nanoseconds)
    #  such as satellite code bias and atmospheric delays
    #  - satellite clock offset w.r.t. its constellation time
    #  - the receiver clock offset w.r.t. the satellite's constellation time (GPST, GST, BDT etc.) modulo 1 second
    # The integer seconds of the receiver clock offset w.r.t. the satellite's constellation time (GPST, GST, BDT etc.)
    # are likely removed by the receiver to align all pseudoranges to the same order of magnitude.
    # By subtracting the term from the receiver time of reception, we get the time of emission in
    # the satellite's constellation time frame (integer-second aligned to the receiver time frame), plus the
    # satellite clock offset plus those small terms of a few tens of nanoseconds
    per_sat = per_sat.with_columns(
        (
            1e9
            * (pl.mean_horizontal(code_phase_columns) / constants.cGpsSpeedOfLight_mps)
        )
        .cast(pl.Duration(time_unit="ns"))
        .alias("tof_dtrx")
    )
    # As error terms are tens of nanoseconds here, and the receiver clock is integer-second aligned to GPST, we
    # already have times-of-emission that are integer-second aligned GPST here.
    per_sat = per_sat.with_columns(
        (pl.col("time_of_reception_in_receiver_time") - pl.col("tof_dtrx")).alias(
            "time_of_emission_isagpst"
        )
    )

    flat_obs = flat_obs.join(
        per_sat.select(
            [
                "time_of_reception_in_receiver_time",
                "satellite",
                "time_of_emission_isagpst",
            ]
        ),
        how="left",
        on=["time_of_reception_in_receiver_time", "satellite"],
    )

    # Build the query DataFrame we need to evaluate ephemerides
    query = flat_obs.filter(pl.col("observation_type").str.starts_with("C"))
    query = query.rename(
        {
            "observation_type": "signal",
            "satellite": "sv",
            "time_of_emission_isagpst": "query_time_isagpst",
        },
    )

    # Compute broadcast position, velocity, clock offset, clock offset rate and TGDs
    sat_states_per_day = []
    for file in rinex_3_ephemerides_files:
        # get year and doy from NAV filename
        year = int(file.name[12:16])
        doy = int(file.name[16:19])
        day_query = query.filter(
            pl.col("query_time_isagpst")
            >= pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=doy - 1),
            pl.col("query_time_isagpst")
            < pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=doy),
        ).to_pandas()
        if day_query.empty:
            continue

        log.info(f"Computing satellite states for {year}-{doy:03d}")
        day_query["query_time_isagpst"] = day_query["query_time_isagpst"].astype(
            "datetime64[ns]"
        )
        sat_states_per_day.append(
            pl.from_pandas(
                rinex_evaluate.compute_parallel(
                    file,
                    day_query,
                    joblib_backend=joblib_backend,
                )
            )
        )
        if prx_level == 1:  # drop sat group delay
            sat_states_per_day[-1] = sat_states_per_day[-1].drop(["sat_code_bias_m"])
    sat_states = pl.concat(sat_states_per_day)
    sat_states = sat_states.rename(
        {
            "sv": "satellite",
            "signal": "observation_type",
            "query_time_isagpst": "time_of_emission_isagpst",
        },
    )
    sat_elv_rad, sat_az_rad = util.compute_satellite_elevation_and_azimuth(
        sat_states.select(["sat_pos_x_m", "sat_pos_y_m", "sat_pos_z_m"]).to_numpy(),
        approximate_receiver_ecef_position_m,
    )
    sat_states = sat_states.with_columns(
        elevation_rad=sat_elv_rad,
        azimuth_rad=sat_az_rad,
    )

    if prx_level == 2:
        # Compute anything else that is satellite-specific
        sat_states = sat_states.with_columns(
            sagnac_effect_m=util.compute_sagnac_effect(
                sat_states.select(
                    ["sat_pos_x_m", "sat_pos_y_m", "sat_pos_z_m"]
                ).to_numpy(),
                approximate_receiver_ecef_position_m,
            ),
            tropo_delay_m=atmo.compute_tropo_delay(
                sat_states["elevation_rad"].to_numpy(),
                sat_states["time_of_emission_isagpst"].to_numpy(),
                approximate_receiver_ecef_position_m,
                model_tropo,
            ),
        )

    # Merge sat states into observation dataframe. Due to Galileo's FNAV/INAV ephemerides
    # being signal-specific, we merge on the code identifier here and not only the satellite
    sat_states = sat_states.with_columns(
        code_id=pl.col("observation_type").str.slice(1, 2)
    )
    flat_obs = flat_obs.with_columns(code_id=pl.col("observation_type").str.slice(1, 2))

    flat_obs = flat_obs.join(
        sat_states.drop(["observation_type"]),
        on=["satellite", "code_id", "time_of_emission_isagpst"],
        how="left",
    ).drop(["code_id"])

    if prx_level == 2:
        # Fix code biases being merged into lines with signals that are not code signals
        flat_obs = flat_obs.with_columns(
            pl.when(pl.col("observation_type").str.starts_with("C").not_())
            .then(np.nan)
            .otherwise(pl.col("sat_code_bias_m"))
            .alias("sat_code_bias_m")
        )

    # GLONASS satellites with both FDMA and CDMA signals have a frequency slot for FDMA signals,
    # for CDMA signals we use the common carrier frequency of those signals.
    flat_obs = flat_obs.with_columns(
        pl.when(
            pl.col("satellite").str.starts_with("R")
            & (pl.col("observation_type").str.slice(1, 1).cast(int) > 2)
        )
        .then(1)
        .otherwise(pl.col("frequency_slot"))
        .alias("frequency_slot")
    )

    flat_obs = assign_carrier_frequencies(flat_obs).drop(["frequency_slot"])

    if prx_level == 2:
        # add iono correction
        iono_delay = atmo.add_iono_column(
            flat_obs.to_pandas(),
            rinex_3_ephemerides_files,
            approximate_receiver_ecef_position_m,
        )
        flat_obs = flat_obs.with_columns(iono_delay_m=iono_delay)

    return flat_obs.to_pandas()


def build_records_level_3(
    rinex_3_obs_file,
    sp3_orbit_files,
    atx_file,
    approximate_receiver_ecef_position_m,
    model_tropo,
):
    """
    Creates a flat_obs dataframe including columns for prx processing level 3.
    See ./documents/dev_status.md for details on the columns.
    """
    approximate_receiver_ecef_position_m = np.array(
        approximate_receiver_ecef_position_m
    )
    check_assumptions(rinex_3_obs_file)
    flat_obs = parse_rinex_obs_file(rinex_3_obs_file).to_pandas()

    flat_obs.time = pd.to_datetime(flat_obs.time, format="%Y-%m-%dT%H:%M:%S")
    flat_obs.obs_value = flat_obs.obs_value.astype(float)
    flat_obs[["sv", "obs_type"]] = flat_obs[["sv", "obs_type"]].astype(str)

    flat_obs = flat_obs.rename(
        columns={
            "time": "time_of_reception_in_receiver_time",
            "sv": "satellite",
            "obs_value": "observation_value",
            "obs_type": "observation_type",
        },
    )

    log.info("Computing times of emission in satellite time")
    per_sat = flat_obs.pivot(
        index=["time_of_reception_in_receiver_time", "satellite"],
        columns=["observation_type"],
        values="observation_value",
    ).reset_index()
    per_sat["time_scale"] = (
        per_sat["satellite"].str[0].map(constants.constellation_2_system_time_scale)
    )
    per_sat["system_time_scale_epoch"] = per_sat["time_scale"].map(
        constants.system_time_scale_rinex_utc_epoch
    )
    # When calling georinex.load() with useindicators=True, there are additional ssi columns such as C1Cssi.
    # To exclude them, we check the length of the column name
    code_phase_columns = [c for c in per_sat.columns if c[0] == "C" and len(c) == 3]
    # TODO Find a more self-explanatory name for the following variable
    #
    #  The following term contains, for each satellite
    #  - time-of-flight: around 70 ms for MEO orbits. This includes small
    #  terms (up to tens of meters in units of distance, ten meters correspond to 34 nanoseconds)
    #  such as satellite code bias and atmospheric delays
    #  - satellite clock offset w.r.t. its constellation time
    #  - the receiver clock offset w.r.t. the satellite's constellation time (GPST, GST, BDT etc.) modulo 1 second
    # The integer seconds of the receiver clock offset w.r.t. the satellite's constellation time (GPST, GST, BDT etc.)
    # are likely removed by the receiver to align all pseudoranges to the same order of magnitude.
    # By subtracting the term from the receiver time of reception, we get the time of emission in
    # the satellite's constellation time frame (integer-second aligned to the receiver time frame), plus the
    # satellite clock offset plus those small terms of a few tens of nanoseconds
    tof_dtrx = pd.to_timedelta(
        per_sat[code_phase_columns]
        .mean(axis=1, skipna=True)
        .divide(constants.cGpsSpeedOfLight_mps),
        unit="s",
    )
    # As error terms are tens of nanoseconds here, and the receiver clock is integer-second aligned to GPST, we
    # already have times-of-emission that are integer-second aligned GPST here.
    per_sat["time_of_emission_isagpst"] = (
        per_sat["time_of_reception_in_receiver_time"] - tof_dtrx
    )

    flat_obs = flat_obs.merge(
        per_sat[
            [
                "time_of_reception_in_receiver_time",
                "satellite",
                "time_of_emission_isagpst",
            ]
        ],
        on=["time_of_reception_in_receiver_time", "satellite"],
    )

    # Build the query DataFrame we need to evaluate ephemerides
    query = flat_obs.loc[
        flat_obs["observation_type"].str.startswith("C"),
        ["satellite", "observation_type", "time_of_emission_isagpst"],
    ]
    query = query.rename(
        columns={
            "observation_type": "signal",
            "satellite": "sv",
            "time_of_emission_isagpst": "query_time_isagpst",
        },
    )

    # Compute broadcast position, velocity, clock offset, clock offset rate and TGDs
    sat_states_per_day = []
    for file in sp3_orbit_files:
        # get year and doy from sp3 orb filename
        year = int(file.name[11:15])
        doy = int(file.name[15:18])
        day_query = query.loc[
            (
                query.query_time_isagpst
                >= pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=doy - 1)
            )
            & (
                query.query_time_isagpst
                < pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=doy)
            )
        ]
        if day_query.empty:
            continue

        log.info(f"Computing satellite states for {year}-{doy:03d}")
        sat_states_per_day.append(
            sp3_evaluate.compute(
                file,
                day_query,
                atx_file,
            ).assign(  # TODO: add hw satellite biases
                sat_code_bias_m=np.nan,
                sat_carrier_bias_m=np.nan,
            )
        )

    sat_states = pd.concat(sat_states_per_day)
    sat_states = sat_states.rename(
        columns={
            "sv": "satellite",
            "signal": "observation_type",
            "query_time_isagpst": "time_of_emission_isagpst",
        },
    )
    (
        sat_states["elevation_rad"],
        sat_states["azimuth_rad"],
    ) = util.compute_satellite_elevation_and_azimuth(
        sat_states[["sat_pos_x_m", "sat_pos_y_m", "sat_pos_z_m"]].to_numpy(),
        approximate_receiver_ecef_position_m,
    )

    # Compute anything else that is satellite-specific
    sat_states["sagnac_effect_m"] = util.compute_sagnac_effect(
        sat_states[["sat_pos_x_m", "sat_pos_y_m", "sat_pos_z_m"]].to_numpy(),
        approximate_receiver_ecef_position_m,
    )

    # TODO: change to TROPEX when implemented
    sat_states["tropo_delay_m"] = atmo.compute_tropo_delay(
        sat_states["elevation_rad"].to_numpy(),
        sat_states["time_of_emission_isagpst"].to_numpy(),
        approximate_receiver_ecef_position_m,
        model_tropo,
    )

    # Merge sat states into observation dataframe. Due to Galileo's FNAV/INAV ephemerides
    # being signal-specific, we merge on the code identifier here and not only the satellite
    sat_states["code_id"] = sat_states["observation_type"].str[1:3]
    flat_obs["code_id"] = flat_obs["observation_type"].str[1:3]
    flat_obs = flat_obs.merge(
        sat_states.drop(columns=["observation_type"]),
        on=["satellite", "code_id", "time_of_emission_isagpst"],
        how="left",
    ).drop(columns=["code_id"])

    # set frequency slot for GLONASS satellites
    glonass_slot_dict = get_glonass_slot(rinex_3_obs_file)
    flat_obs.loc[flat_obs.satellite.str[0] == "R", "frequency_slot"] = (
        flat_obs.assign(prn=flat_obs.satellite.str[1:].astype(int))
        .loc[flat_obs.satellite.str[0] == "R", "prn"]
        .map(glonass_slot_dict)
    )

    # GLONASS satellites with both FDMA and CDMA signals have a frequency slot for FDMA signals,
    # for CDMA signals we use the common carrier frequency of those signals.
    glo_cdma = flat_obs[
        (flat_obs.satellite.str[0] == "R")
        & (flat_obs["observation_type"].str[1].astype(int) > 2)
    ]
    flat_obs.loc[glo_cdma.index, "frequency_slot"] = int(1)

    # set frequency slot to 1 for non-GLONASS satellites
    flat_obs.loc[flat_obs.satellite.str[0] != "R", "frequency_slot"] = int(1)

    def assign_carrier_frequencies(flat_obs):
        freq_dict = pd.json_normalize(carrier_frequencies_hz(), sep="_").to_dict(
            orient="records"
        )[0]
        assignable = flat_obs.frequency_slot.notna()
        keys = (
            flat_obs.satellite[assignable].str[0]
            + "_L"
            + flat_obs["observation_type"][assignable].str[1]
            + "_"
            + flat_obs.frequency_slot[assignable].astype(int).astype(str)
        )
        flat_obs.loc[:, "carrier_frequency_hz"] = keys.map(freq_dict)
        return flat_obs

    flat_obs = assign_carrier_frequencies(flat_obs).drop(columns=["frequency_slot"])

    # TODO: change to IONEX when implemented
    rnx3_nav_files = nav_file_discovery.discover_or_download_auxiliary_files(
        rinex_3_obs_file
    )["broadcast_ephemerides"]
    iono_delay = atmo.add_iono_column(
        flat_obs, rnx3_nav_files, approximate_receiver_ecef_position_m
    )
    flat_obs["iono_delay_m"] = iono_delay

    return flat_obs


@util.timeit
def process(
    observation_file_path: Path,
    prx_level=2,
    model_tropo="saastamoinen",
    joblib_backend: str = "loky",
):
    t0 = pd.Timestamp.now()
    # We expect a Path, but might get a string here:
    observation_file_path = Path(observation_file_path)
    log.info(
        f"Starting processing {observation_file_path.name} (full path {observation_file_path})"
    )
    rinex_3_obs_file = converters.anything_to_rinex_3(observation_file_path)
    rinex_3_obs_file = util.try_repair_with_gfzrnx(rinex_3_obs_file)
    prx_file = rinex_3_obs_file.with_suffix("")
    match prx_level:
        case 1 | 2:
            aux_files = nav_file_discovery.discover_or_download_auxiliary_files(
                rinex_3_obs_file
            )
            metadata = build_metadata(
                {
                    "obs_file": rinex_3_obs_file,
                    "nav_file": aux_files["broadcast_ephemerides"],
                }
            )
            metadata["prx_level"] = prx_level
            metadata["processing_start_time"] = t0
            records = build_records_levels_12(
                rinex_3_obs_file,
                aux_files["broadcast_ephemerides"],
                metadata["approximate_receiver_ecef_position_m"],
                prx_level,
                model_tropo,
                joblib_backend,
            )
        case 3:
            aux_files = {}
            # define auxiliary files
            aux_files["sp3_orb"], aux_files["sp3_clk"] = (
                sp3_file_discovery.discover_or_download_sp3_file(rinex_3_obs_file)
            )
            aux_files["atx"] = antex_file_discovery.discover_or_download_atx_file(
                rinex_3_obs_file
            )

            # define metadata
            metadata = build_metadata({"obs_file": rinex_3_obs_file, "nav_file": []})
            metadata["prx_level"] = 3
            metadata["processing_start_time"] = t0

            # build record
            records = build_records_level_3(
                rinex_3_obs_file,
                aux_files["sp3_orb"],
                aux_files["atx"],
                metadata["approximate_receiver_ecef_position_m"],
                model_tropo,
            )
    metadata["processing_time"] = str(
        pd.Timestamp.now() - metadata["processing_start_time"]
    )
    return write_prx_file(
        metadata,
        records,
        prx_file,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="prx",
        description="prx processes RINEX observations, computes a few useful things such as satellite position, "
        "relativistic effects etc. and outputs everything to a text file in a convenient format.",
        epilog="P.S. GNSS rules!",
    )
    parser.add_argument(
        "--observation_file_path",
        type=str,
        help="Observation file path",
        default=None,
        required=True,
    )
    parser.add_argument(
        "--prx_level",
        type=int,
        help="Processing level (1: RTK, 2: SPP, 3: PPP)",
        choices=[1, 2, 3],
        default=2,
    )
    parser.add_argument(
        "--tropo",
        type=str,
        choices=["saastamoinen", "unb3m"],
        default="saastamoinen",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        help="Minimum severeness level of logged messages.",
        choices=["debug", "info", "warning", "error", "critical"],
        default="info",
        required=False,
    )
    args = parser.parse_args()
    configure_logging(args.log_level)
    if args.observation_file_path is None:
        log.error("No observation file path provided.")
        sys.exit(1)
    if not Path(args.observation_file_path).exists():
        log.error(f"Observation file {args.observation_file_path} does not exist.")
        sys.exit(1)
    process(Path(args.observation_file_path), args.prx_level, args.tropo)

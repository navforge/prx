import logging
from pathlib import Path
import polars as pl
from typing_extensions import NamedTuple
from prx.util import (
    timeit,
)

logger = logging.getLogger(__name__)

CONSTELLATIONS = ["G", "E", "C", "R", "I", "J", "S"]

class EphemerisDataframeColumns(NamedTuple):
    # Maps ephemeris parameter names to RINEX record elements, see RINEX 3.05 Tables A6-A16.
    SVclockBias: str = "row_0_float_0"
    SVclockDrift: str = "row_0_float_1"
    SVclockDriftRate: str = "row_0_float_2"
    C_rs: str = "row_1_float_1"
    deltaN: str = "row_1_float_2"
    M_0: str = "row_1_float_3"
    C_uc: str = "row_2_float_0"
    e: str = "row_2_float_1"
    C_us: str = "row_2_float_2"
    sqrtA: str = "row_2_float_3"
    t_oe: str = "row_3_float_0"
    C_ic: str = "row_3_float_1"
    Omega_0: str = "row_3_float_2"
    C_is: str = "row_3_float_3"
    i_0: str = "row_4_float_0"
    C_rc: str = "row_4_float_1"
    omega: str = "row_4_float_2"
    OmegaDot: str = "row_4_float_3"
    IDOT: str = "row_5_float_0"
    BDTWeek: str = "row_5_float_2"
    SatH1: str = "row_6_float_1"  # BDS
    TGD1: str = "row_6_float_2"  # BDS
    TGD2: str = "row_6_float_3"  # BDS
    DataSrc: str = "row_5_float_1"  # Galileo
    GALWeek: str = "row_5_float_2"
    # GPS, Galileo, QZSS, IRNSS. GLONASS and SBAS have health in row_1_float_3
    health: str = "row_6_float_1"
    BGDe5a: str = "row_6_float_2"  # Galileo
    BGDe5b: str = "row_6_float_3"  # Galileo
    SVrelFreqBias: str = "row_0_float_1"  # GLONASS, SBAS
    X: str = "row_1_float_0"  # GLONASS, SBAS
    dX: str = "row_1_float_1"
    dX2: str = "row_1_float_2"
    Y: str = "row_2_float_0"
    dY: str = "row_2_float_1"
    dY2: str = "row_2_float_2"
    FreqNum: str = "row_2_float_3"  # GLONASS
    Z: str = "row_3_float_0"
    dZ: str = "row_3_float_1"
    dZ2: str = "row_3_float_2"
    GPSWeek: str = "row_5_float_2"  # GPS, QZSS, IRNSS
    TGD: str = "row_6_float_2"  # GPS, QZSS
    URA: str = "row_2_float_3"  # SBAS


edf = EphemerisDataframeColumns()


def lazy_read(rinex_nav_file_path: Path) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    df = pl.scan_csv(
        rinex_nav_file_path,
        has_header=False,
        separator="\x1f",
        quote_char=None,
        new_columns=["lines"],
        infer_schema=False,
        missing_utf8_is_empty_string=True
    ).with_row_index("i")
    last_header_row = (
        df.filter(pl.col("lines").str.contains("END OF HEADER"))
        .select(pl.col("i").first()).collect()
        .item()
    )
    return df.slice(0, last_header_row), df.slice(last_header_row)

def parse_header(rinex_nav_file_path: Path) -> pl.DataFrame:
    lazy_header, _ = lazy_read(rinex_nav_file_path)
    df = lazy_header.collect()
    return df


def record_float_exprs(df_col: str, offset: int, n_floats: int):
    float_field_length = 19
    # casting with strict=False allows for fields to be empty, otherwise casting to float fails on those fields; not all
    # fields are populated for all constellations
    return  [pl.col(df_col).str.slice(offset+i_float*float_field_length,float_field_length).str.strip_chars().cast(pl.Float64, strict=False).alias(f"row_{df_col}_float_{i_float}") for i_float in range(0,n_floats)]


@timeit
def parse_records(rinex_nav_file_path: Path) -> pl.DataFrame:
    _, lazy_records = lazy_read(rinex_nav_file_path)
    df = lazy_records.collect().drop("i")
    # Assign record ID and row number within the record
    df = df.with_columns(record_id=pl.col("lines").str.slice(0, 1).is_in(CONSTELLATIONS).cum_sum()).filter(pl.col("record_id") > 0).with_columns(
            block_row=pl.int_range(0, pl.len()).over("record_id")
        )
    df = df.pivot(
            on="block_row",
            index="record_id",
            values="lines",
    ).drop("record_id")
    # Split into fields, these are the same for all constellations, although
    # they can mean different things
    exprs = [
        pl.col("0").str.slice(0, 3).cast(pl.Categorical).alias("sv"),
        pl.col("0").str.slice(0,1).cast(pl.Categorical).alias("constellation"),
        pl.col("0").str.slice(1,2).cast(int).alias("prn"),
        pl.col("0").str.slice(4,4).cast(int).alias("year"),
        pl.col("0").str.slice(9,2).cast(int).alias("month"),
        pl.col("0").str.slice(12,2).cast(int).alias("day"),
        pl.col("0").str.slice(15,2).cast(int).alias("hour"),
        pl.col("0").str.slice(18,2).cast(int).alias("minute"),
        pl.col("0").str.slice(21,2).cast(int).alias("second"),
        pl.datetime(*(pl.col("0").str.slice(o, n).cast(int) for o, n in [(4, 4), (9, 2), (12, 2), (15, 2), (18, 2), (21, 2)])).alias("time"),
        *record_float_exprs("0",  23,3),
    ]
    for record_row in range(1, 8):
        exprs.extend(record_float_exprs(str(record_row),  4,4))
    df = df.with_columns(*exprs).drop((str(col) for col in range(0,8)))
    return df

def parse(file_path):
    header = parse_header(file_path)
    records = parse_records(file_path)
    return header, records

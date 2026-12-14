import argparse
import logging
import os
import re
from pathlib import Path
import georinex
import urllib.request
import urllib.error
import pandas as pd
import prx.util
import ftplib

from prx import converters, util
from prx.converters import anything_to_rinex_3
from prx.util import timestamp_to_mid_day
from prx.util import is_rinex_3_nav_file

log = logging.getLogger(__name__)

IGS_FTP_SERVER = {  # add other FTP server in case ESA server is down or removed
    # ftp_server_address: root_dir_of_daily_data
    "gssc.esa.int": "/gnss/data/daily/",
}

def nav_file_has_iono_corrections(file: Path):
    header = georinex.rinexheader(file)
    if "IONOSPHERIC CORR" in header:
        if "GPSA" in header["IONOSPHERIC CORR"]:
            return True
    else:
        return False

def paths_wrt_server_root_directory(mid_day: pd.Timestamp):
    files = [ f"BRDC00IGS_R_{mid_day.year}{mid_day.day_of_year:03}0000_01D_MN.rnx.gz", f"BRDM00DLR_S_{mid_day.year}{mid_day.day_of_year:03}0000_01D_MN.rnx.gz",]
    return [Path(f"{mid_day.year}/{mid_day.day_of_year:03}/{file}") for file in files]


def try_downloading_ephemerides(mid_day: pd.Timestamp, local_folder: Path):
    for file in paths_wrt_server_root_directory(mid_day):
        remote_file_path = Path(f"{mid_day.year}/{mid_day.day_of_year:03}/{file}")
        local_file = try_downloading_ephemerides_ftp(remote_file_path, local_folder)
        if not local_file:
            local_file = try_downloading_ephemerides_http(remote_file_path, local_folder)
        if not local_file:
            log.warning(f"Could not download broadcast ephemerides for {mid_day}")
        return local_file
    return None

def try_downloading_ephemerides_http(remote_file_path: Path, local_destination_folder: Path):
    # IGS BKG Rinex 3.04 mixed navigation file URLs follow this pattern:
    # https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2023/002/BRDC00IGS_R_20230020000_01D_MN.rnx.gz
    try:
        local_compressed_file = local_destination_folder / remote_file_path.name
        url = f"https://igs.bkg.bund.de/root_ftp/IGS/BRDC/{str(remote_file_path)}"
        urllib.request.urlretrieve(url, local_compressed_file)
        local_file = converters.compressed_to_uncompressed(local_compressed_file, remove_uncompressed=True)
        log.info(f"Downloaded broadcast ephemerides file from {url}")
        return local_file
    except Exception as e:
        log.warning(f"Could not download broadcast ephemerides file {remote_file_path}: {e}")
        return None


def try_downloading_ephemerides_ftp(remote_file_path: Path, local_destination_folder: Path):
    for server, remote_folder in IGS_FTP_SERVER.items():
        ftp_file = f"ftp://{server}/{remote_file_path}"
        local_compressed_file = local_destination_folder / remote_file_path.name
        urllib.request.urlretrieve(ftp_file, local_compressed_file)
        if not local_compressed_file.exists():
            log.warning(f"Could not download {ftp_file}")
            continue
        local_file = converters.compressed_to_uncompressed(local_compressed_file, remove_uncompressed=True)
        log.info(f"Downloaded broadcast ephemerides file {ftp_file}")
        if nav_file_has_iono_corrections(local_file):
            return local_file
        else:
            log.warning(
                f"{ftp_file} does not contain GPS ionospheric correction parameters..."
            )
            os.remove(local_file)
            continue
    return None

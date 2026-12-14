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
from prx.converters import anything_to_rinex_3, compressed_to_uncompressed
from prx.util import timestamp_to_mid_day
from prx.util import is_rinex_3_nav_file

log = logging.getLogger(__name__)

IGS_FTP_SERVER = {  # add other FTP server in case ESA server is down or removed
    # ftp_server_address: root_dir_of_daily_data
    "gssc.esa.int": "/gnss/data/daily/",
}

def nav_file_has_iono_corrections(file: Path):
    uncompressed_file = compressed_to_uncompressed(file)
    header = georinex.rinexheader(uncompressed_file)
    if "IONOSPHERIC CORR" in header:
        if "GPSA" in header["IONOSPHERIC CORR"]:
            return True
    else:
        return False

def remote_ephemeris_paths(mid_day: pd.Timestamp):
    files  = [ f"BRDC00IGS_R_{mid_day.year}{mid_day.day_of_year:03}0000_01D_MN.rnx.gz", f"BRDM00DLR_S_{mid_day.year}{mid_day.day_of_year:03}0000_01D_MN.rnx.gz",]
    paths = []
    paths.extend([f"ftp://gssc.esa.int/gnss/data/daily/{mid_day.year}/{mid_day.day_of_year:03}/{file}" for file in files])
    paths.extend([f"https://igs.bkg.bund.de/root_ftp/IGS/BRDC/{mid_day.year}/{mid_day.day_of_year:03}/{file}" for file in files])
    return paths


def download_ephemerides(mid_day: pd.Timestamp, local_folder: Path):
    for url in remote_ephemeris_paths(mid_day):
        local_file = download_remote_file(url, local_folder)
        urllib.request.urlretrieve(url, local_file)
        if not local_file.exists():
            continue
        if local_file is not None:
            if nav_file_has_iono_corrections(local_file):
                return local_file
            else:
                log.warning(f"Downloaded {url} but has no ionosphere corrections, trying next remote candidate if any left ...")
                continue
    log.warning(f"Could not download broadcast ephemerides for {mid_day}")
    return None

def download_remote_file(url: str, local_destination_folder: Path):
    try:
        local_file = local_destination_folder / url.split("/")[-1]
        urllib.request.urlretrieve(url, local_file)
        if local_file.exists():
            log.info(f"Downloaded {url} to {local_file}")
            return local_file
        return None
    except Exception as e:
        log.error(f"Could not download broadcast ephemerides file {url}: {e}")
        return None

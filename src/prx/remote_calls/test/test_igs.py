import pandas as pd
from prx.remote_calls.igs import download_ephemerides, remote_ephemeris_paths, download_remote_file, \
    nav_file_has_iono_corrections


def test_remote_ephemeris_paths():
    assert remote_ephemeris_paths(pd.Timestamp("20230102T00:00")) == [
        "ftp://gssc.esa.int/gnss/data/daily/2023/002/BRDC00IGS_R_20230020000_01D_MN.rnx.gz",
        "ftp://gssc.esa.int/gnss/data/daily/2023/002/BRDM00DLR_S_20230020000_01D_MN.rnx.gz",
        "https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2023/002/BRDC00IGS_R_20230020000_01D_MN.rnx.gz",
        "https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2023/002/BRDM00DLR_S_20230020000_01D_MN.rnx.gz",
    ]

def test_download_ephemerides(tmp_path_factory):
    local_folder = tmp_path_factory.mktemp("test_download_ephemerides")
    local_file = download_ephemerides(pd.Timestamp("20230102T00:00"), local_folder)
    assert local_file is not None
    assert local_file.exists()
    assert local_file.stat().st_size > 0
    assert local_file.suffix == ".gz"

def test_download_remote_file(tmp_path_factory):
    for url in remote_ephemeris_paths(pd.Timestamp("20230102T00:00")):
        local_folder = tmp_path_factory.mktemp("test_downloads")
        local_file = download_remote_file(url, local_folder)
        assert local_file is not None
        assert local_file.exists()
        assert local_file.name == url.split("/")[-1]


def test_iono_corr_availability(set_up_test):
    assert nav_file_has_iono_corrections(set_up_test["test_nav_file"])

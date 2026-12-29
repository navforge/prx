from pathlib import Path
from urllib.error import URLError

import pandas as pd
import pytest

from prx.remote_calls.igs import (
    download_first_available_navigation_file,
    remote_navigation_file_paths,
    download_remote_file,
    nav_file_has_iono_corrections,
)


def test_remote_navigation_file_paths():
    assert remote_navigation_file_paths(pd.Timestamp("20230102T00:00")) == [
        "ftp://gssc.esa.int/gnss/data/daily/2023/002/BRDC00IGS_R_20230020000_01D_MN.rnx.gz",
        "ftp://gssc.esa.int/gnss/data/daily/2023/002/BRDM00DLR_S_20230020000_01D_MN.rnx.gz",
        "https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2023/002/BRDC00IGS_R_20230020000_01D_MN.rnx.gz",
        "https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2023/002/BRDM00DLR_S_20230020000_01D_MN.rnx.gz",
    ]


def test_navigation_file_fallback_after_download_error(tmp_path, monkeypatch):
    day = pd.Timestamp("20230102T00:00")
    urls = remote_navigation_file_paths(day)
    fixture = (
        Path(__file__).parent
        / "test_data"
        / "BRDC00IGS_R_20220010000_01D_MN_header_and_one_ephemeris.rnx.gz"
    )
    attempts = []

    def retrieve(url, destination):
        attempts.append(url)
        if url == urls[0]:
            destination.write_bytes(b"partial")
            raise URLError("interrupted transfer")
        destination.write_bytes(fixture.read_bytes())

    monkeypatch.setattr("urllib.request.urlretrieve", retrieve)
    result = download_first_available_navigation_file(day, tmp_path)

    assert attempts == urls[:2]
    assert result == tmp_path / Path(urls[1]).name
    assert result.read_bytes() == fixture.read_bytes()
    assert not (tmp_path / Path(urls[0]).name).exists()
    assert not list(tmp_path.glob(".download_*"))


def test_navigation_files_exhaust_unavailable_sources(tmp_path, monkeypatch):
    day = pd.Timestamp("20230102T00:00")
    attempts = []

    def unavailable(url, destination):
        attempts.append(url)
        raise URLError("unavailable")

    monkeypatch.setattr("urllib.request.urlretrieve", unavailable)
    assert download_first_available_navigation_file(day, tmp_path) is None
    assert attempts == remote_navigation_file_paths(day)
    assert not list(tmp_path.iterdir())


@pytest.mark.makes_remote_calls
def test_download_first_available_navigation_file(tmp_path_factory):
    local_folder = tmp_path_factory.mktemp("test_download_ephemerides")
    local_file = download_first_available_navigation_file(
        pd.Timestamp("20230102T00:00"), local_folder
    )
    assert local_file is not None
    assert local_file.exists()
    assert local_file.stat().st_size > 0
    assert local_file.suffix == ".gz"


@pytest.mark.makes_remote_calls
def test_download_remote_file(tmp_path_factory):
    for url in remote_navigation_file_paths(pd.Timestamp("20230102T00:00")):
        local_folder = tmp_path_factory.mktemp("test_downloads")
        local_file = download_remote_file(url, local_folder)
        assert local_file is not None
        assert local_file.exists()
        assert local_file.name == url.split("/")[-1]


def test_iono_corr_availability():
    assert nav_file_has_iono_corrections(
        Path(__file__).parent
        / "test_data"
        / "BRDC00IGS_R_20220010000_01D_MN_header_and_one_ephemeris.rnx.gz"
    )

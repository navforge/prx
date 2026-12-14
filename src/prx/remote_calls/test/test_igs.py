from pathlib import Path

import pandas as pd

from prx.remote_calls import igs


def test_paths_wrt_server_root_directory():
    assert igs.paths_wrt_server_root_directory(pd.Timestamp("20230102T00:00")) == [
        Path("2023/002/BRDC00IGS_R_20230020000_01D_MN.rnx.gz"),
        Path("2023/002/BRDM00DLR_S_20230020000_01D_MN.rnx.gz")
    ]
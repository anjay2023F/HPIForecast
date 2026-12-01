import pandas as pd

from src.config import Config
from src.evaluate import get_tuning_rows


def test_tuning_targets_do_not_enter_holdout():
    cfg = Config(
        holdout_start_year=2018,
        horizon_q=4
    )

    labeled = pd.DataFrame({
        "yr": [2016, 2017, 2018],
        "t": [2016 * 4, 2017 * 4, 2018 * 4],
        "target": [3.0, 4.0, 5.0]
    })

    tuning = get_tuning_rows(labeled, cfg)
    cutoff = cfg.holdout_start_year * 4

    assert not tuning.empty
    assert (tuning["yr"] < 2018).all()
    assert (tuning["t"] + cfg.horizon_q < cutoff).all()
    assert tuning["yr"].tolist() == [2016]
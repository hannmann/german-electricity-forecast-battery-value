from __future__ import annotations

import pandas as pd

from power_value.forecasting import monthly_blocks


def test_monthly_blocks_are_nonoverlapping_and_expanding_safe() -> None:
    blocks = list(monthly_blocks("2023-01-01", "2023-04-01"))
    assert len(blocks) == 3
    assert blocks[0][1] == blocks[1][0]
    for start, end in blocks:
        assert start < end
        training_end = start - pd.Timedelta(hours=1)
        assert training_end < start

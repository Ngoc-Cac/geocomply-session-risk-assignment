import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from session_risk.preprocessing.imputation import KMeansImputer


def test_fills_only_missing_consistency_with_the_training_cluster_mean():
    training = pd.DataFrame(
        {
            "handshake_ms": [-10, -9, -8, -1, 0, 9, 10],
            "sensor_consistency": [-1.0, -1.0, 0.5, 0.75, 0.75, np.nan, np.nan],
        }
    )
    held_out = pd.DataFrame(
        {
            "handshake_ms": [-10, 10, 10],
            "sensor_consistency": [np.nan, np.nan, 0.2],
        },
        index=[4, 9, 2],
    )

    imputer = KMeansImputer(("handshake_ms",), 3, 42)
    result = imputer.fit(training).transform(held_out)

    # The cluster around 10 has no observed values, so it uses the global mean.
    assert_frame_equal(result, held_out.assign(sensor_consistency=[-0.5, 0.0, 0.2]))

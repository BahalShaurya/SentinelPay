import numpy as np
import pandas as pd
from conftest import raw_rows

from features import BEHAVIOUR_FEATURES, SAFE_FEATURES, SENDER_BALANCE_FEATURES, SUSPECT_FEATURES, add_features


def test_headline_features_exclude_sender_balance_artifact():
    assert not set(SENDER_BALANCE_FEATURES) & set(BEHAVIOUR_FEATURES)
    assert set(BEHAVIOUR_FEATURES) < set(SAFE_FEATURES)
    assert not set(SUSPECT_FEATURES) & set(SAFE_FEATURES)


def test_flags_are_computed_per_row():
    f = add_features(raw_rows([
        {"amount": 5000.0, "oldbalanceOrg": 5000.0, "oldbalanceDest": 0.0, "step": 27},  # drains, empty dest
        {"amount": 100.0, "oldbalanceOrg": 5000.0, "type": "CASH_OUT", "step": 24},
        {"amount": 100.0, "oldbalanceOrg": 0.0},  # zero balance is NOT "drained"
    ]))
    assert f["orig_drained"].tolist() == [1, 0, 0]
    assert f["dest_empty_before"].tolist() == [1, 0, 0]
    assert f["is_transfer"].tolist() == [1, 0, 1]
    assert f["hour_of_day"].tolist() == [3, 0, 10]
    assert np.isclose(f["log_amount"].iloc[0], np.log1p(5000.0))


def test_post_payment_features_only_when_columns_present():
    pre = add_features(raw_rows([{}]))
    assert not set(SUSPECT_FEATURES) & set(pre.columns)  # the API never sends post-payment balances

    post = add_features(raw_rows([{"newbalanceOrig": 4000.0, "newbalanceDest": 1100.0}]))
    assert set(SUSPECT_FEATURES) <= set(post.columns)
    assert post["orig_balance_error"].iloc[0] == 0.0  # 4000 + 1000 - 5000


def test_single_row_and_index_preserved():
    df = raw_rows([{}, {}]).set_axis([10, 20])
    f = add_features(df)
    assert list(f.index) == [10, 20]
    assert isinstance(f, pd.DataFrame)

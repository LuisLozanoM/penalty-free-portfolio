from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from paper1.datasets import (
    PortfolioInstance,
    assign_betting_slates,
    build_betting_payoff_covariance,
    build_betting_selection_table,
    build_betting_slate_instances,
    build_equity_rolling_instances,
    betting_selection_frame_for_instance,
    compute_12_1_momentum_signal,
    devig_implied_probabilities,
    equity_evaluation_returns_for_instance,
    load_football_data_directory,
    load_football_data_1x2,
    load_kenneth_french_49_daily,
    subset_betting_instance_by_matches,
    subset_portfolio_instance,
    subset_portfolio_instance_by_labels,
)


def test_ff49_loader_parses_dates_and_numeric_returns(tmp_path):
    archive_path = tmp_path / "ff49_daily.zip"
    ff_text = "\n".join(
        [
            "This file was created from the Kenneth French Data Library.",
            "Date, Agric, Food",
            "20240102, 1.00, -99.99",
            "20240103, -0.50, 0.25",
            "",
            "Copyright 2026 Kenneth French",
        ]
    )
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("49_Industry_Portfolios_Daily.CSV", ff_text)

    returns = load_kenneth_french_49_daily(archive_path)

    assert list(returns.columns) == ["Agric", "Food"]
    assert list(returns.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert returns.loc[pd.Timestamp("2024-01-02"), "Agric"] == 0.01
    assert np.isnan(returns.loc[pd.Timestamp("2024-01-02"), "Food"])
    assert returns.loc[pd.Timestamp("2024-01-03"), "Food"] == 0.0025


def test_ff49_instance_generator_builds_expected_window_count():
    dates = pd.bdate_range("2024-01-01", "2024-05-31")
    returns = pd.DataFrame(
        {
            "Agric": np.linspace(0.001, 0.004, len(dates)),
            "Food": np.linspace(0.002, 0.005, len(dates)),
            "Oil": np.linspace(-0.001, 0.002, len(dates)),
        },
        index=dates,
    )

    instances = build_equity_rolling_instances(returns, estimation_days=20)

    assert [instance.as_of_date for instance in instances] == [
        pd.Timestamp("2024-01-31"),
        pd.Timestamp("2024-02-29"),
        pd.Timestamp("2024-03-29"),
        pd.Timestamp("2024-04-30"),
    ]
    assert all(instance.case_study == "equities" for instance in instances)
    assert all(instance.mu.shape == (3,) for instance in instances)
    assert all(instance.sigma.shape == (3, 3) for instance in instances)


def test_football_data_loader_normalizes_columns(tmp_path):
    csv_path = tmp_path / "epl.csv"
    csv_path.write_text(
        "\n".join(
            [
                "Div,Date,HomeTeam,AwayTeam,FTR,B365H,B365D,B365A,PSH,PSD,PSA",
                "E0,05/01/2024,Arsenal,Chelsea,H,2.00,3.40,4.10,2.10,3.30,4.00",
                "E0,06/01/2024,Liverpool,Everton,D,1.80,3.60,4.60,1.85,3.55,4.40",
            ]
        ),
        encoding="utf-8",
    )

    matches = load_football_data_1x2(csv_path, season="2023/2024")

    assert list(matches.columns[:8]) == [
        "date",
        "league",
        "home_team",
        "away_team",
        "result",
        "odds_home",
        "odds_draw",
        "odds_away",
    ]
    assert matches.loc[0, "odds_home"] == 2.10
    assert matches.loc[0, "league"] == "E0"
    assert matches.loc[0, "season"] == "2023/2024"
    assert matches.loc[0, "match_id"] == "E0|20240105|Arsenal|Chelsea"


def test_football_data_loader_drops_rows_without_any_complete_bookmaker_triplet(tmp_path):
    csv_path = tmp_path / "epl_sparse.csv"
    csv_path.write_text(
        "\n".join(
            [
                "Div,Date,HomeTeam,AwayTeam,FTR,B365H,B365D,B365A,PSH,PSD,PSA",
                "E0,05/01/2024,Arsenal,Chelsea,H,2.00,3.40,4.10,2.10,3.30,4.00",
                "E0,06/01/2024,Liverpool,Everton,D,,,,,,",
            ]
        ),
        encoding="utf-8",
    )

    matches = load_football_data_1x2(csv_path)

    assert len(matches) == 1
    assert matches.iloc[0]["home_team"] == "Arsenal"


def test_football_data_directory_loader_combines_multiple_files(tmp_path):
    first = tmp_path / "E0_2324.csv"
    second = tmp_path / "SP1_2324.csv"
    content = "\n".join(
        [
            "Div,Date,HomeTeam,AwayTeam,FTR,B365H,B365D,B365A,PSH,PSD,PSA",
            "E0,05/01/2024,Arsenal,Chelsea,H,2.00,3.40,4.10,2.10,3.30,4.00",
        ]
    )
    first.write_text(content, encoding="utf-8")
    second.write_text(content.replace("E0", "SP1").replace("Arsenal", "Real Madrid").replace("Chelsea", "Barcelona"), encoding="utf-8")

    matches = load_football_data_directory(tmp_path)

    assert len(matches) == 2
    assert tuple(matches["league"]) == ("E0", "SP1")
    assert set(matches["season"]) == {"2324"}


def test_betting_slate_builder_groups_matches_correctly():
    matches = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-10", "2024-01-11"]),
            "league": ["E0", "E0", "E0", "E0"],
            "home_team": ["A", "C", "E", "G"],
            "away_team": ["B", "D", "F", "H"],
            "result": ["H", "D", "A", "H"],
            "odds_home": [2.0, 2.1, 1.9, 2.2],
            "odds_draw": [3.4, 3.2, 3.5, 3.1],
            "odds_away": [4.1, 3.9, 4.2, 3.8],
            "consensus_home": [0.50, 0.45, 0.52, 0.46],
            "consensus_draw": [0.27, 0.29, 0.26, 0.30],
            "consensus_away": [0.23, 0.26, 0.22, 0.24],
            "match_id": ["m1", "m2", "m3", "m4"],
        }
    )

    assigned = assign_betting_slates(matches, window_days=3)
    instances = build_betting_slate_instances(matches, window_days=3, min_matches=2)

    assert assigned["slate_id"].nunique() == 2
    assert len(instances) == 2
    assert all(instance.case_study == "betting" for instance in instances)
    assert all(instance.metadata["num_selections"] == 6 for instance in instances)


def test_subset_portfolio_instance_uses_top_abs_signal_order_and_updates_metadata():
    instance = PortfolioInstance(
        instance_id="subset_case",
        case_study="equities",
        as_of_date=pd.Timestamp("2024-02-29"),
        labels=("A", "B", "C", "D"),
        mu=np.array([0.01, -0.07, 0.03, 0.05], dtype=float),
        sigma=np.eye(4),
        metadata={"source": "unit-test"},
    )

    subset = subset_portfolio_instance(instance, 2, method="top_abs_signal")

    assert subset.labels == ("B", "D")
    np.testing.assert_allclose(subset.mu, [-0.07, 0.05])
    assert subset.metadata["original_num_assets"] == 4
    assert subset.metadata["subset_size"] == 2
    assert subset.metadata["subset_method"] == "top_abs_signal"
    assert subset.metadata["subset_indices"] == (1, 3)


def test_subset_portfolio_instance_by_labels_preserves_requested_order():
    instance = PortfolioInstance(
        instance_id="subset_labels_case",
        case_study="equities",
        as_of_date=pd.Timestamp("2024-02-29"),
        labels=("A", "B", "C", "D"),
        mu=np.array([0.01, -0.07, 0.03, 0.05], dtype=float),
        sigma=np.arange(16, dtype=float).reshape(4, 4),
        metadata={"source": "unit-test"},
    )

    subset = subset_portfolio_instance_by_labels(instance, ("D", "B"))

    assert subset.labels == ("D", "B")
    np.testing.assert_allclose(subset.mu, [0.05, -0.07])
    np.testing.assert_allclose(subset.sigma, instance.sigma[np.ix_([3, 1], [3, 1])])
    assert subset.metadata["subset_method"] == "explicit_labels"
    assert subset.metadata["subset_indices"] == (3, 1)
    assert subset.metadata["subset_labels"] == ("D", "B")


def test_betting_slate_builder_uses_global_date_order_when_not_grouped_by_league():
    matches = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-10", "2024-01-11", "2024-01-01", "2024-01-02"]),
            "league": ["E0", "E0", "SP1", "SP1"],
            "home_team": ["A", "B", "C", "D"],
            "away_team": ["a", "b", "c", "d"],
            "result": ["H", "D", "A", "H"],
            "odds_home": [2.0, 2.1, 1.9, 2.2],
            "odds_draw": [3.4, 3.2, 3.5, 3.1],
            "odds_away": [4.1, 3.9, 4.2, 3.8],
            "consensus_home": [0.50, 0.45, 0.52, 0.46],
            "consensus_draw": [0.27, 0.29, 0.26, 0.30],
            "consensus_away": [0.23, 0.26, 0.22, 0.24],
            "match_id": ["m1", "m2", "m3", "m4"],
        }
    )

    assigned = assign_betting_slates(matches, window_days=3, group_by_league=False)
    slate_map = dict(zip(assigned["match_id"], assigned["slate_id"], strict=False))

    assert slate_map["m3"] == slate_map["m4"]
    assert slate_map["m1"] == slate_map["m2"]
    assert slate_map["m1"] != slate_map["m3"]


def test_equity_evaluation_returns_for_instance_aligns_labels_and_window():
    dates = pd.bdate_range("2024-01-01", periods=6)
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
            "B": [0.00, 0.01, np.nan, 0.03, 0.02, 0.01],
            "C": [-0.01, 0.00, 0.01, 0.02, 0.03, 0.04],
        },
        index=dates,
    )
    instance = PortfolioInstance(
        instance_id="equity_eval_case",
        case_study="equities",
        as_of_date=dates[3],
        labels=("C", "A"),
        mu=np.array([0.1, 0.2]),
        sigma=np.eye(2),
        evaluation_window_start=dates[1],
        evaluation_window_end=dates[4],
    )

    frame = equity_evaluation_returns_for_instance(instance, returns)

    assert list(frame.columns) == ["C", "A"]
    assert list(frame.index) == [dates[1], dates[2], dates[3], dates[4]]
    assert np.isclose(frame.iloc[0, 0], 0.0)
    assert np.isclose(frame.iloc[-1, 1], 0.05)


def test_betting_selection_frame_for_instance_preserves_instance_label_order():
    matches = pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "date": pd.to_datetime(["2024-01-05", "2024-01-06"]),
            "league": ["E0", "E0"],
            "home_team": ["A", "C"],
            "away_team": ["B", "D"],
            "result": ["H", "D"],
            "odds_home": [2.0, 2.1],
            "odds_draw": [3.4, 3.2],
            "odds_away": [4.1, 3.9],
            "consensus_home": [0.50, 0.45],
            "consensus_draw": [0.27, 0.29],
            "consensus_away": [0.23, 0.26],
        }
    )
    base_instance = build_betting_slate_instances(matches, window_days=3, min_matches=1)[0]
    custom_instance = PortfolioInstance(
        instance_id=base_instance.instance_id,
        case_study=base_instance.case_study,
        as_of_date=base_instance.as_of_date,
        labels=("m2:A", "m1:H", "m2:D"),
        mu=np.array([0.0, 0.0, 0.0]),
        sigma=np.eye(3),
        evaluation_window_start=base_instance.evaluation_window_start,
        evaluation_window_end=base_instance.evaluation_window_end,
        metadata=base_instance.metadata,
    )

    selections = betting_selection_frame_for_instance(custom_instance, matches)

    assert tuple(selections["selection_id"]) == custom_instance.labels
    assert tuple(selections["realized_win"]) == (0, 1, 1)


def test_subset_betting_instance_by_matches_keeps_whole_match_blocks():
    matches = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-07"]),
            "league": ["E0", "E0", "E0"],
            "home_team": ["A", "C", "E"],
            "away_team": ["B", "D", "F"],
            "result": ["H", "D", "A"],
            "odds_home": [2.0, 2.1, 2.2],
            "odds_draw": [3.4, 3.2, 3.1],
            "odds_away": [4.1, 3.9, 3.8],
            "consensus_home": [0.50, 0.45, 0.30],
            "consensus_draw": [0.27, 0.29, 0.25],
            "consensus_away": [0.23, 0.26, 0.45],
            "match_id": ["m1", "m2", "m3"],
        }
    )
    instance = build_betting_slate_instances(matches, window_days=5, min_matches=1)[0]

    subset = subset_betting_instance_by_matches(instance, 2, method="top_abs_signal")
    subset_match_ids = {label.rsplit(":", 1)[0] for label in subset.labels}

    assert len(subset.labels) == 6
    assert subset_match_ids == {"m1", "m3"}
    assert subset.metadata["subset_num_matches"] == 2
    assert subset.metadata["subset_num_selections"] == 6


def test_devigged_probabilities_are_valid():
    probabilities = devig_implied_probabilities([2.0, 3.2, 4.0])

    assert np.isclose(probabilities.sum(), 1.0)
    assert np.all(probabilities > 0.0)


def test_12_1_momentum_signal_uses_correct_window():
    """The 12-1 momentum signal should use returns from [-lookback, -skip) days."""
    dates = pd.bdate_range("2024-01-01", periods=260)
    returns = pd.DataFrame(
        {
            "A": np.concatenate([np.full(239, 0.001), np.full(21, 0.05)]),
            "B": np.concatenate([np.full(239, 0.002), np.full(21, -0.01)]),
        },
        index=dates[:260],
    )

    signal = compute_12_1_momentum_signal(returns, lookback_days=252, skip_days=21)

    assert signal.shape == (2,)
    # The signal uses only days [-252:-21], which are the first 231 days
    # of our 260-day frame. Asset A has 0.001 there, B has 0.002.
    # The last 21 days (high/negative returns) should be excluded.
    expected_a = (1.001 ** 231) - 1.0
    expected_b = (1.002 ** 231) - 1.0
    assert np.isclose(signal[0], expected_a, rtol=1e-6)
    assert np.isclose(signal[1], expected_b, rtol=1e-6)


def test_betting_selection_covariance_matches_same_match_block_structure():
    matches = pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "date": pd.to_datetime(["2024-01-05", "2024-01-06"]),
            "league": ["E0", "E0"],
            "home_team": ["A", "C"],
            "away_team": ["B", "D"],
            "result": ["H", "D"],
            "odds_home": [2.0, 2.1],
            "odds_draw": [3.4, 3.2],
            "odds_away": [4.1, 3.9],
            "consensus_home": [0.50, 0.45],
            "consensus_draw": [0.27, 0.29],
            "consensus_away": [0.23, 0.26],
        }
    )
    selections = build_betting_selection_table(matches)
    covariance = build_betting_payoff_covariance(selections)

    assert covariance.shape == (6, 6)
    assert covariance[0, 1] < 0.0
    assert covariance[0, 3] == 0.0

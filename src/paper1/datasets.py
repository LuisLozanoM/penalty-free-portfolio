"""Public-data loaders and instance builders for Paper 1."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from zipfile import ZipFile

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_EQUITIES_DIR = DATA_DIR / "raw" / "equities"
RAW_BETTING_DIR = DATA_DIR / "raw" / "betting"
PROCESSED_EQUITIES_DIR = DATA_DIR / "processed" / "equities"
PROCESSED_BETTING_DIR = DATA_DIR / "processed" / "betting"
RESULTS_DIR = PROJECT_ROOT / "results"

FF49_MISSING_SENTINELS = (-99.99, -999.0)
DEFAULT_BOOKMAKER_TRIPLES_OPEN = (
    ("B365", ("B365H", "B365D", "B365A")),
    ("BW", ("BWH", "BWD", "BWA")),
    ("IW", ("IWH", "IWD", "IWA")),
    ("LB", ("LBH", "LBD", "LBA")),
    ("PS", ("PSH", "PSD", "PSA")),
    ("WH", ("WHH", "WHD", "WHA")),
    ("VC", ("VCH", "VCD", "VCA")),
    ("SO", ("SOH", "SOD", "SOA")),
    ("SB", ("SBH", "SBD", "SBA")),
    ("SJ", ("SJH", "SJD", "SJA")),
    ("GB", ("GBH", "GBD", "GBA")),
    ("UB", ("UBH", "UBD", "UBA")),
    ("BS", ("BSH", "BSD", "BSA")),
    ("Avg", ("AvgH", "AvgD", "AvgA")),
    ("Max", ("MaxH", "MaxD", "MaxA")),
    ("BbAv", ("BbAvH", "BbAvD", "BbAvA")),
    ("BbMx", ("BbMxH", "BbMxD", "BbMxA")),
)
DEFAULT_BOOKMAKER_TRIPLES_CLOSE = (
    ("B365C", ("B365CH", "B365CD", "B365CA")),
    ("PSC", ("PSCH", "PSCD", "PSCA")),
    ("WHC", ("WHCH", "WHCD", "WHCA")),
    ("VCC", ("VCCH", "VCCD", "VCCA")),
    ("AvgC", ("AvgCH", "AvgCD", "AvgCA")),
    ("MaxC", ("MaxCH", "MaxCD", "MaxCA")),
)


@dataclass(frozen=True)
class ProjectPaths:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = DATA_DIR
    raw_equities_dir: Path = RAW_EQUITIES_DIR
    raw_betting_dir: Path = RAW_BETTING_DIR
    processed_equities_dir: Path = PROCESSED_EQUITIES_DIR
    processed_betting_dir: Path = PROCESSED_BETTING_DIR
    results_dir: Path = RESULTS_DIR


@dataclass(frozen=True)
class PortfolioInstance:
    instance_id: str
    case_study: str
    as_of_date: pd.Timestamp
    labels: tuple[str, ...]
    mu: np.ndarray
    sigma: np.ndarray
    estimation_window_start: pd.Timestamp | None = None
    estimation_window_end: pd.Timestamp | None = None
    evaluation_window_start: pd.Timestamp | None = None
    evaluation_window_end: pd.Timestamp | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def ensure_standard_directories() -> ProjectPaths:
    paths = ProjectPaths()
    for path in (
        paths.raw_equities_dir,
        paths.raw_betting_dir,
        paths.processed_equities_dir,
        paths.processed_betting_dir,
        paths.results_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _read_text_from_source(path: str | Path, *, member_name: str | None = None) -> str:
    source = Path(path)
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            if member_name is None:
                members = [name for name in archive.namelist() if not name.endswith("/")]
                if len(members) != 1:
                    raise ValueError("Zip archives with multiple files require member_name.")
                member_name = members[0]
            with archive.open(member_name) as handle:
                return handle.read().decode("utf-8-sig")
    return source.read_text(encoding="utf-8-sig")


def _extract_ff49_table_lines(text: str) -> list[str]:
    lines = [line.strip() for line in text.splitlines()]
    header_idx = next(
        (index for index, line in enumerate(lines) if line.startswith("Date") or line.startswith(",Agric")),
        None,
    )
    if header_idx is None:
        raise ValueError("Could not locate the FF49 header row.")
    # If the header has no explicit date column name (starts with comma), prepend one
    if lines[header_idx].startswith(","):
        lines[header_idx] = "Date" + lines[header_idx]

    header = lines[header_idx]
    delimiter = "," if "," in header else None
    table_lines = [header]
    for line in lines[header_idx + 1 :]:
        if not line:
            if len(table_lines) > 1:
                break
            continue
        token = line.split(",", 1)[0].strip() if delimiter == "," else line.split()[0].strip()
        if not (token.isdigit() and len(token) == 8):
            if len(table_lines) > 1:
                break
            continue
        table_lines.append(line)

    if len(table_lines) == 1:
        raise ValueError("No daily return rows were found in the FF49 file.")
    return table_lines


def load_kenneth_french_49_daily(
    path: str | Path,
    *,
    member_name: str | None = None,
    missing_sentinels: Sequence[float] = FF49_MISSING_SENTINELS,
) -> pd.DataFrame:
    """Load the Kenneth French 49 industry daily file into decimal returns."""

    text = _read_text_from_source(path, member_name=member_name)
    table_lines = _extract_ff49_table_lines(text)
    header = table_lines[0]
    delimiter = "," if "," in header else None
    csv_buffer = StringIO("\n".join(table_lines))

    frame = pd.read_csv(
        csv_buffer,
        sep="," if delimiter == "," else r"\s+",
        engine="python",
        skipinitialspace=True,
    )
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.empty:
        raise ValueError("The FF49 daily table is empty.")

    date_column = frame.columns[0]
    dates = pd.to_datetime(frame[date_column].astype(str).str.strip(), format="%Y%m%d", errors="coerce")
    numeric = frame.drop(columns=[date_column]).apply(pd.to_numeric, errors="coerce")
    for sentinel in missing_sentinels:
        numeric = numeric.mask(numeric == float(sentinel))
    numeric = numeric / 100.0

    numeric.index = pd.DatetimeIndex(dates, name="date")
    numeric = numeric[~numeric.index.isna()]
    numeric = numeric.sort_index()
    return numeric


def sample_equity_rebalance_dates(
    returns: pd.DataFrame,
    *,
    estimation_days: int = 252,
    frequency: str = "M",
) -> list[pd.Timestamp]:
    if estimation_days <= 0:
        raise ValueError("estimation_days must be positive.")
    clean = returns.sort_index()
    if not isinstance(clean.index, pd.DatetimeIndex):
        raise ValueError("returns must be indexed by dates.")

    dates = clean.index[~clean.isna().all(axis=1)]
    if dates.empty:
        return []

    month_ends = dates.to_series().groupby(dates.to_period(frequency)).max().tolist()
    sampled: list[pd.Timestamp] = []
    for date in month_ends:
        end_loc = clean.index.get_loc(date)
        if isinstance(end_loc, slice):
            end_loc = end_loc.stop - 1
        if int(end_loc) + 1 < estimation_days:
            continue
        next_period_mask = clean.index.to_period(frequency) > date.to_period(frequency)
        if not bool(next_period_mask.any()):
            continue
        sampled.append(pd.Timestamp(date))
    return sampled


def compute_mean_return_signal(returns: pd.DataFrame) -> np.ndarray:
    return returns.mean(axis=0).to_numpy(dtype=float)


def compute_12_1_momentum_signal(
    returns: pd.DataFrame,
    *,
    lookback_days: int = 252,
    skip_days: int = 21,
) -> np.ndarray:
    if lookback_days <= skip_days:
        raise ValueError("lookback_days must exceed skip_days.")
    if len(returns) < lookback_days:
        raise ValueError("returns do not contain enough history for 12-1 momentum.")
    window = returns.iloc[-lookback_days:-skip_days]
    return ((1.0 + window).prod(axis=0) - 1.0).to_numpy(dtype=float)


def estimate_covariance_matrix(
    returns: pd.DataFrame,
    *,
    method: str = "sample",
    shrinkage: float = 0.1,
) -> np.ndarray:
    covariance = returns.cov().to_numpy(dtype=float)
    if method == "sample":
        return covariance
    if method == "diagonal_shrinkage":
        shrinkage = float(shrinkage)
        if not 0.0 <= shrinkage <= 1.0:
            raise ValueError("shrinkage must lie in [0, 1].")
        diagonal = np.diag(np.diag(covariance))
        return ((1.0 - shrinkage) * covariance) + (shrinkage * diagonal)
    raise ValueError(f"Unsupported covariance method: {method}")


def build_equity_rolling_instances(
    returns: pd.DataFrame,
    *,
    estimation_days: int = 252,
    rebalance_frequency: str = "M",
    signal_method: str = "mean",
    covariance_method: str = "sample",
    covariance_shrinkage: float = 0.1,
) -> list[PortfolioInstance]:
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("returns must be indexed by dates.")

    clean = returns.sort_index()
    rebalance_dates = sample_equity_rebalance_dates(
        clean,
        estimation_days=estimation_days,
        frequency=rebalance_frequency,
    )

    instances: list[PortfolioInstance] = []
    for rebalance_date in rebalance_dates:
        end_loc = clean.index.get_loc(rebalance_date)
        if isinstance(end_loc, slice):
            end_loc = end_loc.stop - 1
        start_loc = int(end_loc) + 1 - estimation_days
        estimation = clean.iloc[start_loc : int(end_loc) + 1]
        evaluation_mask = clean.index.to_period(rebalance_frequency) == (rebalance_date.to_period(rebalance_frequency) + 1)
        evaluation = clean.loc[evaluation_mask]
        if evaluation.empty:
            continue

        valid_columns = clean.columns[estimation.notna().all(axis=0) & evaluation.notna().all(axis=0)]
        if len(valid_columns) == 0:
            continue

        estimation_clean = estimation.loc[:, valid_columns]
        evaluation_clean = evaluation.loc[:, valid_columns]
        if signal_method == "mean":
            mu = compute_mean_return_signal(estimation_clean)
        elif signal_method == "12_1_momentum":
            mu = compute_12_1_momentum_signal(estimation_clean)
        else:
            raise ValueError(f"Unsupported signal method: {signal_method}")

        sigma = estimate_covariance_matrix(
            estimation_clean,
            method=covariance_method,
            shrinkage=covariance_shrinkage,
        )
        instances.append(
            PortfolioInstance(
                instance_id=f"equities_{rebalance_date.strftime('%Y%m%d')}",
                case_study="equities",
                as_of_date=pd.Timestamp(rebalance_date),
                labels=tuple(str(label) for label in valid_columns),
                mu=mu,
                sigma=sigma,
                estimation_window_start=pd.Timestamp(estimation_clean.index[0]),
                estimation_window_end=pd.Timestamp(estimation_clean.index[-1]),
                evaluation_window_start=pd.Timestamp(evaluation_clean.index[0]),
                evaluation_window_end=pd.Timestamp(evaluation_clean.index[-1]),
                metadata={
                    "num_assets": len(valid_columns),
                    "signal_method": signal_method,
                    "covariance_method": covariance_method,
                    "estimation_rows": len(estimation_clean),
                    "evaluation_rows": len(evaluation_clean),
                },
            )
        )
    return instances


def devig_implied_probabilities(odds: Sequence[float] | np.ndarray) -> np.ndarray:
    """Remove bookmaker overround using the proportional (multiplicative) method.

    Each implied probability 1/odds_i is divided by the total overround so that
    the de-vigged probabilities sum to 1.  Other methods (additive, power) exist
    and can give materially different probabilities; this choice should be noted
    in any downstream analysis.
    """
    odds_array = np.asarray(odds, dtype=float)
    if odds_array.shape != (3,):
        raise ValueError("odds must be a length-3 vector of decimal odds.")
    if np.any(~np.isfinite(odds_array)) or np.any(odds_array <= 1.0):
        raise ValueError("decimal odds must be finite and greater than 1.")
    implied = 1.0 / odds_array
    return implied / implied.sum()


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = frame.copy()
    renamed.columns = [str(column).replace("\ufeff", "").strip() for column in renamed.columns]
    return renamed


def _available_bookmaker_triples(
    columns: Iterable[str],
    *,
    odds_style: str,
    exclude_bookmakers: Sequence[str] = (),
) -> tuple[tuple[str, tuple[str, str, str]], ...]:
    available = set(columns)
    catalog = DEFAULT_BOOKMAKER_TRIPLES_CLOSE if odds_style == "closing" else DEFAULT_BOOKMAKER_TRIPLES_OPEN
    excluded = set(exclude_bookmakers)
    triples = []
    for bookmaker, trio in catalog:
        if bookmaker in excluded:
            continue
        if all(column in available for column in trio):
            triples.append((bookmaker, trio))
    return tuple(triples)


def load_football_data_1x2(
    path: str | Path,
    *,
    member_name: str | None = None,
    odds_style: str = "opening",
    dayfirst: bool = True,
    season: str | None = None,
    league_aliases: Mapping[str, str] | None = None,
    exclude_bookmakers: Sequence[str] = (),
) -> pd.DataFrame:
    """Normalize a football-data.co.uk CSV to a standard 1X2 schema."""

    text = _read_text_from_source(path, member_name=member_name)
    frame = _normalize_columns(pd.read_csv(StringIO(text)))
    if frame.empty:
        raise ValueError("The football-data file is empty.")

    column_lookup = {column.lower(): column for column in frame.columns}
    required = {
        "date": column_lookup.get("date"),
        "league": column_lookup.get("div") or column_lookup.get("league"),
        "home_team": column_lookup.get("hometeam"),
        "away_team": column_lookup.get("awayteam"),
        "result": column_lookup.get("ftr"),
    }
    missing_required = [key for key, value in required.items() if value is None]
    if missing_required:
        raise ValueError(f"Missing required football-data columns: {', '.join(missing_required)}")

    triples = _available_bookmaker_triples(
        frame.columns,
        odds_style=odds_style,
        exclude_bookmakers=exclude_bookmakers,
    )
    if not triples:
        raise ValueError("No complete 1X2 bookmaker triples were found in the football-data file.")

    normalized = pd.DataFrame(
        {
            "date": pd.to_datetime(frame[required["date"]], dayfirst=dayfirst, errors="coerce"),
            "league": frame[required["league"]].astype(str).str.strip(),
            "home_team": frame[required["home_team"]].astype(str).str.strip(),
            "away_team": frame[required["away_team"]].astype(str).str.strip(),
            "result": frame[required["result"]].astype(str).str.strip(),
        }
    )
    normalized = normalized.dropna(subset=["date"])
    normalized = normalized[normalized["result"].isin({"H", "D", "A"})].copy()
    if league_aliases is not None:
        normalized["league"] = normalized["league"].replace(dict(league_aliases))

    book_odds: list[np.ndarray] = []
    book_probs: list[np.ndarray] = []
    bookmaker_names: list[str] = []
    for bookmaker, trio in triples:
        odds = frame.loc[normalized.index, list(trio)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(odds).all(axis=1) & (odds > 1.0).all(axis=1)
        sanitized_odds = np.where(valid[:, None], odds, np.nan)
        inverse = np.where(valid[:, None], 1.0 / odds, np.nan)
        overround = np.nansum(inverse, axis=1)
        probs = inverse / overround[:, None]
        book_odds.append(sanitized_odds)
        book_probs.append(probs)
        bookmaker_names.append(bookmaker)

    odds_panel = np.stack(book_odds, axis=1)
    probs_panel = np.stack(book_probs, axis=1)
    valid_books = np.isfinite(odds_panel).all(axis=2)
    best_odds = np.full((len(normalized), 3), np.nan, dtype=float)
    consensus = np.full((len(normalized), 3), np.nan, dtype=float)
    for row_index in range(len(normalized)):
        if not np.any(valid_books[row_index]):
            continue
        row_odds = odds_panel[row_index, valid_books[row_index], :]
        row_probs = probs_panel[row_index, valid_books[row_index], :]
        best_odds[row_index] = np.max(row_odds, axis=0)
        consensus[row_index] = np.mean(row_probs, axis=0)
    num_books = np.sum(valid_books, axis=1)

    normalized["odds_home"] = best_odds[:, 0]
    normalized["odds_draw"] = best_odds[:, 1]
    normalized["odds_away"] = best_odds[:, 2]
    normalized["consensus_home"] = consensus[:, 0]
    normalized["consensus_draw"] = consensus[:, 1]
    normalized["consensus_away"] = consensus[:, 2]
    normalized["num_books"] = num_books.astype(int)
    normalized["season"] = season
    normalized["source_file"] = Path(path).name
    normalized["match_id"] = normalized.apply(
        lambda row: f"{row['league']}|{row['date'].strftime('%Y%m%d')}|{row['home_team']}|{row['away_team']}",
        axis=1,
    )
    normalized = normalized.dropna(
        subset=[
            "odds_home",
            "odds_draw",
            "odds_away",
            "consensus_home",
            "consensus_draw",
            "consensus_away",
        ]
    )
    normalized = normalized.sort_values(["date", "league", "home_team", "away_team"]).reset_index(drop=True)
    return normalized


def load_football_data_directory(
    source: str | Path | Sequence[str | Path],
    *,
    pattern: str = "*.csv",
    odds_style: str = "opening",
    dayfirst: bool = True,
    league_aliases: Mapping[str, str] | None = None,
    exclude_bookmakers: Sequence[str] = (),
) -> pd.DataFrame:
    if isinstance(source, (str, Path)):
        source_path = Path(source)
        paths = sorted(source_path.glob(pattern)) if source_path.is_dir() else [source_path]
    else:
        paths = sorted(Path(path) for path in source)

    frames: list[pd.DataFrame] = []
    for path in paths:
        if not path.exists() or path.is_dir():
            continue
        season = path.stem.split("_", 1)[1] if "_" in path.stem else None
        frames.append(
            load_football_data_1x2(
                path,
                odds_style=odds_style,
                dayfirst=dayfirst,
                season=season,
                league_aliases=league_aliases,
                exclude_bookmakers=exclude_bookmakers,
            )
        )

    if not frames:
        raise ValueError("No football-data files were loaded from the requested source.")
    combined = pd.concat(frames, axis=0, ignore_index=True)
    combined = combined.sort_values(["date", "league", "home_team", "away_team"]).reset_index(drop=True)
    return combined


def build_betting_selection_table(matches: pd.DataFrame) -> pd.DataFrame:
    required_columns = {
        "match_id",
        "date",
        "league",
        "home_team",
        "away_team",
        "odds_home",
        "odds_draw",
        "odds_away",
        "consensus_home",
        "consensus_draw",
        "consensus_away",
        "result",
    }
    missing = required_columns - set(matches.columns)
    if missing:
        raise ValueError(f"matches are missing required columns: {', '.join(sorted(missing))}")

    selections = []
    for row in matches.itertuples(index=False):
        for outcome, odds_column, probability_column in (
            ("H", "odds_home", "consensus_home"),
            ("D", "odds_draw", "consensus_draw"),
            ("A", "odds_away", "consensus_away"),
        ):
            odds = float(getattr(row, odds_column))
            probability = float(getattr(row, probability_column))
            selections.append(
                {
                    "selection_id": f"{row.match_id}:{outcome}",
                    "match_id": row.match_id,
                    "date": pd.Timestamp(row.date),
                    "league": row.league,
                    "home_team": row.home_team,
                    "away_team": row.away_team,
                    "outcome": outcome,
                    "odds": odds,
                    "probability": probability,
                    "expected_value": (odds * probability) - 1.0,
                    "realized_win": int(row.result == outcome),
                }
            )
    return pd.DataFrame(selections)


def build_betting_payoff_covariance(selections: pd.DataFrame) -> np.ndarray:
    """Build the settlement payoff covariance matrix for simultaneous bets.

    Implements Sigma = D_o (diag(p) - p p^T) D_o restricted to within-match
    pairs.  Cross-match entries are zero under the assumption that match
    outcomes are independent.  To capture residual cross-match dependence, use
    the graph-prior residual-edge builder on top of this base covariance.

    De-vig method: proportional (multiplicative normalization of implied odds).
    """
    required_columns = {"match_id", "odds", "probability"}
    missing = required_columns - set(selections.columns)
    if missing:
        raise ValueError(f"selections are missing required columns: {', '.join(sorted(missing))}")

    odds = selections["odds"].to_numpy(dtype=float)
    probability = selections["probability"].to_numpy(dtype=float)
    match_ids = selections["match_id"].astype(str).tolist()
    size = len(selections)
    covariance = np.zeros((size, size), dtype=float)

    for left in range(size):
        covariance[left, left] = (odds[left] ** 2) * probability[left] * (1.0 - probability[left])
        for right in range(left + 1, size):
            if match_ids[left] != match_ids[right]:
                continue
            covariance[left, right] = -(odds[left] * probability[left]) * (odds[right] * probability[right])
            covariance[right, left] = covariance[left, right]
    return covariance


def assign_betting_slates(
    matches: pd.DataFrame,
    *,
    window_days: int = 3,
    group_by_league: bool = False,
) -> pd.DataFrame:
    if window_days <= 0:
        raise ValueError("window_days must be positive.")
    if "date" not in matches.columns:
        raise ValueError("matches must include a date column.")

    sort_columns = ["date", "league", "home_team", "away_team"] if not group_by_league else ["league", "date", "home_team", "away_team"]
    ordered = matches.sort_values(sort_columns).copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    group_columns = ["league"] if group_by_league and "league" in ordered.columns else []

    slate_ids: list[str] = []
    for _, group in ordered.groupby(group_columns, sort=False, dropna=False) if group_columns else [(None, ordered)]:
        current_start: pd.Timestamp | None = None
        counter = 0
        for index, row in group.iterrows():
            row_date = pd.Timestamp(row["date"]).normalize()
            if current_start is None or (row_date - current_start).days >= window_days:
                current_start = row_date
                counter += 1
            prefix = str(row["league"]) if group_by_league and "league" in row.index else "all"
            slate_ids.append((index, f"{prefix}_{current_start.strftime('%Y%m%d')}_{counter:03d}"))

    slate_series = pd.Series(dict(slate_ids))
    ordered["slate_id"] = ordered.index.to_series().map(slate_series)
    return ordered.reset_index(drop=True)


def sample_betting_slate_ids(
    matches: pd.DataFrame,
    *,
    window_days: int = 3,
    group_by_league: bool = False,
    min_matches: int = 1,
) -> list[str]:
    assigned = assign_betting_slates(matches, window_days=window_days, group_by_league=group_by_league)
    counts = assigned.groupby("slate_id").size()
    return sorted(counts[counts >= min_matches].index.tolist())


def build_betting_slate_instances(
    matches: pd.DataFrame,
    *,
    window_days: int = 3,
    group_by_league: bool = False,
    min_matches: int = 1,
) -> list[PortfolioInstance]:
    assigned = assign_betting_slates(matches, window_days=window_days, group_by_league=group_by_league)
    instances: list[PortfolioInstance] = []

    for slate_id, slate_matches in assigned.groupby("slate_id", sort=True):
        if len(slate_matches) < min_matches:
            continue
        selections = build_betting_selection_table(slate_matches)
        if selections.empty:
            continue
        instances.append(
            PortfolioInstance(
                instance_id=f"betting_{slate_id}",
                case_study="betting",
                as_of_date=pd.Timestamp(slate_matches["date"].max()),
                labels=tuple(selections["selection_id"].astype(str)),
                mu=selections["expected_value"].to_numpy(dtype=float),
                sigma=build_betting_payoff_covariance(selections),
                estimation_window_start=pd.Timestamp(slate_matches["date"].min()),
                estimation_window_end=pd.Timestamp(slate_matches["date"].max()),
                evaluation_window_start=pd.Timestamp(slate_matches["date"].min()),
                evaluation_window_end=pd.Timestamp(slate_matches["date"].max()),
                metadata={
                    "slate_id": slate_id,
                    "num_matches": len(slate_matches),
                    "num_selections": len(selections),
                    "leagues": tuple(sorted(slate_matches["league"].astype(str).unique())),
                    "match_ids": tuple(slate_matches["match_id"].astype(str)),
                },
            )
        )
    return instances


def subset_portfolio_instance(
    instance: PortfolioInstance,
    size: int,
    *,
    method: str = "top_abs_signal",
) -> PortfolioInstance:
    if size <= 0:
        raise ValueError("size must be positive.")
    if size > len(instance.labels):
        raise ValueError("size cannot exceed the instance universe size.")

    if size == len(instance.labels):
        return instance

    if method == "top_abs_signal":
        primary_scores = np.abs(instance.mu)
    elif method == "top_signal":
        primary_scores = np.asarray(instance.mu, dtype=float)
    elif method == "sequential":
        primary_scores = np.arange(len(instance.labels), 0, -1, dtype=float)
    else:
        raise ValueError(f"Unsupported subset method: {method}")

    ranking = sorted(
        range(len(instance.labels)),
        key=lambda index: (-float(primary_scores[index]), str(instance.labels[index]), index),
    )
    chosen = sorted(ranking[:size])
    subset_labels = tuple(instance.labels[index] for index in chosen)
    subset_mu = np.asarray(instance.mu, dtype=float)[chosen]
    subset_sigma = np.asarray(instance.sigma, dtype=float)[np.ix_(chosen, chosen)]

    metadata = dict(instance.metadata)
    metadata.update(
        {
            "original_num_assets": len(instance.labels),
            "subset_size": int(size),
            "subset_method": method,
            "subset_indices": tuple(int(index) for index in chosen),
        }
    )
    return PortfolioInstance(
        instance_id=f"{instance.instance_id}_n{size}",
        case_study=instance.case_study,
        as_of_date=instance.as_of_date,
        labels=subset_labels,
        mu=subset_mu,
        sigma=subset_sigma,
        estimation_window_start=instance.estimation_window_start,
        estimation_window_end=instance.estimation_window_end,
        evaluation_window_start=instance.evaluation_window_start,
        evaluation_window_end=instance.evaluation_window_end,
        metadata=metadata,
    )


def subset_portfolio_instance_by_labels(
    instance: PortfolioInstance,
    labels: Sequence[str],
) -> PortfolioInstance:
    if not labels:
        raise ValueError("labels must be non-empty.")

    missing = [label for label in labels if label not in instance.labels]
    if missing:
        raise ValueError(f"Requested labels are missing from the instance universe: {missing!r}")

    chosen = [instance.labels.index(label) for label in labels]
    metadata = dict(instance.metadata)
    metadata.update(
        {
            "original_num_assets": len(instance.labels),
            "subset_size": int(len(labels)),
            "subset_method": "explicit_labels",
            "subset_indices": tuple(int(index) for index in chosen),
            "subset_labels": tuple(str(label) for label in labels),
        }
    )
    return PortfolioInstance(
        instance_id=f"{instance.instance_id}_n{len(labels)}_fixed",
        case_study=instance.case_study,
        as_of_date=instance.as_of_date,
        labels=tuple(str(label) for label in labels),
        mu=np.asarray(instance.mu, dtype=float)[chosen],
        sigma=np.asarray(instance.sigma, dtype=float)[np.ix_(chosen, chosen)],
        estimation_window_start=instance.estimation_window_start,
        estimation_window_end=instance.estimation_window_end,
        evaluation_window_start=instance.evaluation_window_start,
        evaluation_window_end=instance.evaluation_window_end,
        metadata=metadata,
    )


def subset_betting_instance_by_matches(
    instance: PortfolioInstance,
    max_matches: int,
    *,
    method: str = "top_abs_signal",
) -> PortfolioInstance:
    if instance.case_study != "betting":
        raise ValueError("subset_betting_instance_by_matches expects a betting instance.")
    if max_matches <= 0:
        raise ValueError("max_matches must be positive.")

    match_to_indices: dict[str, list[int]] = {}
    match_order: list[str] = []
    for index, label in enumerate(instance.labels):
        match_id = str(label).rsplit(":", 1)[0]
        if match_id not in match_to_indices:
            match_to_indices[match_id] = []
            match_order.append(match_id)
        match_to_indices[match_id].append(index)
    match_position = {match_id: position for position, match_id in enumerate(match_order)}

    total_matches = len(match_order)
    if max_matches >= total_matches:
        return instance

    def _score(indices: list[int]) -> float:
        values = np.asarray(instance.mu, dtype=float)[indices]
        if method == "top_abs_signal":
            return float(np.max(np.abs(values)))
        if method == "top_signal":
            return float(np.max(values))
        if method == "sequential":
            match_id = str(instance.labels[indices[0]]).rsplit(":", 1)[0]
            return float(total_matches - match_position[match_id])
        raise ValueError(f"Unsupported subset method: {method}")

    ranked_matches = sorted(
        match_order,
        key=lambda match_id: (-_score(match_to_indices[match_id]), match_position[match_id], match_id),
    )
    chosen_matches = set(ranked_matches[:max_matches])
    chosen_indices = [index for index, label in enumerate(instance.labels) if str(label).rsplit(":", 1)[0] in chosen_matches]

    metadata = dict(instance.metadata)
    metadata.update(
        {
            "original_num_selections": len(instance.labels),
            "original_num_matches": total_matches,
            "subset_method": method,
            "subset_num_matches": int(max_matches),
            "subset_num_selections": int(len(chosen_indices)),
            "match_ids": tuple(match_id for match_id in match_order if match_id in chosen_matches),
            "subset_indices": tuple(int(index) for index in chosen_indices),
        }
    )
    return PortfolioInstance(
        instance_id=f"{instance.instance_id}_m{max_matches}",
        case_study=instance.case_study,
        as_of_date=instance.as_of_date,
        labels=tuple(instance.labels[index] for index in chosen_indices),
        mu=np.asarray(instance.mu, dtype=float)[chosen_indices],
        sigma=np.asarray(instance.sigma, dtype=float)[np.ix_(chosen_indices, chosen_indices)],
        estimation_window_start=instance.estimation_window_start,
        estimation_window_end=instance.estimation_window_end,
        evaluation_window_start=instance.evaluation_window_start,
        evaluation_window_end=instance.evaluation_window_end,
        metadata=metadata,
    )


def equity_evaluation_returns_for_instance(instance: PortfolioInstance, returns: pd.DataFrame) -> pd.DataFrame:
    if instance.case_study != "equities":
        raise ValueError("equity_evaluation_returns_for_instance expects an equities instance.")
    if instance.evaluation_window_start is None or instance.evaluation_window_end is None:
        raise ValueError("instance must carry evaluation window bounds.")

    frame = returns.sort_index().loc[instance.evaluation_window_start : instance.evaluation_window_end, list(instance.labels)]
    if frame.empty:
        raise ValueError(f"No evaluation returns found for instance {instance.instance_id}.")
    return frame.dropna(how="any")


def betting_selection_frame_for_instance(instance: PortfolioInstance, matches: pd.DataFrame) -> pd.DataFrame:
    if instance.case_study != "betting":
        raise ValueError("betting_selection_frame_for_instance expects a betting instance.")
    match_ids = tuple(str(match_id) for match_id in instance.metadata.get("match_ids", ()))
    if not match_ids:
        raise ValueError("betting instance metadata must include match_ids.")

    slate_matches = matches[matches["match_id"].astype(str).isin(match_ids)].copy()
    if slate_matches.empty:
        raise ValueError(f"No betting matches found for instance {instance.instance_id}.")

    slate_matches = slate_matches.sort_values(["date", "league", "home_team", "away_team"]).reset_index(drop=True)
    selections = build_betting_selection_table(slate_matches)
    selection_lookup = selections.set_index("selection_id")
    missing = [label for label in instance.labels if label not in selection_lookup.index]
    if missing:
        raise ValueError(f"Missing betting selections for instance {instance.instance_id}: {', '.join(missing[:5])}")
    aligned = selection_lookup.loc[list(instance.labels)].reset_index()
    return aligned

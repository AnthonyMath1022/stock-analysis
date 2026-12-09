"""Forecast a stock with the models in src/Machine Learning Model: its volatility with GARCH(1,1)
and the SVR-GARCH hybrid from svr_garch.py, its returns with ARMA.py. Each model is scored on
days it wasn't fitted on."""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from evaluation import CONFIDENCE, TRADING_DAYS

# That folder's name has spaces, so it can't be imported as a package; put it on the path instead.
sys.path.insert(0, str(Path(__file__).parent / "src" / "Machine Learning Model"))
from ARMA import ARMA  # noqa: E402
from svr_garch import SVRGARCH  # noqa: E402

LOOKBACK_DAYS = 5 * 365   # calendar days of prices the models are fitted and tested on
MIN_RETURNS = 250         # fewest daily returns worth fitting GARCH to, about a year
FORECAST_DAYS = 20        # trading days the price forecast runs ahead, about a month
RANGE = 0.95              # chance the price forecast's range should cover


@dataclass
class VolatilityForecast:
    """Daily volatility forecasts as fractions (0.015 = 1.5%). Each day's forecast only uses the
    returns before it, so it can be set against that day's actual move."""
    history: pd.DataFrame       # date index; GARCH, GARCH_SVR forecasts from the first day GARCH
                                # wasn't fitted on to the last close
    test_start: pd.Timestamp    # first day neither model was fitted on (the SVR was fitted on the
                                # forecasts before it)
    scores: pd.DataFrame        # GARCH, GARCH_SVR index; QLIKE, MSE over the test days, lower
                                # is better
    best: str                   # 'GARCH' or 'GARCH_SVR', whichever had the lower QLIKE
    ahead: np.ndarray           # the best model's forecast for each of the FORECAST_DAYS after
                                # the last close; GARCH's decay towards its long-run level
                                # carries the first day's forecast forward
    var: float                  # next day's 95% value at risk: the return only the worst 5% of days
                                # would fall below, negative

    @property
    def next_day(self) -> float:
        return float(self.ahead[0])

    @property
    def annual(self) -> float:
        """next_day annualised, comparable with RiskSummary.volatility."""
        return self.next_day * np.sqrt(TRADING_DAYS)


@dataclass
class PriceForecast:
    """The price over the FORECAST_DAYS trading days after the last close: ARMA's expected daily
    returns compounded from it, within a range sized by the volatility forecast."""
    path: pd.DataFrame      # one row per coming weekday (exchange holidays aren't known);
                            # expected (the median price), low, high (the RANGE interval)
    expected_return: float  # from the last close to the end of the path
    scores: pd.DataFrame    # ARMA, Mean (always the training mean) index; RMSE and hit rate over
                            # the same test days as VolatilityForecast


def _returns(close: pd.Series) -> pd.Series:
    """Daily log returns in percent, as the models expect, over the last LOOKBACK_DAYS."""
    close = close.dropna()
    close = close[close.index > close.index[-1] - pd.Timedelta(days=LOOKBACK_DAYS)]
    return 100 * np.log(close).diff().dropna()


def forecast_volatility(close: pd.Series) -> VolatilityForecast | None:
    """
    Fit GARCH(1,1) and SVR-GARCH to the last LOOKBACK_DAYS of daily closes, indexed by date, and
    forecast the next days' volatility. None if there's too little history or GARCH doesn't
    converge, so callers can carry on without.
    """
    returns = _returns(close)
    if len(returns) < MIN_RETURNS:
        return None
    model = SVRGARCH(returns).fit()
    if model.garch_fit_.convergence_flag != 0:
        return None

    scores = model.evaluate()
    best = scores["QLIKE"].idxmin()
    history = pd.concat([model.predict("svr"), model.predict("test")])[["GARCH", "GARCH_SVR"]]
    params = model.garch_fit_.params
    variances = [model.forecast()[f"{best}_variance"]]
    for _ in range(FORECAST_DAYS - 1):
        variances.append(params["omega"] + (params["alpha[1]"] + params["beta[1]"]) * variances[-1])
    ahead = np.sqrt(variances) / 100
    # GARCH fits Student's t errors; scale the quantile to unit variance to match the forecast.
    nu = params["nu"]
    quantile = stats.t.ppf(1 - CONFIDENCE, nu) * np.sqrt((nu - 2) / nu)
    return VolatilityForecast(
        history=history / 100,
        test_start=model.returns.index[model.n1],
        scores=scores,
        best=best,
        ahead=ahead,
        var=np.expm1(ahead[0] * quantile),   # zero-mean log return -> simple return
    )


def forecast_price(close: pd.Series, volatility: VolatilityForecast | None) -> PriceForecast | None:
    """
    Fit ARMA to the same returns as forecast_volatility and project the price FORECAST_DAYS
    trading days on from the last close. None without a volatility forecast to size the range, or
    if ARMA doesn't converge, so callers can carry on without.
    """
    if volatility is None:
        return None
    returns = _returns(close)
    model = ARMA().fit(returns.to_numpy())
    if not model.model_fit.mle_retvals.get("converged", True):
        return None

    last = np.log(close.dropna().iloc[-1])
    log_price = last + np.cumsum(model.predict(FORECAST_DAYS) / 100)
    spread = stats.norm.ppf(0.5 + RANGE / 2) * np.sqrt(np.cumsum(volatility.ahead ** 2))
    days = pd.bdate_range(returns.index[-1] + pd.offsets.BDay(), periods=FORECAST_DAYS)
    path = pd.DataFrame({"expected": np.exp(log_price), "low": np.exp(log_price - spread),
                         "high": np.exp(log_price + spread)}, index=days)
    return PriceForecast(
        path=path,
        expected_return=float(np.expm1(log_price[-1] - last)),
        scores=model.evaluate(returns.to_numpy()),
    )

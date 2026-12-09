from statsmodels.tsa.arima.model import ARIMA
import numpy as np
import pandas as pd

class ARMA:

    def __init__(self, order=(1, 0, 1)):
        self.order = order
        self.model = None
        self.model_fit = None

    def fit(self, data):
        self.model = ARIMA(data, order=self.order)
        self.model_fit = self.model.fit()
        return self

    def predict(self, steps=1):
        if self.model_fit is None:
            raise ValueError("Model must be fitted before prediction.")
        return self.model_fit.forecast(steps=steps)

    def get_params(self):
        if self.model_fit is None:
            raise ValueError("Model must be fitted to get parameters.")
        return self.model_fit.params

    def summary(self):
        if self.model_fit is None:
            raise ValueError("Model must be fitted to get summary.")
        return self.model_fit.summary()

    def evaluate(self, data, train_fraction=0.80):
        """
        Out-of-sample one-step forecasts: fit on the first 80%
        of data, then forecast each later value from the ones
        before it, keeping those parameters. The baseline
        always forecasts the training mean.

        RMSE: lower is better.
        Hit rate: share of nonzero values whose sign was
        forecast correctly.
        """
        data = np.asarray(data, dtype=float)
        n1 = int(train_fraction * len(data))

        train = ARMA(self.order).fit(data[:n1])
        test = data[n1:]

        forecasts = {
            "ARMA": train.model_fit.apply(data).predict(start=n1),
            "Mean": np.full(len(test), data[:n1].mean())
        }

        moved = test != 0

        return pd.DataFrame(
            {
                model: {
                    "RMSE": np.sqrt(np.mean((test - f) ** 2)),
                    "Hit rate": np.mean(
                        np.sign(f[moved]) == np.sign(test[moved])
                    )
                }
                for model, f in forecasts.items()
            }
        ).T

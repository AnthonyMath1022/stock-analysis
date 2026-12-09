from statsmodels.tsa.arima.model import VARMAX
import numpy as np

class VARX:
    
    def __init__(self, order=(1, 0), exog_order=(1, 0)):
        self.order = order
        self.exog_order = exog_order
        self.model = None

    def fit(self, endog, exog):
        self.model = VARMAX(endog, exog=exog, order=self.order)
        self.model_fit = self.model.fit()

    def predict(self, steps=1, exog=None):
        if self.model_fit is None:
            raise ValueError("Model must be fitted before prediction.")
        return self.model_fit.forecast(steps=steps, exog=exog)

    def get_params(self):
        if self.model_fit is None:
            raise ValueError("Model must be fitted to get parameters.")
        return self.model_fit.params

    def summary(self):
        if self.model_fit is None:
            raise ValueError("Model must be fitted to get summary.")
        return self.model_fit.summary()
"""Portable prediction artifact for a validation-approved regression blend."""
import numpy as np


class AveragedModels:
    def __init__(self, models, weights, context):
        self.models, self.weights, self.context = models, weights, context

    def predict(self, X):
        return np.sum([w*m.predict(X) for m, w in zip(self.models, self.weights)], axis=0)

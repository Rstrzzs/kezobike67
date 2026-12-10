"""Portable inference wrapper for a frozen affine calibration."""
from .pipeline import postprocess

class CalibratedPredictor:
    def __init__(self, base, scale, offset):
        self.base = base
        self.scale = scale
        self.offset = offset

    def predict(self, frame):
        return postprocess(self.scale * self.base.predict(frame) + self.offset, frame)

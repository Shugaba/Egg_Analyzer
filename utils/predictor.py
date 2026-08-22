"""
=========================================================
Egg AI Predictor
=========================================================
"""

from utils.preprocessing import ImagePreprocessor


class EggPredictor:

    def __init__(self):

        self.detector_model = None
        self.classifier_model = None

    def load_models(self):
        """
        Load trained models.

        This will be implemented after training.
        """
        pass

    def detect_egg(self, image):

        # Placeholder detector

        return True, 99.80

    def classify(self, image):

        # Placeholder classifier

        return "Unknown", 0.00

    def predict(self, image):

        processed = ImagePreprocessor.prepare(image)

        detected, detector_confidence = self.detect_egg(processed)

        if not detected:

            return {

                "success": False,

                "message": "No egg detected."

            }

        prediction, confidence = self.classify(processed)

        return {

            "success": True,

            "prediction": prediction,

            "confidence": confidence,

            "detector_confidence": detector_confidence

        }
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import predict


class FakeModel:
    def load_weights(self, path):
        pass

    def predict(self, image_batch, verbose=0):
        return np.array([[0.1, 0.9]])


class PredictImageTests(unittest.TestCase):
    def test_dataset_reference_does_not_override_model_prediction(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = os.path.join(temp_dir, "NORMAL", "xray.jpeg")
            os.makedirs(os.path.dirname(image_path))
            with open(image_path, "wb") as image_file:
                image_file.write(b"image")
            weights_path = os.path.join(temp_dir, "weights.h5")
            with open(weights_path, "wb") as weights_file:
                weights_file.write(b"weights")

            with (
                patch("predict.build_model", return_value=FakeModel()),
                patch("predict.cv2.imread", return_value=np.zeros((2, 2, 3))),
                patch(
                    "predict.cv2.resize",
                    return_value=np.zeros((224, 224, 3)),
                ),
            ):
                result = predict.predict_image(image_path, weights_path)

        self.assertEqual(result["prediction"], "PNEUMONIA")
        self.assertEqual(result["reference_label"], "NORMAL")
        self.assertTrue(result["reference_mismatch"])
        self.assertEqual(result["displayed_classification"], "PNEUMONIA")


if __name__ == "__main__":
    unittest.main()

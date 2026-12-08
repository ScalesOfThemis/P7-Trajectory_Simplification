import unittest
from polynomial_queries import evaluate_trajectory, range_query, similarity_query
from polynomial_fitting import fit_piecewise_polynomials

#bit of testing
class PolynomialQueryTests(unittest.TestCase):
    def setUp(self):
        self.trajectory = {"segments": [{
            "start_time": 0, "end_time": 10,
            "x_coefficients": [116.0, 0.1],
            "y_coefficients": [40.0, 0.1],
            "parameterization": "normalized"
        }]}

    def test_evaluate_polynomial_segment(self):
        lon, lat = evaluate_trajectory(self.trajectory, 5)
        self.assertAlmostEqual(lon, 116.05)
        self.assertAlmostEqual(lat, 40.05)

    def test_range_query_uses_polynomial_positions(self):
        data = {"one": self.trajectory}
        result = range_query(data, latitude=(40.04, 40.06),
                             longitude=(116.04, 116.06), step_length=1)
        self.assertEqual([row[0] for row in result], ["one"])

    def test_similarity_query(self):
        result = similarity_query({"same": self.trajectory}, self.trajectory,
                                  delta=0.1, step_length=1)
        self.assertEqual(result[0][0], "same")
        self.assertAlmostEqual(result[0][2], 1.0)

    def test_fit_produces_queryable_polynomials(self):
        import numpy as np
        points = np.array([[40.0,116.0,0],[40.1,116.1,5],[40.2,116.2,10]])
        fitted = fit_piecewise_polynomials(points, segment_size=3, degree=2)
        self.assertIsNotNone(evaluate_trajectory(fitted, 5))


if __name__ == "__main__":
    unittest.main()

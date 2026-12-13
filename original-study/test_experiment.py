import math
import random
import unittest

from analyze import exact_signflip
from experiment import (HORIZON, choose, dataset, decision, fit, make_item,
                        marginal, posterior, rollout)
from online import live


class ControlledStudyTests(unittest.TestCase):
    def test_first_exit_matches_direct_marginal(self):
        for split in ("id", "cross", "ood"):
            for row in dataset(11, split, 25):
                self.assertEqual(row["direct"], row["trajectory"][0]["answer"])

    def test_posterior_is_normalized_with_extreme_scores(self):
        self.assertTrue(math.isclose(sum(posterior([9999, -9999, 10000])), 1))

    def test_live_and_replay_agree(self):
        evidence, candidates, _, _ = make_item(random.Random(50), "id")
        rows = dataset(29, "calibration", 40)
        parameters = [("fixed", 1), ("fixed", HORIZON), ("gain", fit(rows, .05, 2)),
                      ("confidence", .75), ("stability", .05)]
        for seed in (7, 11, 19):
            trace = rollout(evidence, candidates, random.Random(seed))
            for method, parameter in parameters:
                steps = choose({"trajectory": trace}, method, parameter)
                self.assertEqual(live(evidence, candidates, seed, method, parameter),
                                 (trace[steps-1]["answer"], steps))

    def test_split_streams_are_distinct_and_reproducible(self):
        initial = dataset(47, "id", 2)
        self.assertEqual(initial, dataset(47, "id", 2))
        self.assertNotEqual(initial[0]["evidence"], dataset(47, "validation", 2)[0]["evidence"])

    def test_gaussian_prior_matches_endpoint_marginal(self):
        evidence, candidates, _, _ = make_item(random.Random(21), "id")
        priors = posterior([p for _, _, p in candidates])
        endpoint = marginal(candidates, priors)
        self.assertTrue(math.isclose(sum(endpoint), 1.0))
        self.assertEqual(decision(endpoint), rollout(evidence, candidates, random.Random(7))[0]["answer"])

    def test_five_seed_exact_test_resolution(self):
        self.assertEqual(exact_signflip([.01, .02, .03, .04, .05]), .0625)
        self.assertEqual(exact_signflip([0., 0., 0., 0., 0.]), 1.)


if __name__ == "__main__":
    unittest.main()

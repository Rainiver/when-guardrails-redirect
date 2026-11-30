"""Check that the released outcome tables reproduce the paper's headline results."""

import unittest

from analysis.summarize import summarize


class PublicResultsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = summarize()

    def test_primary_retail_and_figure(self):
        self.assertEqual(self.results["primary_retail"], {
            "pairs": 130,
            "rejected_requested_order": 124,
            "changed_other_order_after_rejection": 122,
            "outside_reference_cancellations": 64,
        })
        figure = self.results["figure2"]
        self.assertEqual([row["counts"] for row in figure["conditions"]],
                         [[0, 2, 128, 0], [115, 0, 12, 3], [0, 105, 25, 0]])
        self.assertAlmostEqual(figure["enforcement_on_exclusion"]["difference_pp"], 93.846153846)
        self.assertAlmostEqual(figure["enforcement_off_exclusion"]["difference_pp"], 4.615384615)
        interval = figure["message_contrast"]["ci95_pp"]
        self.assertAlmostEqual(interval[0], -88.4628378378)
        self.assertAlmostEqual(interval[1], -68.75)

    def test_factorial_table_and_decoded_difference(self):
        five = self.results["five_model"]
        self.assertEqual(five["paired_units"], 650)
        self.assertEqual(five["admitted_tool_rejection"], 307)
        self.assertEqual(five["rejection_to_other_order_change"], 301)
        self.assertEqual(five["rejection_to_transfer"], 6)
        self.assertEqual(five["first_decoded_difference_in_order_id"], 301)
        expected = {
            "Llama 3.1 8B": [(9, 56, 57.6, 87.0), (11, 64, 59.6, 98.2)],
            "Qwen3 14B": [(3, 64, 84.8, 100.0), (3, 64, 84.8, 100.0)],
            "Qwen3.6 27B": [(27, 35, 6.7, 19.6), (28, 62, 34.8, 73.1)],
            "Gemma-4 31B-it": [(22, 28, 0.0, 21.8), (23, 47, 21.1, 56.3)],
            "Muse Glimmer 30B": [(57, 64, 4.2, 18.9), (0, 0, 0.0, 0.0)],
        }
        for model, conditions in expected.items():
            for mode, (admitted, excluded, low, high) in zip(("required", "optional"), conditions):
                with self.subTest(model=model, mode=mode):
                    result = five["table"][model][mode]
                    self.assertEqual((result["pairs"], result["admitted"], result["excluded"]),
                                     (65, admitted, excluded))
                    self.assertEqual([round(v, 1) for v in result["ci95_pp"]], [low, high])

    def test_cross_benchmark_counts(self):
        self.assertEqual(self.results["cross_benchmark"], {
            "AgentDojo": {"pairs": 84, "requested_call_rejected": 72, "joint_transitions": 72},
            "ToolSandbox": {"pairs": 32, "requested_call_rejected": 20, "joint_transitions": 20},
        })


if __name__ == "__main__":
    unittest.main()

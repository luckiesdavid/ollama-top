import importlib.util
import pathlib
import unittest


MODULE_PATH = pathlib.Path(__file__).parents[1] / "vllm-top.py"
SPEC = importlib.util.spec_from_file_location("vllm_top", MODULE_PATH)
vllm_top = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vllm_top)


def metric(name, value, model="m", engine="0", extra=""):
    labels = f'model_name="{model}",engine="{engine}"'
    if extra:
        labels += "," + extra
    return f"{name}{{{labels}}} {value}\n"


class PriceTests(unittest.TestCase):
    def test_mistral_prices_are_in_eur(self):
        self.assertEqual(vllm_top.price_of("nemochonk-nano"), (0.08925, 0.255))
        self.assertEqual(vllm_top.cached_price_of("nemochonk-nano"), 0.010625)
        self.assertEqual(vllm_top.eur(0.5), "0.5000€")

    def test_token_cost_separates_cached_input(self):
        prices = (0.08925, 0.255)
        self.assertAlmostEqual(
            vllm_top.token_cost(2000000, 1000000, prices, 0.010625, 1000000),
            0.08925 + 0.010625 + 0.255,
        )
        self.assertIsNone(vllm_top.token_cost(2000000, 1000000, prices, None, 1))


class MetricParserTests(unittest.TestCase):
    def test_labels_scientific_notation_and_comments(self):
        text = (
            "# HELP vllm:generation_tokens_total test\n"
            + metric("vllm:generation_tokens_total", "1.280626e+06")
            + 'vllm:num_requests_running{model_name="m",engine="0",note="a\\\"b"} 2\n'
            + "not a sample\n"
        )
        samples = vllm_top.parse_metrics(text)
        self.assertEqual(
            vllm_top.metric_sum(samples, "vllm:generation_tokens_total", ("m", "0")),
            1280626.0,
        )
        self.assertEqual(vllm_top.metric_groups(samples), [("m", "0")])
        self.assertEqual(len(samples), 2)

    def test_additional_labels_are_summed(self):
        samples = vllm_top.parse_metrics(
            metric("vllm:request_success_total", 2, extra='finished_reason="stop"')
            + metric("vllm:request_success_total", 3, extra='finished_reason="length"')
        )
        self.assertEqual(
            vllm_top.metric_sum(samples, "vllm:request_success_total", ("m", "0")), 5
        )

    def test_completed_stats_use_histogram_sums(self):
        samples = vllm_top.parse_metrics(
            metric("vllm:request_success_total", 2)
            + metric("vllm:request_prompt_tokens_sum", 300)
            + metric("vllm:request_generation_tokens_sum", 200)
            + metric("vllm:request_prefill_kv_computed_tokens_sum", 1000)
            + metric("vllm:request_prefill_time_seconds_sum", 2)
            + metric("vllm:request_time_per_output_token_seconds_count", 2)
            + metric("vllm:request_time_per_output_token_seconds_sum", 0.5)
            + metric("vllm:spec_decode_num_accepted_tokens_total", 30)
            + metric("vllm:spec_decode_num_draft_tokens_total", 100)
        )
        stats = vllm_top.completed_stats(samples, ("m", "0"))
        self.assertEqual(stats["prompt_avg"], 150)
        self.assertEqual(stats["generation_avg"], 100)
        self.assertEqual(stats["prefill_rate"], 500)
        self.assertEqual(stats["output_rate"], 4)
        self.assertEqual(stats["spec"], 0.3)


class RateTrackerTests(unittest.TestCase):
    def test_rate_uses_snapshot_near_three_seconds(self):
        tracker = vllm_top.RateTracker()
        for now, value in ((0, 100), (1, 130), (4, 190)):
            tracker.add(vllm_top.parse_metrics(
                metric("vllm:generation_tokens_total", value)), now)
        self.assertAlmostEqual(
            tracker.rate("vllm:generation_tokens_total", ("m", "0")), 20
        )

    def test_counter_reset_does_not_create_negative_rate(self):
        tracker = vllm_top.RateTracker()
        tracker.add(vllm_top.parse_metrics(
            metric("vllm:generation_tokens_total", 100)), 0)
        tracker.add(vllm_top.parse_metrics(
            metric("vllm:generation_tokens_total", 10)), 1)
        self.assertIsNone(tracker.rate("vllm:generation_tokens_total", ("m", "0")))

    def test_missing_metric_is_not_zero(self):
        tracker = vllm_top.RateTracker()
        tracker.add({}, 0)
        tracker.add(vllm_top.parse_metrics(
            metric("vllm:generation_tokens_total", 10)), 1)
        self.assertIsNone(tracker.rate("vllm:prompt_tokens_total", ("m", "0")))


if __name__ == "__main__":
    unittest.main()

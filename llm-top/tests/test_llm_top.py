import copy
import importlib.util
import io
import pathlib
import sys
import time
import unittest
from unittest import mock


ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

import llm_top_common as common
import llm_top_ollama as ollama
import llm_top_vllm as vllm


SPEC = importlib.util.spec_from_file_location("llm_top_main", ROOT / "llm-top.py")
main = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(main)


def metric(name, value, model="m", engine="0", extra=""):
    labels = f'model_name="{model}",engine="{engine}"'
    if extra:
        labels += "," + extra
    return f"{name}{{{labels}}} {value}\n"


class CommonTests(unittest.TestCase):
    def test_model_names_and_prices_are_shared(self):
        self.assertEqual(common.short("hf.co/Org/Name-GGUF:Q4_K_M"), "Name")
        self.assertEqual(common.price_of("mistral-small-4-oc"), (0.1275, 0.51))
        self.assertEqual(common.price_of("nemochonk-nano"), (0.08925, 0.255))
        self.assertEqual(common.cached_price_of("nemochonk-nano"), 0.010625)
        registry = "registry.ollama.ai/library/nemochonk-nano:latest"
        self.assertEqual(common.base_name(registry), "nemochonk-nano:latest")
        self.assertEqual(common.price_of(registry), (0.08925, 0.255))
        self.assertEqual(common.cached_price_of(registry), 0.010625)
        self.assertEqual(
            common.price_of("registry.ollama.ai/namespace/mistral-small-4-oc:latest"),
            (0.1275, 0.51),
        )
        self.assertIsNone(common.price_of("unbekannt"))
        self.assertEqual(common.eur(0.5), "0.5000€")
        self.assertEqual(common.eur(1.25), "1.25€")

    def test_token_cost_separates_cached_input(self):
        prices = (0.08925, 0.255)
        # 1M normal input, 1M cached input und 1M output.
        self.assertAlmostEqual(
            common.token_cost(2000000, 1000000, prices, 0.010625, 1000000),
            0.08925 + 0.010625 + 0.255,
        )
        self.assertIsNone(common.token_cost(2000000, 1000000, prices, None, 1))
        self.assertIsNone(common.token_cost(2000000, 1000000, None, 0.010625, 0))

    def test_cost_summary_combines_backends_and_iso_week(self):
        # Mittwoch, 23.12.2026: Montag bis Sonntag ist die ISO-Woche.
        now = time.mktime((2026, 12, 23, 12, 0, 0, 0, 0, -1))
        ollama_history = {
            "total": {"eur": 0.121},
            "days": {
                "2026-12-20": {"eur": 0.100},  # vorige Woche
                "2026-12-21": {"eur": 0.010},
                "2026-12-23": {"eur": 0.001},
                "2026-12-28": {"eur": 0.010},  # nächste Woche
            },
        }
        vllm_history = {
            "total": {"eur": 0.242},
            "days": {
                "2026-12-20": {"eur": 0.200},
                "2026-12-21": {"eur": 0.020},
                "2026-12-23": {"eur": 0.002},
                "2026-12-28": {"eur": 0.020},
            },
            "coverage": {"snapshots": 2},
        }
        lines = common.cost_summary(ollama_history, vllm_history, now=now)
        self.assertEqual(len(lines), 3)
        self.assertIn("0.0030€", lines[0])
        self.assertIn("O 0.0010€ + v 0.0020€", lines[0])
        self.assertIn("0.0330€", lines[1])
        self.assertIn("O 0.0110€ + v 0.0220€", lines[1])
        self.assertIn("0.3630€", lines[2])
        self.assertIn("Teilsumme · Boot", lines[2])

    def test_cost_summary_marks_gaps_and_missing_backends(self):
        now = time.mktime((2026, 12, 23, 12, 0, 0, 0, 0, -1))
        date = "2026-12-23"
        ollama_history = {"days": {date: {"eur": 0.001}}}
        vllm_history = {
            "days": {date: {"eur": 0.002}},
            "day_gaps": {date: 1},
            "coverage": {"snapshots": 2},
        }
        lines = common.cost_summary(ollama_history, vllm_history, now=now)
        self.assertIn("≥0.0030€", lines[0])
        self.assertIn("1 Lücke", lines[0])

        missing_vllm = common.cost_summary(
            ollama_history, vllm._new_history(), now=now
        )
        self.assertIn("≥0.0010€", missing_vllm[0])
        self.assertIn("O 0.0010€ + v …", missing_vllm[0])

    def test_cost_summary_marks_unassigned_vllm_gaps(self):
        now = time.mktime((2026, 12, 23, 12, 0, 0, 0, 0, -1))
        date = "2026-12-23"
        ollama_history = {
            "total": {"eur": 0.001},
            "days": {date: {"eur": 0.001}},
        }
        vllm_history = {
            "total": {"eur": 0.002},
            "days": {date: {"eur": 0.002}},
            # Älterer Stand: globale Lücke, aber keine Tageszuordnung.
            "coverage": {"snapshots": 2, "baselines": 1},
        }
        lines = common.cost_summary(ollama_history, vllm_history, now=now)
        self.assertIn("≥0.0030€", lines[0])
        self.assertIn("Lücken möglich", lines[0])
        self.assertIn("≥0.0030€", lines[1])
        self.assertIn("Lücken möglich", lines[1])
        self.assertIn("≥0.0030€", lines[2])
        self.assertIn("1 Lücke", lines[2])

    def test_system_header_uses_common_system_values(self):
        with mock.patch.object(common, "ram", return_value=(50.0, 100.0)), \
                mock.patch.object(common, "net", return_value=None), \
                mock.patch.object(common, "gpu", return_value=None), \
                mock.patch.object(common, "ollama_service_status", return_value=None):
            lines = common.system_header("test", model_gb=12)
        self.assertIn("test", lines[0])
        self.assertIn("50.0/100 GB", lines[1])
        self.assertIn("Modelle 12 GB", lines[1])

    def test_system_header_displays_ollama_pause_status(self):
        with mock.patch.object(common, "ram", return_value=(50.0, 100.0)), \
                mock.patch.object(common, "net", return_value=None), \
                mock.patch.object(common, "gpu", return_value=None), \
                mock.patch.object(
                    common, "ollama_service_status",
                    return_value="Ollama pausiert · vLLM-Container aktiv",
                ):
            lines = common.system_header("test")
        self.assertTrue(any("Ollama pausiert" in line for line in lines))


class ServiceStatusTests(unittest.TestCase):
    def setUp(self):
        common._service_status.update(time=0.0, value=None)

    def tearDown(self):
        common._service_status.update(time=0.0, value=None)

    def test_active_model_switch_lock_has_priority(self):
        with mock.patch.object(common, "_wechsel_lock_active", return_value=True), \
                mock.patch.object(common.subprocess, "run") as run:
            status = common.ollama_service_status()
        self.assertEqual(status, "Ollama-Sperre aktiv · Modellwechsel läuft")
        run.assert_not_called()

    def test_inactive_ollama_and_vllm_container_shows_pause(self):
        with mock.patch.object(common, "_wechsel_lock_active", return_value=False), \
                mock.patch.object(common.subprocess, "run") as run:
            run.side_effect = [
                mock.Mock(returncode=3),
                mock.Mock(stdout="nemochonk\n"),
            ]
            status = common.ollama_service_status()
        self.assertEqual(status, "Ollama pausiert · vLLM-Container aktiv")


class VllmMetricTests(unittest.TestCase):
    def test_labels_scientific_notation_and_comments(self):
        text = (
            "# HELP vllm:generation_tokens_total test\n"
            + metric("vllm:generation_tokens_total", "1.280626e+06")
            + 'vllm:num_requests_running{model_name="m",engine="0",note="a\\\"b"} 2\n'
            + "not a sample\n"
        )
        samples = vllm.parse_metrics(text)
        self.assertEqual(
            vllm.metric_sum(samples, "vllm:generation_tokens_total", ("m", "0")),
            1280626.0,
        )
        self.assertEqual(vllm.metric_groups(samples), [("m", "0")])
        self.assertEqual(len(samples), 2)

    def test_additional_labels_are_summed(self):
        samples = vllm.parse_metrics(
            metric("vllm:request_success_total", 2, extra='finished_reason="stop"')
            + metric("vllm:request_success_total", 3, extra='finished_reason="length"')
        )
        self.assertEqual(
            vllm.metric_sum(samples, "vllm:request_success_total", ("m", "0")), 5
        )

    def test_completed_stats_use_histogram_sums(self):
        samples = vllm.parse_metrics(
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
        stats = vllm.completed_stats(samples, ("m", "0"))
        self.assertEqual(stats["prompt_avg"], 150)
        self.assertEqual(stats["generation_avg"], 100)
        self.assertEqual(stats["prefill_rate"], 500)
        self.assertEqual(stats["output_rate"], 4)
        self.assertEqual(stats["spec"], 0.3)

    def test_rate_uses_snapshot_near_three_seconds(self):
        tracker = vllm.RateTracker()
        for now, value in ((0, 100), (1, 130), (4, 190)):
            tracker.add(vllm.parse_metrics(
                metric("vllm:generation_tokens_total", value)), now)
        self.assertAlmostEqual(tracker.rate("vllm:generation_tokens_total", ("m", "0")), 20)

    def test_counter_reset_does_not_create_negative_rate(self):
        tracker = vllm.RateTracker()
        tracker.add(vllm.parse_metrics(metric("vllm:generation_tokens_total", 100)), 0)
        tracker.add(vllm.parse_metrics(metric("vllm:generation_tokens_total", 10)), 1)
        self.assertIsNone(tracker.rate("vllm:generation_tokens_total", ("m", "0")))

    def test_missing_metric_is_not_zero(self):
        tracker = vllm.RateTracker()
        tracker.add({}, 0)
        tracker.add(vllm.parse_metrics(metric("vllm:generation_tokens_total", 10)), 1)
        self.assertIsNone(tracker.rate("vllm:prompt_tokens_total", ("m", "0")))


class OllamaTests(unittest.TestCase):
    def test_log_patterns_extract_slot_values(self):
        match = ollama.RE_GEN.search(
            "n_gen = 42, tg = 12.3 t/s, tg_3s = 10.0"
        )
        self.assertIsNotNone(match)
        self.assertEqual(match.groups(), ("42", "12.3", "10.0"))
        match = ollama.RE_PP.search(
            "prompt processing, n_tokens = 100, progress = 0.5 50/100 tokens per second"
        )
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), "100")

    def test_generation_log_line_updates_slot(self):
        ollama.slots.clear()
        ollama.pending.clear()
        ollama.done.clear()
        ollama.assigned.clear()
        ollama.guess_model.clear()
        old_start = ollama.START
        ollama.START = 0
        self.addCleanup(setattr, ollama, "START", old_start)
        line = (
            "1700000000.000 host ollama: slot print_timing: id  0 | task 1 | "
            "n_gen = 10, tg = 5.0 t/s, tg_3s = 4.0"
        )
        with mock.patch.object(ollama, "model_of", return_value="m"):
            ollama.handle(line)
        self.assertEqual(ollama.slots[("m", 0)]["state"], "gen")
        self.assertEqual(ollama.slots[("m", 0)]["n_gen"], 10)


class OllamaStatisticsTests(unittest.TestCase):
    def setUp(self):
        ollama._reset_history_parser()
        ollama.runners = []
        ollama.log_runners = []
        self.addCleanup(ollama._reset_history_parser)

    @staticmethod
    def journal_line(ts, text, task=1, slot_id=0):
        return (
            f"{ts:.6f} host ollama: slot print_timing: id  {slot_id} | "
            f"task {task} | {text}"
        )

    def test_request_usage_distinguishes_incomplete_unknown_and_unpriced(self):
        complete = {
            "model": "mistral-small-4-oc", "prompt": 1000000,
            "gen": (500000, 10.0, 20.0),
        }
        usage, cost = ollama.request_usage(complete)
        self.assertEqual(usage["n"], 1)
        self.assertEqual(usage["in"], 1000000)
        self.assertEqual(usage["out"], 500000)
        self.assertEqual(usage["incomplete"], 0)
        self.assertEqual(usage["unpriced"], 0)
        self.assertAlmostEqual(cost, 0.1275 + 0.51 * 0.5)

        prefill_only = {
            "model": "mistral-small-4-oc", "prompt": 1000,
            "pp": (1000, 100.0),
        }
        usage, cost = ollama.request_usage(prefill_only)
        self.assertEqual(usage["in"], 1000)
        self.assertEqual(usage["out"], 0)
        self.assertEqual(usage["incomplete"], 1)
        self.assertEqual(usage["unpriced"], 1)
        self.assertIsNone(cost)

        unknown = {
            "model": "?", "prompt": 100, "gen": (20, 2.0, 10.0),
        }
        usage, cost = ollama.request_usage(unknown)
        self.assertEqual(usage["unknown"], 1)
        self.assertEqual(usage["unpriced"], 1)
        self.assertIsNone(cost)

        unpriced = {
            "model": "not-in-the-price-table", "prompt": 100,
            "gen": (20, 2.0, 10.0),
        }
        usage, cost = ollama.request_usage(unpriced)
        self.assertEqual(usage["unknown"], 0)
        self.assertEqual(usage["unpriced"], 1)
        self.assertIsNone(cost)

    def test_complete_and_duplicate_journal_requests_are_counted_once(self):
        ts = time.time() - 10
        lines = [
            self.journal_line(
                ts, "new prompt, n_ctx_slot = 128, task.n_tokens = 1000000"
            ),
            self.journal_line(
                ts + 1,
                "prompt eval time = 10.0 ms / 1000000 tokens, "
                "100000.0 tokens per second",
            ),
            self.journal_line(
                ts + 2,
                "eval time = 20.0 ms / 500000 tokens, "
                "25000.0 tokens per second",
            ),
            self.journal_line(ts + 3, "stop processing: n_tokens = 500000"),
        ]
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in lines:
                ollama.handle(line)
            # Ein Cursor-Overlap kann denselben Request erneut liefern.
            for line in lines:
                ollama.handle(line)
        self.assertEqual(ollama.history["total"]["n"], 1)
        self.assertEqual(ollama.history["total"]["in"], 1000000)
        self.assertEqual(ollama.history["total"]["out"], 500000)
        self.assertAlmostEqual(ollama.history["total"]["eur"], 0.3825)
        self.assertEqual(ollama.history["total"]["incomplete"], 0)
        self.assertEqual(len(ollama.done), 1)
        self.assertEqual(ollama.pending, {})

    def test_identical_messages_in_a_new_lifecycle_are_counted(self):
        ts = time.time() - 100
        # Dieselben Nachrichtentexte und Tokenwerte dürfen in einem späteren
        # Request nicht durch alte Exact-Line-Einträge unterdrückt werden.
        first = self.request_lines(ts, prompt=1000, output=100)
        second = self.request_lines(ts + 10, prompt=1000, output=100)
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in first + second:
                ollama.handle(line)
        self.assertEqual(ollama.history["total"]["n"], 2)
        self.assertEqual(ollama.history["total"]["in"], 2000)
        self.assertEqual(ollama.history["total"]["out"], 200)
        self.assertEqual(ollama.history["total"]["incomplete"], 0)
        self.assertEqual(len(ollama.done), 2)
        self.assertEqual(ollama.pending, {})

    def test_exact_replay_after_stop_is_not_a_new_lifecycle(self):
        ts = time.time() - 100
        # Selbst wenn alle Journal-Zeitstempel gleich sind, ist eine exakte
        # erneute Lieferung derselben Zeilenfolge ein Cursor-Overlap.
        lines = [
            self.journal_line(
                ts, "new prompt, n_ctx_slot = 128, task.n_tokens = 1000"
            ),
            self.journal_line(
                ts, "prompt eval time = 10.0 ms / 1000 tokens, "
                "100.0 tokens per second"
            ),
            self.journal_line(
                ts, "eval time = 20.0 ms / 100 tokens, 25.0 tokens per second"
            ),
            self.journal_line(ts, "stop processing: n_tokens = 100"),
        ]
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in lines + lines:
                ollama.handle(line)
        self.assertEqual(ollama.history["total"]["n"], 1)
        self.assertEqual(ollama.history["total"]["in"], 1000)
        self.assertEqual(ollama.history["total"]["out"], 100)
        self.assertEqual(len(ollama.done), 1)
        self.assertEqual(ollama.pending, {})

    @staticmethod
    def request_lines(ts, prompt=1000, output=100, task=1):
        return [
            OllamaStatisticsTests.journal_line(
                ts, f"new prompt, n_ctx_slot = 128, task.n_tokens = {prompt}", task
            ),
            OllamaStatisticsTests.journal_line(
                ts + 1,
                f"prompt eval time = 10.0 ms / {prompt} tokens, "
                "100.0 tokens per second",
                task,
            ),
            OllamaStatisticsTests.journal_line(
                ts + 2,
                f"eval time = 20.0 ms / {output} tokens, "
                "25.0 tokens per second",
                task,
            ),
            OllamaStatisticsTests.journal_line(
                ts + 3, f"stop processing: n_tokens = {output}", task
            ),
        ]

    def test_overlap_preserves_pending_request_and_counts_each_once(self):
        ts = time.time() - 100
        first = self.request_lines(ts, prompt=1000, output=100)
        second = self.request_lines(ts + 10, prompt=2000, output=200)
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in first:
                ollama.handle(line)
            for line in second[:2]:
                ollama.handle(line)
            # Baseline und Follow können denselben alten Abschnitt erneut liefern.
            for line in first:
                ollama.handle(line)
            self.assertEqual(ollama.history["total"]["n"], 1)
            self.assertIn((0, 1), ollama.pending)
            self.assertEqual(ollama.pending[(0, 1)]["prompt"], 2000)
            for line in second[2:]:
                ollama.handle(line)
        self.assertEqual(ollama.history["total"]["n"], 2)
        self.assertEqual(ollama.history["total"]["in"], 3000)
        self.assertEqual(ollama.history["total"]["out"], 300)
        self.assertEqual(ollama.history["total"]["incomplete"], 0)
        self.assertEqual(ollama.pending, {})

    def test_late_non_stop_and_stop_lines_do_not_reopen_request(self):
        ts = time.time() - 100
        lines = self.request_lines(ts)
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in lines:
                ollama.handle(line)
            # Nicht identische, verspätete Zeilen dürfen keinen Phantom-Request
            # erzeugen und den bereits abgeschlossenen Request nicht ändern.
            ollama.handle(lines[1].replace("10.0 ms", "11.0 ms").replace(
                f"{ts + 1:.6f}", f"{ts + 4:.6f}"
            ))
            ollama.handle(lines[2].replace("20.0 ms", "21.0 ms").replace(
                f"{ts + 2:.6f}", f"{ts + 5:.6f}"
            ))
            ollama.handle(lines[3].replace(f"{ts + 3:.6f}", f"{ts + 6:.6f}"))
        self.assertEqual(ollama.history["total"]["n"], 1)
        self.assertEqual(ollama.pending, {})
        self.assertEqual(len(ollama.done), 1)

    def test_stale_lines_cannot_overwrite_a_reused_task(self):
        ts = time.time() - 100
        first = self.request_lines(ts, prompt=1000, output=100)
        second = self.request_lines(ts + 10, prompt=2000, output=200)
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in first:
                ollama.handle(line)
            ollama.handle(second[0])
            ollama.handle(second[1])
            # Auch nicht identische, verspätete Zeilen des alten Requests
            # dürfen den neuen Request mit derselben Task-ID nicht verändern.
            ollama.handle(first[2].replace("20.0 ms", "21.0 ms").replace(
                f"{ts + 2:.6f}", f"{ts + 4:.6f}"
            ))
            ollama.handle(first[3].replace(
                f"{ts + 3:.6f}", f"{ts + 5:.6f}"
            ))
            for line in second[2:]:
                ollama.handle(line)
        self.assertEqual(ollama.history["total"]["n"], 2)
        self.assertEqual(ollama.history["total"]["in"], 3000)
        self.assertEqual(ollama.history["total"]["out"], 300)
        self.assertEqual(ollama.history["total"]["incomplete"], 0)
        self.assertEqual(ollama.pending, {})

    def test_new_prompt_records_previous_pending_as_incomplete(self):
        ts = time.time() - 100
        first = self.request_lines(ts, prompt=1000, output=100)
        second = self.request_lines(ts + 10, prompt=2000, output=200)
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in first[:2]:
                ollama.handle(line)
            for line in second:
                ollama.handle(line)
        self.assertEqual(ollama.history["total"]["n"], 2)
        self.assertEqual(ollama.history["total"]["in"], 3000)
        self.assertEqual(ollama.history["total"]["out"], 200)
        self.assertEqual(ollama.history["total"]["incomplete"], 1)
        self.assertEqual(ollama.history["total"]["unpriced"], 1)
        self.assertAlmostEqual(ollama.history["total"]["eur"], 0.000357)
        self.assertEqual(ollama.pending, {})

    def test_duplicate_runner_start_is_tracked_once(self):
        ts = time.time() - 100
        line = (
            f"{ts:.6f} host ollama: time=2026-12-21T00:00:00+01:00 "
            "level=INFO source=llama_server.go:494 msg=\"starting llama-server\" "
            "cmd=\"/usr/local/lib/ollama/llama-server --model "
            "/models/sha256-abcdef --port 35933 -c 128 -np 1\""
        )
        with mock.patch.object(ollama, "name_of_blob", return_value="m"):
            ollama.handle(line)
            ollama.handle(line)
        self.assertEqual(len(ollama.log_runners), 1)

    def test_stop_without_token_lines_is_an_incomplete_request(self):
        ts = time.time() - 10
        with mock.patch.object(ollama, "model_of", return_value="m"):
            ollama.handle(self.journal_line(ts, "stop processing: n_tokens = 0"))
        self.assertEqual(ollama.history["total"]["n"], 1)
        self.assertEqual(ollama.history["total"]["incomplete"], 1)
        self.assertEqual(ollama.history["total"]["eur"], 0)

    def test_late_model_resolution_updates_pending_request(self):
        key = (0, 1)
        ollama.pending[key] = {"slot": 0, "model": "?", "start": 1}
        ollama.assigned[key] = "?"
        ollama.task_model[key] = "mistral-small-4-oc"
        ollama.runners = [{"name": "mistral-small-4-oc", "port": 1, "np": 1}]
        ollama._last_poll = time.time()
        self.assertEqual(
            ollama.model_of(0, 1, True, False), "mistral-small-4-oc"
        )
        self.assertEqual(
            ollama.pending[key]["model"], "mistral-small-4-oc"
        )
        self.assertEqual(ollama.assigned[key], "mistral-small-4-oc")

    def test_new_prompt_clears_an_old_unknown_assignment(self):
        key = (0, 1)
        ollama.assigned[key] = "?"
        ollama.task_model[key] = "mistral-small-4-oc"
        ollama.runners = [{"name": "mistral-small-4-oc", "port": 1, "np": 1}]
        ollama._last_poll = time.time()
        self.assertEqual(
            ollama.model_of(0, 1, True, True), "mistral-small-4-oc"
        )
        self.assertEqual(ollama.assigned[key], "mistral-small-4-oc")

    def test_new_prompt_discards_stale_live_model_mapping(self):
        ts = time.time() - 100
        key = (0, 1)
        ollama.START = 0  # historischen Testzeilen ebenfalls Live-Verhalten geben
        ollama.runners = [
            {"name": "old-model", "port": 1, "np": 1},
            {"name": "new-model", "port": 2, "np": 1},
        ]
        ollama.task_model[key] = "old-model"
        ollama.guess_model[key] = "old-model"
        ollama.assigned[key] = "old-model"
        ollama._last_poll = time.time()
        with mock.patch.object(ollama, "poll_slots") as poll:
            ollama.handle(self.journal_line(
                ts, "new prompt, n_ctx_slot = 128, task.n_tokens = 1000"
            ))
            poll.assert_not_called()
        self.assertEqual(ollama.pending[key]["model"], "?")
        self.assertNotIn(key, ollama.task_model)

        # Erst eine nachträgliche, eindeutige Live-Zuordnung darf den Pending-
        # Request benennen; die alte Modellzuordnung ist jetzt nicht mehr maßgeblich.
        ollama.task_model[key] = "new-model"
        ollama.handle(self.journal_line(
            ts + 1,
            "prompt eval time = 10.0 ms / 1000 tokens, "
            "100.0 tokens per second",
        ))
        self.assertEqual(ollama.pending[key]["model"], "new-model")

    def test_new_prompt_keeps_fresh_runner_heuristic(self):
        ts = time.time() - 100
        key = (0, 1)
        ollama.log_runners = [{
            "name": "mistral-small-4-oc", "nctx": 128, "last_task": -1,
        }]
        ollama.guess_model[key] = "old-model"
        ollama.handle(self.journal_line(
            ts, "new prompt, n_ctx_slot = 128, task.n_tokens = 1000"
        ))
        self.assertEqual(
            ollama.pending[key]["model"], "mistral-small-4-oc"
        )
        self.assertEqual(
            ollama.guess_model[key], "mistral-small-4-oc"
        )

    def test_progress_only_request_keeps_known_tokens_without_cost(self):
        ts = time.time() - 100
        lines = [
            self.journal_line(
                ts, "new prompt, n_ctx_slot = 128, task.n_tokens = 1000"
            ),
            self.journal_line(
                ts + 1,
                "prompt processing, n_tokens = 900, progress = 0.90, "
                "3.22 s / 100.0 tokens per second",
            ),
            self.journal_line(
                ts + 2, "n_gen = 80, tg = 5.0 t/s, tg_3s = 4.0"
            ),
        ]
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in lines:
                ollama.handle(line)
            ollama._finish_pending((0, 1), ts + 3)
        self.assertEqual(ollama.history["total"]["n"], 1)
        self.assertEqual(ollama.history["total"]["in"], 1000)
        self.assertEqual(ollama.history["total"]["out"], 80)
        self.assertEqual(ollama.history["total"]["incomplete"], 1)
        self.assertEqual(ollama.history["total"]["unpriced"], 1)
        self.assertEqual(ollama.history["total"]["eur"], 0)
        self.assertEqual(ollama.pending, {})

    def test_final_eval_values_override_progress_without_double_counting(self):
        ts = time.time() - 100
        lines = [
            self.journal_line(
                ts, "new prompt, n_ctx_slot = 128, task.n_tokens = 900"
            ),
            self.journal_line(
                ts + 1,
                "prompt processing, n_tokens = 900, progress = 0.90, "
                "3.22 s / 100.0 tokens per second",
            ),
            self.journal_line(
                ts + 2, "n_gen = 80, tg = 5.0 t/s, tg_3s = 4.0"
            ),
            self.journal_line(
                ts + 3,
                "prompt eval time = 10.0 ms / 1000 tokens, "
                "100.0 tokens per second",
            ),
            self.journal_line(
                ts + 4,
                "eval time = 20.0 ms / 100 tokens, 25.0 tokens per second",
            ),
            self.journal_line(ts + 5, "stop processing: n_tokens = 100"),
        ]
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in lines + lines:
                ollama.handle(line)
        self.assertEqual(ollama.history["total"]["n"], 1)
        self.assertEqual(ollama.history["total"]["in"], 1000)
        self.assertEqual(ollama.history["total"]["out"], 100)
        self.assertEqual(ollama.history["total"]["incomplete"], 0)
        self.assertAlmostEqual(ollama.history["total"]["eur"], 0.0001785)

    def test_render_uses_supplied_history_for_today(self):
        date = time.strftime("%Y-%m-%d")
        supplied = copy.deepcopy(ollama.history)
        supplied["days"][date] = common.empty_usage()
        supplied["days"][date].update(n=7, **{"in": 2000, "out": 3000, "eur": 0.01})
        supplied["total"] = copy.deepcopy(supplied["days"][date])
        ollama.history["days"][date] = common.empty_usage()
        ollama.history["days"][date].update(n=99, **{"in": 9000, "out": 9000, "eur": 0.99})
        output = io.StringIO()
        with mock.patch.object(common, "system_header", return_value=[]), \
                mock.patch.object(ollama.sys, "stdout", new=output):
            ollama.render("test", ollama_history=supplied, vllm_history={})
        text = output.getvalue()
        self.assertIn("Kosten heute", text)
        self.assertIn("Kosten diese Woche", text)
        self.assertIn("Kosten gesamt", text)
        self.assertIn("O 0.0100€ + v …", text)
        self.assertNotIn("0.9900€", text)
        self.assertNotIn("2k In", text)


class RendererTests(unittest.TestCase):
    @staticmethod
    def usage(n=0, input_tokens=0, output_tokens=0, eur=0.0,
              unpriced=0, unknown=0, incomplete=0):
        value = common.empty_usage()
        value.update(
            n=n, eur=eur, unpriced=unpriced, unknown=unknown,
            incomplete=incomplete, **{"in": input_tokens, "out": output_tokens}
        )
        return value

    def histories(self):
        date = time.strftime("%Y-%m-%d")
        ts = time.time() - 3600
        o_usage = self.usage(
            n=2, input_tokens=3000, output_tokens=200, eur=0.001,
            unpriced=1, incomplete=1,
        )
        v_usage = self.usage(
            n=1, input_tokens=1000000, output_tokens=500000, eur=0.002
        )
        o_history = {
            "total": o_usage,
            "models": {"mistral-small-4-oc": copy.deepcopy(o_usage)},
            "days": {date: copy.deepcopy(o_usage)},
            "boot": 1797713935,
            "first": ts,
            "last": ts + 60,
            "journal_first": ts,
            "journal_last": ts + 60,
            "errors": 0,
        }
        v_history = vllm._new_history()
        v_history.update(
            boot=1797713935,
            total=copy.deepcopy(v_usage),
            models={"nemochonk-nano": copy.deepcopy(v_usage)},
            days={date: copy.deepcopy(v_usage)},
            first=ts,
            last=ts + 60,
            day_gaps={date: 2},
        )
        v_history["coverage"].update(
            snapshots=3, first=ts, last=ts + 60, boundaries=1
        )
        return o_history, v_history

    @staticmethod
    def vllm_monitor(history):
        monitor = mock.Mock()
        monitor.models = []
        monitor.version = ""
        monitor.load = None
        monitor.url = "http://vllm"
        monitor.error = None
        monitor.samples = {}
        monitor.tracker = vllm.RateTracker()
        monitor.usage = vllm.UsageTracker(state=history)
        monitor.groups.return_value = []
        return monitor

    def test_ollama_renderer_shows_compact_combined_costs(self):
        o_history, v_history = self.histories()
        output = io.StringIO()
        with mock.patch.object(common, "system_header", return_value=[]), \
                mock.patch.object(ollama.sys, "stdout", new=output):
            ollama.render(
                "test", ollama_history=o_history, vllm_history=v_history
            )
        text = output.getvalue()
        self.assertIn("Kosten heute", text)
        self.assertIn("Kosten diese Woche", text)
        self.assertIn("Kosten gesamt", text)
        self.assertIn("O 0.0010€ + v 0.0020€", text)
        self.assertIn("≥0.0030€", text)
        self.assertIn("Teilsumme · Boot", text)
        self.assertIn("2 Lücken", text)
        self.assertNotIn("Ollama Modelle:", text)
        self.assertNotIn("vLLM Tage:", text)
        self.assertNotIn("{RST}", text)

    def test_vllm_renderer_uses_fresh_ollama_history_once(self):
        o_history, v_history = self.histories()
        stale = copy.deepcopy(o_history)
        stale["total"] = self.usage(n=99, eur=9.0)
        collector = mock.Mock()
        collector.current.return_value = o_history
        collector.error = None
        output = io.StringIO()
        with mock.patch.object(vllm, "system_header", return_value=[]), \
                mock.patch.object(ollama, "history_collector", return_value=collector), \
                mock.patch.object(common, "load_current_state", return_value=stale), \
                mock.patch.object(vllm.sys, "stdout", new=output):
            vllm.render(self.vllm_monitor(v_history))
        text = output.getvalue()
        self.assertIn("Kosten heute", text)
        self.assertIn("Kosten diese Woche", text)
        self.assertIn("Kosten gesamt", text)
        self.assertIn("O 0.0010€ + v 0.0020€", text)
        self.assertIn("≥0.0030€", text)
        self.assertNotIn("9.0000€", text)
        self.assertNotIn("Ollama Modelle:", text)
        self.assertNotIn("{RST}", text)
        collector.start.assert_called_once_with()

    def test_vllm_renderer_marks_missing_histories(self):
        history = vllm._new_history()
        collector = mock.Mock()
        collector.current.return_value = {}
        collector.error = None
        output = io.StringIO()
        with mock.patch.object(vllm, "system_header", return_value=[]), \
                mock.patch.object(ollama, "history_collector", return_value=collector), \
                mock.patch.object(vllm.sys, "stdout", new=output):
            vllm.render(self.vllm_monitor(history))
        text = output.getvalue()
        self.assertIn("Kosten heute", text)
        self.assertIn("Kosten diese Woche", text)
        self.assertIn("Kosten gesamt", text)
        self.assertIn("O … + v …", text)
        self.assertNotIn("{RST}", text)


class UsageTrackerTests(unittest.TestCase):
    def setUp(self):
        self.save = mock.patch.object(common, "save_state")
        self.save.start()
        self.addCleanup(self.save.stop)

    @staticmethod
    def timestamp(day, hour, minute=0):
        return time.mktime((2026, 12, day, hour, minute, 0, 0, 0, -1))

    @staticmethod
    def date_at(ts):
        return time.strftime("%Y-%m-%d", time.localtime(ts))

    @staticmethod
    def samples(prompt=0, cached=0, generation=0, requests=0,
                model="nemochonk-nano", start=100):
        text = (
            metric("vllm:prompt_tokens_total", prompt, model=model)
            + metric("vllm:prompt_tokens_cached_total", cached, model=model)
            + metric("vllm:generation_tokens_total", generation, model=model)
            + metric("vllm:request_success_total", requests, model=model)
        )
        if start is not None:
            text += f"process_start_time_seconds {start}\n"
        return vllm.parse_metrics(text)

    def tracker(self):
        return vllm.UsageTracker(state=vllm._new_history())

    def test_baseline_cache_prices_and_persistent_delta(self):
        tracker = self.tracker()
        first = self.timestamp(20, 12)
        second = self.timestamp(20, 12, 1)
        tracker.add(self.samples(), now=first, server_start=100)
        date = self.date_at(first)
        self.assertEqual(tracker.today_gap(date), 1)
        self.assertEqual(tracker.today(date)["n"], 0)

        tracker.add(
            self.samples(prompt=1000000, cached=200000,
                         generation=500000, requests=2),
            now=second, server_start=100,
        )
        expected = (
            800000 * 0.08925 + 200000 * 0.010625 + 500000 * 0.255
        ) / 1000000
        self.assertEqual(tracker.today(date)["n"], 2)
        self.assertEqual(tracker.today(date)["in"], 1000000)
        self.assertEqual(tracker.today(date)["out"], 500000)
        self.assertAlmostEqual(tracker.today(date)["eur"], expected)
        self.assertAlmostEqual(tracker.history()["total"]["eur"], expected)

        # Ein neuer Tracker setzt genau an diesem Snapshot an und zählt den
        # bereits bilanziierten Zeitraum nicht noch einmal.
        restored = vllm.UsageTracker(state=copy.deepcopy(tracker.history()))
        third = self.timestamp(20, 12, 2)
        restored.add(
            self.samples(prompt=2000000, cached=200000,
                         generation=700000, requests=3),
            now=third, server_start=100,
        )
        self.assertEqual(restored.today(date)["n"], 3)
        self.assertEqual(restored.today(date)["in"], 2000000)
        self.assertEqual(restored.today(date)["out"], 700000)

    def test_restart_starts_a_new_baseline_without_estimating(self):
        tracker = self.tracker()
        times = [self.timestamp(20, 10, minute) for minute in range(4)]
        tracker.add(self.samples(), now=times[0], server_start=100)
        tracker.add(
            self.samples(prompt=1000, generation=100, requests=1),
            now=times[1], server_start=100,
        )
        before_restart = copy.deepcopy(tracker.history()["total"])
        tracker.add(
            self.samples(prompt=10, generation=1, requests=1),
            now=times[2], server_start=200,
        )
        self.assertEqual(tracker.history()["total"], before_restart)
        self.assertEqual(tracker.history()["coverage"]["restarts"], 1)
        tracker.add(
            self.samples(prompt=2000, generation=200, requests=2),
            now=times[3], server_start=200,
        )
        self.assertEqual(tracker.history()["total"]["n"], 2)
        self.assertEqual(tracker.history()["total"]["in"], 2990)
        self.assertEqual(tracker.history()["total"]["out"], 299)
        self.assertGreater(tracker.today_gap(self.date_at(times[-1])), 0)

    def test_midnight_delta_is_not_assigned_to_a_day(self):
        tracker = self.tracker()
        before = self.timestamp(20, 23, 59)
        after = self.timestamp(21, 0, 1)
        tracker.add(self.samples(), now=before, server_start=100)
        tracker.add(
            self.samples(prompt=1000, generation=100, requests=1),
            now=after, server_start=100,
        )
        self.assertEqual(tracker.history()["total"]["n"], 1)
        self.assertEqual(tracker.history()["days"], {})
        self.assertEqual(tracker.history()["coverage"]["boundaries"], 1)
        self.assertGreater(tracker.today_gap(self.date_at(before)), 0)
        self.assertGreater(tracker.today_gap(self.date_at(after)), 0)

    def test_missing_snapshot_invalidates_the_next_delta(self):
        tracker = self.tracker()
        times = [self.timestamp(20, 12, minute) for minute in range(4)]
        tracker.add(self.samples(), now=times[0], server_start=100)
        tracker.add(
            self.samples(prompt=1000, generation=100, requests=1),
            now=times[1], server_start=100,
        )
        expected = copy.deepcopy(tracker.history()["total"])
        tracker.add({}, now=times[2], server_start=100)
        tracker.add(
            self.samples(prompt=5000, generation=500, requests=5),
            now=times[3], server_start=100,
        )
        self.assertEqual(tracker.history()["total"], expected)
        self.assertGreater(tracker.history()["coverage"]["incomplete"], 0)
        self.assertGreater(tracker.today_gap(self.date_at(times[-1])), 0)

    def test_unpriced_and_unknown_models_are_not_given_a_cost(self):
        tracker = self.tracker()
        first = self.timestamp(20, 12)
        second = self.timestamp(20, 12, 1)
        tracker.add(self.samples(model="not-priced"), now=first, server_start=100)
        tracker.add(
            self.samples(prompt=1000, generation=100, requests=1,
                         model="not-priced"),
            now=second, server_start=100,
        )
        self.assertEqual(tracker.history()["total"]["eur"], 0)
        self.assertEqual(tracker.history()["total"]["unpriced"], 1)
        self.assertEqual(tracker.history()["total"]["unknown"], 0)

        unknown = self.tracker()
        unknown.add(self.samples(model="?"), now=first, server_start=100)
        unknown.add(
            self.samples(prompt=1000, generation=100, requests=1, model="?"),
            now=second, server_start=100,
        )
        self.assertEqual(unknown.history()["total"]["unknown"], 1)
        self.assertEqual(unknown.history()["total"]["eur"], 0)


class BackendSwitchTests(unittest.TestCase):
    def test_switch_command_uses_existing_script(self):
        with mock.patch.object(main, "SWITCH_DIR", "/switch"), \
                mock.patch.object(main.os.path, "isfile", return_value=True), \
                mock.patch.object(main.os, "access", return_value=True), \
                mock.patch.object(
                    main.subprocess, "run", return_value=mock.Mock(returncode=0)
                ) as run, \
                mock.patch.object(main, "detect_backend") as detect:
            self.assertEqual(main.main(["switch", "vllm"]), 0)
        run.assert_called_once_with(["/switch/run_vllm"], check=False)
        detect.assert_not_called()

    def test_switch_option_is_an_alias(self):
        with mock.patch.object(main, "SWITCH_DIR", "/switch"), \
                mock.patch.object(main.os.path, "isfile", return_value=True), \
                mock.patch.object(main.os, "access", return_value=True), \
                mock.patch.object(
                    main.subprocess, "run", return_value=mock.Mock(returncode=0)
                ) as run:
            self.assertEqual(main.main(["--switch", "ollama"]), 0)
        run.assert_called_once_with(["/switch/run_ollama"], check=False)

    def test_failed_switch_returns_an_error(self):
        with mock.patch.object(main, "SWITCH_DIR", "/switch"), \
                mock.patch.object(main.os.path, "isfile", return_value=True), \
                mock.patch.object(main.os, "access", return_value=True), \
                mock.patch.object(
                    main.subprocess, "run", return_value=mock.Mock(returncode=1)
                ):
            with self.assertRaises(SystemExit) as raised:
                main.main(["switch", "ollama"])
        self.assertEqual(raised.exception.code, 1)


class InteractiveSwitchTests(unittest.TestCase):
    def test_key_bindings_require_two_key_combinations(self):
        self.assertEqual(main.key_action("\x0f"), "ollama")  # Strg+O
        self.assertEqual(main.key_action("\x16"), "vllm")  # Strg+V
        for key in ("o", "O", "v", "V"):
            self.assertIsNone(main.key_action(key))
        for key in ("q", "Q"):
            self.assertEqual(main.key_action(key), "quit")
        self.assertIsNone(main.key_action(None))

    def test_control_hint_names_only_switch_combinations(self):
        hint = common.control_hint()
        self.assertTrue(hint.startswith(common.HINT))
        self.assertIn("Strg+O", hint)
        self.assertIn("Strg+V", hint)
        self.assertNotIn("Beenden", hint)

    def test_run_returns_switch_request_after_cleanup(self):
        backend = mock.Mock()
        backend.name = "vllm"
        terminal = mock.MagicMock()
        output = io.StringIO()
        with mock.patch.object(main, "TerminalInput", return_value=terminal), \
                mock.patch.object(main, "read_key", return_value="\x0f"), \
                mock.patch.object(main.sys, "stdout", new=output):
            result = main.run(backend, interactive=True)
        self.assertIsInstance(result, main.SwitchRequest)
        self.assertEqual(result.target, "ollama")
        backend.close.assert_called_once_with()
        terminal.__enter__.assert_called_once_with()
        terminal.close.assert_called_once_with()

    def test_run_quits_on_q(self):
        backend = mock.Mock()
        backend.name = "ollama"
        with mock.patch.object(main, "read_key", return_value="q"), \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()):
            result = main.run(backend, interactive=True)
        self.assertEqual(result, 0)
        backend.close.assert_called_once_with()

    def test_successful_interactive_switch_restarts_target_view(self):
        with mock.patch.object(main, "make_backend") as make, \
                mock.patch.object(
                    main, "run", side_effect=[main.SwitchRequest("ollama"), 0]
                ) as run, \
                mock.patch.object(main, "switch_backend", return_value=0) as switch, \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()):
            result = main.run_monitor("vllm", "http://vllm")
        self.assertEqual(result, 0)
        self.assertEqual(
            make.call_args_list,
            [mock.call("vllm", "http://vllm"), mock.call("ollama", "http://vllm")],
        )
        switch.assert_called_once_with("ollama")
        self.assertEqual(run.call_args_list[1].kwargs["notice"], "Backend ollama aktiv")

    def test_failed_interactive_switch_keeps_current_view(self):
        with mock.patch.object(main, "make_backend") as make, \
                mock.patch.object(
                    main, "run", side_effect=[main.SwitchRequest("ollama"), 0]
                ) as run, \
                mock.patch.object(
                    main, "switch_backend", side_effect=RuntimeError("Sperre aktiv")
                ), \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()):
            result = main.run_monitor("vllm", "http://vllm")
        self.assertEqual(result, 0)
        self.assertEqual(
            make.call_args_list,
            [mock.call("vllm", "http://vllm"), mock.call("vllm", "http://vllm")],
        )
        self.assertIn("Sperre aktiv", run.call_args_list[1].kwargs["notice"])

    def test_terminal_input_restores_saved_settings(self):
        terminal = main.TerminalInput()
        terminal.fd = 7
        terminal.original = ["saved"]
        with mock.patch.object(main.termios, "tcsetattr") as setattr_:
            terminal.close()
        setattr_.assert_called_once_with(7, main.termios.TCSADRAIN, ["saved"])


class BackendDetectionTests(unittest.TestCase):
    def test_detects_only_vllm(self):
        with mock.patch.object(main, "vllm_reachable", return_value=True), \
                mock.patch.object(main, "ollama_reachable", return_value=False):
            self.assertEqual(main.detect_backend("http://127.0.0.1:8000"), "vllm")

    def test_detects_only_ollama(self):
        with mock.patch.object(main, "vllm_reachable", return_value=False), \
                mock.patch.object(main, "ollama_reachable", return_value=True):
            self.assertEqual(main.detect_backend("http://127.0.0.1:8000"), "ollama")

    def test_ambiguous_backends_require_explicit_choice(self):
        with mock.patch.object(main, "vllm_reachable", return_value=True), \
                mock.patch.object(main, "ollama_reachable", return_value=True):
            with self.assertRaises(RuntimeError):
                main.detect_backend("http://127.0.0.1:8000")


if __name__ == "__main__":
    unittest.main()

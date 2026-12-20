import importlib.util
import io
import pathlib
import sys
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

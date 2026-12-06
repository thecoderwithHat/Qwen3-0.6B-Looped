import subprocess
import unittest
from unittest.mock import patch

from humaneval_eval import (
    build_sandbox_command,
    make_problem_payload,
    run_problem_in_sandbox,
)


class HumanEvalSandboxTests(unittest.TestCase):
    def setUp(self):
        self.problem = {
            "prompt": "def add(a, b):\n",
            "test": "def check(candidate):\n    assert candidate(1, 2) == 3",
            "entry_point": "add",
        }

    def test_builds_restricted_container_command(self):
        command = build_sandbox_command("python:3.11-slim", "humaneval-test")

        for option in (
            "--pull=never",
            "--network=none",
            "--read-only",
            "--memory=512m",
            "--cpus=1",
            "--pids-limit=32",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user=65534:65534",
        ):
            self.assertIn(option, command)

    def test_payload_contains_humaneval_test_and_completion(self):
        payload = make_problem_payload(self.problem, "    return a + b\n")

        self.assertEqual(payload["prompt"], self.problem["prompt"])
        self.assertEqual(payload["completion"], "    return a + b\n")
        self.assertEqual(payload["test"], self.problem["test"])
        self.assertEqual(payload["entry_point"], "add")

    def test_rejects_non_identifier_entry_point(self):
        problem = dict(self.problem, entry_point="add()")

        with self.assertRaisesRegex(ValueError, "valid Python identifier"):
            make_problem_payload(problem, "    return a + b\n")

    @patch("humaneval_eval.subprocess.run")
    def test_reads_sandbox_pass_result(self, run):
        run.return_value = subprocess.CompletedProcess(
            args=["docker"], returncode=0, stdout='{"passed": true, "error": null}\n',
            stderr="",
        )

        result = run_problem_in_sandbox(self.problem, "    return a + b\n", "image", 5)

        self.assertTrue(result["passed"])

    @patch("humaneval_eval.subprocess.run")
    def test_solution_assertion_failure_is_scored_as_failure(self, run):
        run.return_value = subprocess.CompletedProcess(
            args=["docker"], returncode=1, stdout="", stderr="AssertionError"
        )

        result = run_problem_in_sandbox(self.problem, "    return 0\n", "image", 5)

        self.assertFalse(result["passed"])
        self.assertIn("AssertionError", result["error"])

    @patch("humaneval_eval.subprocess.run")
    def test_missing_result_marker_is_not_a_pass(self, run):
        run.return_value = subprocess.CompletedProcess(
            args=["docker"], returncode=0, stdout="", stderr=""
        )

        result = run_problem_in_sandbox(self.problem, "    return a + b\n", "image", 5)

        self.assertFalse(result["passed"])
        self.assertIn("without returning", result["error"])

    @patch("humaneval_eval.subprocess.run")
    def test_timeout_is_counted_as_failure_and_cleans_up_container(self, run):
        run.side_effect = [
            subprocess.TimeoutExpired(cmd=["docker", "run"], timeout=5),
            subprocess.CompletedProcess(args=["docker"], returncode=0, stdout="", stderr=""),
        ]

        result = run_problem_in_sandbox(self.problem, "    while True: pass\n", "image", 5)

        self.assertFalse(result["passed"])
        self.assertIn("5s", result["error"])
        self.assertEqual(run.call_count, 2)

    @patch("humaneval_eval.subprocess.run")
    def test_docker_infrastructure_error_is_not_scored_as_solution_failure(self, run):
        run.return_value = subprocess.CompletedProcess(
            args=["docker"], returncode=125, stdout="", stderr="daemon unavailable"
        )

        with self.assertRaisesRegex(RuntimeError, "Docker sandbox failed"):
            run_problem_in_sandbox(self.problem, "    return a + b\n", "image", 5)


if __name__ == "__main__":
    unittest.main()

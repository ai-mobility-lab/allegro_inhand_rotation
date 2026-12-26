"""Batch recovery tests use a fake evaluator; no IsaacLab or GPU is needed."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from scripts.evaluation_batch import CHECKPOINT_ROOT, complete, failed_checkpoints


REPO_ROOT = Path(__file__).resolve().parents[1]


def write_report(output, status="complete", episodes=100):
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps({
        "status": status, "completed_episodes": episodes,
        "metadata": {"requested_episodes": 100},
    }))


class BatchTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_requires_complete_episode_count(self):
        output = self.root / "result"
        self.assertFalse(complete(output))
        write_report(output, episodes=99)
        self.assertFalse(complete(output))
        write_report(output, status="running")
        self.assertFalse(complete(output))
        write_report(output)
        self.assertTrue(complete(output))
        (output / "summary.json").write_text("{truncated")
        self.assertFalse(complete(output))

    def test_selection_preserves_stages_and_checks_fallback_and_unstarted_jobs(self):
        batch = self.root / "old"
        for job in ("stage1/a run", "stage2/a run", "stage1/b", "stage1/c"):
            log = batch / "logs" / f"{job}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.touch()
        write_report(batch / "stage1/a run")
        write_report(batch / "stage1/b", episodes=0, status="running")
        write_report(batch / "retry_gpu0/stage1/b")
        (batch / "checkpoints.txt").write_text(str(CHECKPOINT_ROOT / "unstarted/stage1_nn/best.pth") + "\n")
        self.assertEqual(failed_checkpoints(batch), [
            CHECKPOINT_ROOT / "a run/stage2_nn/best.pth",
            CHECKPOINT_ROOT / "c/stage1_nn/best.pth",
            CHECKPOINT_ROOT / "unstarted/stage1_nn/best.pth",
        ])

    def setup_launcher(self, runs):
        (self.root / "scripts").mkdir()
        for name in ("eval_all_best.sh", "evaluation_batch.py", "eval_failed.sh"):
            shutil.copy2(REPO_ROOT / "scripts" / name, self.root / "scripts" / name)
        for run in runs:
            checkpoint = self.root / CHECKPOINT_ROOT / run / "stage1_nn/best.pth"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
        (self.root / "scripts/eval.sh").write_text('exec python3 scripts/mock_eval.py "$@"\n')
        (self.root / "scripts/mock_eval.py").write_text('''
import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
assert args[args.index('--') + 1:] == ['task.env.reset_height_threshold=0.590']
assert os.environ['EVAL_USE_TRAINING_OBJECT'] == '1'
gpu = args[args.index('--device') + 1]
output = Path(os.environ['EVAL_OUTPUT_DIR'])
run = Path(os.environ['EVAL_CHECKPOINT']).parent.parent.name
fallback = 'retry_gpu0' in output.parts
lock = Path('lock-' + gpu)
parallel = os.environ.get('MOCK_ALLOW_PARALLEL') == '1'
if not parallel:
    lock.mkdir()  # Default behavior must still serialize jobs on each GPU.
start = time.monotonic()
try:
    with open('calls.jsonl', 'a') as f:
        f.write(json.dumps(dict(run=run, gpu=gpu, fallback=fallback)) + '\\n')
    time.sleep(0.2 if parallel else 0.03)
    if gpu == 'cuda:1':
        print('GPUs other than cuda:0 are not currently supported')
        sys.exit(137)
    if run == 'bad_config':
        print('error: No training config found')
        sys.exit(2)
    if run == 'killed' and not fallback:
        print('Killed')
        sys.exit(137)
    if run == 'zero_exit' and not fallback:
        sys.exit(0)
    if run == 'always_killed':
        sys.exit(137)
    assert not output.exists()
    output.mkdir(parents=True)
    (output / 'summary.json').write_text(json.dumps(dict(
        status='complete', completed_episodes=100,
        metadata=dict(requested_episodes=100))))
finally:
    Path(f'timing-{run}-{int(fallback)}.json').write_text(json.dumps(dict(
        start=start, end=time.monotonic(), gpu=gpu, fallback=fallback)))
    if not parallel:
        lock.rmdir()
''')

    def launch(self, *args, extra_env=None):
        env = dict(os.environ)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.update(extra_env or {})
        return subprocess.run(
            ["bash", str(self.root / "scripts/eval_all_best.sh"), *args],
            cwd=self.root, env=env, capture_output=True, text=True, timeout=15,
        )

    def calls(self):
        return [json.loads(line) for line in (self.root / "calls.jsonl").read_text().splitlines()]

    def test_gpu_fallback_waits_and_defers_unsupported_worker(self):
        self.setup_launcher(["a", "b", "c", "d", "e", "nested/Backup_old/ignored"])
        result = self.launch("0", "1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls()
        self.assertEqual([c["run"] for c in calls if c["gpu"] == "cuda:1"], ["b"])
        self.assertEqual([c["run"] for c in calls if c["fallback"]], ["b", "d"])
        self.assertEqual([c["run"] for c in calls[-2:]], ["b", "d"])
        self.assertFalse(any(c["run"] == "ignored" for c in calls))
        batch = next((self.root / "outputs/evaluation/results").iterdir())
        self.assertEqual(failed_checkpoints(batch), [])
        self.assertTrue((batch / "logs/stage1/b.log").exists())
        self.assertTrue(complete(batch / "retry_gpu0/stage1/b"))

    def test_runtime_retry_is_bounded_and_config_errors_are_not_retried(self):
        self.setup_launcher(["always_killed", "bad_config", "killed", "zero_exit"])
        result = self.launch()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        calls = self.calls()
        self.assertEqual({c["gpu"] for c in calls}, {"cuda:0"})
        self.assertEqual(sum(c["run"] == "always_killed" for c in calls), 2)
        self.assertEqual(sum(c["run"] == "bad_config" for c in calls), 1)
        self.assertEqual(sum(c["run"] == "zero_exit" for c in calls), 2)
        batch = next((self.root / "outputs/evaluation/results").iterdir())
        self.assertEqual(failed_checkpoints(batch), [
            CHECKPOINT_ROOT / "always_killed/stage1_nn/best.pth",
            CHECKPOINT_ROOT / "bad_config/stage1_nn/best.pth",
        ])

    def test_retry_dry_run_keeps_missing_checkpoints_and_does_not_write(self):
        self.setup_launcher(["a"])
        batch = self.root / "imported"
        log = batch / "logs/stage2/remote_only.log"
        log.parent.mkdir(parents=True)
        log.write_text("Killed")
        result = self.launch("--retry-from", str(batch), "--dry-run", "--num-envs", "4")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("remote_only/stage2_nn/best.pth", result.stdout)
        self.assertIn("--num_envs 4", result.stdout)
        self.assertIn("Missing locally", result.stderr)
        self.assertFalse((self.root / "outputs/evaluation").exists())
        self.assertEqual(log.read_text(), "Killed")
        self.assertNotEqual(self.launch("--retry-from", str(self.root / "missing")).returncode, 0)

    def test_two_processes_share_gpu_with_bounded_concurrency(self):
        self.setup_launcher(["a", "b", "c", "d", "e", "killed"])
        result = self.launch("--num-processes", "2", extra_env={"MOCK_ALLOW_PARALLEL": "1"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls()
        self.assertEqual({c["gpu"] for c in calls}, {"cuda:0"})
        self.assertEqual(len(calls), 7)  # Six initial jobs and one recovery.
        timings = [json.loads(p.read_text()) for p in self.root.glob("timing-*.json")]
        events = sorted(event for t in timings for event in ((t["start"], 1), (t["end"], -1)))
        active = peak = 0
        for _, change in events:
            active += change
            peak = max(peak, active)
        self.assertEqual(peak, 2)
        fallback = next(t for t in timings if t["fallback"])
        self.assertGreaterEqual(fallback["start"], max(t["end"] for t in timings if not t["fallback"]))
        batch = next((self.root / "outputs/evaluation/results").iterdir())
        self.assertEqual(failed_checkpoints(batch), [])

    def test_process_count_validation_and_round_robin_assignment(self):
        self.setup_launcher(["a", "b", "c", "d", "e", "f"])
        for count in ("0", "-1", "abc", "1.5", ""):
            with self.subTest(count=count):
                self.assertEqual(self.launch("--dry-run", "--num-processes", count).returncode, 2)
        self.assertEqual(self.launch("--num-processes").returncode, 2)
        result = self.launch("--dry-run", "--num-processes", "3", "0", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        commands = [line for line in result.stdout.splitlines() if line.startswith("env ")]
        devices = [line.split("--device ")[1].split()[0] for line in commands]
        self.assertEqual(devices, ["cuda:0", "cuda:1", "cuda:0", "cuda:0", "cuda:1", "cuda:0"])
        self.assertIn("Parallel processes: 3", result.stdout)
        capped = self.launch("--dry-run", "--num-processes", "10")
        self.assertEqual(capped.returncode, 0, capped.stderr)
        self.assertIn("Parallel processes: 6", capped.stdout)
        self.assertFalse((self.root / "outputs/evaluation").exists())


if __name__ == "__main__":
    unittest.main()

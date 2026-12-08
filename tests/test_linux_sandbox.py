"""The Linux (bubblewrap) sandbox command, checked as built; nothing runs inside it here."""
import sys
import tempfile
import unittest
from pathlib import Path

from src.config import ROOT, TRACE
from src.generators import _symlinks_along, linux_sandbox_prefix


def binds(args, flag):
    return [args[i + 1] for i, a in enumerate(args) if a == flag]


class LinuxSandboxTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name) / '001'
        (self.directory / 'workspace').mkdir(parents=True)
        (self.directory / 'native-state').mkdir()
        self.executable = Path(self.temp.name) / 'opencode'
        self.executable.write_text('')

    def tearDown(self):
        self.temp.cleanup()

    def test_only_the_attempt_is_writable_and_only_shared_inputs_are_visible(self):
        args = linux_sandbox_prefix(self.directory, TRACE, self.executable)
        work = str((self.directory / 'workspace').resolve())
        self.assertEqual(binds(args, '--bind'), [work, str((self.directory / 'native-state').resolve())])
        readable = binds(args, '--ro-bind')
        for path in (ROOT / 'src', TRACE.resolve(), Path(sys.prefix).resolve(), self.executable.resolve()):
            self.assertIn(str(path), readable)
        # The repository itself, other runs, the held-out workload and .env are never bound.
        for hidden in (ROOT, ROOT / 'runs', ROOT / 'scenarios/test', ROOT / '.env', Path.home()):
            self.assertNotIn(str(hidden), readable)
        self.assertNotIn('--unshare-net', args)  # the billing proxy is on localhost
        self.assertEqual(args[-2:], ['--chdir', work])

    def test_without_self_tests_the_simulator_and_workload_are_hidden(self):
        readable = binds(linux_sandbox_prefix(self.directory, TRACE, self.executable, self_test=False), '--ro-bind')
        for hidden in (ROOT / 'src', TRACE.resolve(), Path(sys.prefix).resolve()):
            self.assertNotIn(str(hidden), readable)
        self.assertIn(str(ROOT / 'src/opencode.json'), readable)

    def test_symlinks_along_a_path_are_listed_outermost_first(self):
        base = Path(self.temp.name)
        (base / 'real/bin').mkdir(parents=True)
        (base / 'real/bin/python3.14').write_text('')
        (base / 'short').symlink_to(base / 'real')
        (base / 'venv').mkdir()
        (base / 'venv/python').symlink_to(base / 'short/bin/python3.14')
        self.assertEqual(_symlinks_along(base / 'venv/python'),
                         [(base / 'venv/python', str(base / 'short/bin/python3.14')),
                          (base / 'short', str(base / 'real'))])


if __name__ == '__main__':
    unittest.main()

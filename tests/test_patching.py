"""Patch application boundaries (from the archived 2026-11-16 Direct patch acceptance tests)."""
import unittest

from src.patching import apply_scheduler_patch

SOURCE = ('@register_scheduler_init(key="experiment")\ndef init(s):\n    s.value = 100\n\n'
          '@register_scheduler(key="experiment")\ndef schedule(s, results, pipelines):\n    return [], []\n')


def change(before, after):
    return ('*** Begin Patch\n*** Update File: scheduler.py\n@@\n'
            f'-    s.value = {before}\n+    s.value = {after}\n*** End Patch')


class PatchTests(unittest.TestCase):
    def test_multihunk_anchor_unicode_and_end_of_file(self):
        source = 'def a():\n    return "你好"\n\ndef b():\n    return 2'
        text = ('*** Begin Patch\n*** Update File: scheduler.py\n@@ def a():\n'
                '-    return "你好"\n+    return "世界"\n@@ def b():\n'
                '-    return 2\n+    return 3\n*** End of File\n*** End Patch')
        self.assertEqual(apply_scheduler_patch(source, text),
                         'def a():\n    return "世界"\n\ndef b():\n    return 3\n')

    def test_whole_file_replacement_is_allowed(self):
        new = SOURCE.replace('100', '42')
        text = ('*** Begin Patch\n*** Update File: scheduler.py\n@@\n' +
                '\n'.join('-' + x for x in SOURCE.splitlines()) + '\n' +
                '\n'.join('+' + x for x in new.splitlines()) + '\n*** End Patch')
        self.assertEqual(apply_scheduler_patch(SOURCE, text), new)

    def test_exact_parent_and_path_boundaries(self):
        for text in [change(999, 2), change(100, 2).replace('scheduler.py', '../scheduler.py'),
                     change(100, 2).replace('scheduler.py', '/tmp/scheduler.py'),
                     change(100, 2).replace('*** End Patch', '*** Update File: other.py\n@@\n+x\n*** End Patch'),
                     '*** Begin Patch\n*** Add File: scheduler.py\n+x\n*** End Patch',
                     change(100, 2).replace('*** End Patch', ''),
                     change(100, 2).replace('    s.value = 100', ' s.value = 100')]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                apply_scheduler_patch(SOURCE, text)


if __name__ == '__main__':
    unittest.main()

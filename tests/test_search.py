import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bootlab import search


class SearchTests(unittest.TestCase):
    def test_replay_retries_abort_and_preserves_order(self):
        queue = [{'id': 0, 'x': ['0.1']}, {'id': 1, 'x': ['0.2']}]
        aborted = {**queue[0], 'verdict': 'aborted'}
        done = {**queue[1], 'verdict': 'skipped'}
        known, pending = search.replay(queue, [aborted, done])
        self.assertEqual(list(known), [1])
        self.assertEqual(pending, queue[:1])
        known, pending = search.replay(queue, [aborted, done, {**queue[0], 'verdict': 'allowed'}])
        self.assertEqual(pending, [])
        with self.assertRaises(ValueError):
            search.replay(queue, [done, done])
        with self.assertRaises(ValueError):
            search.replay(queue, [{**done, 'x': ['0.3']}])

    def test_torn_log_and_complete_unterminated_record(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'queue.jsonl'
            path.write_bytes(b'{"id": 0}\n{"id":')
            with self.assertRaises(ValueError):
                search.read_log(path)
            self.assertEqual(search.read_log(path, repair=True), [{'id': 0}])
            self.assertEqual(path.read_bytes(), b'{"id": 0}\n')
            self.assertEqual(path.with_suffix('.jsonl.tail').read_bytes(), b'{"id":\n')
            path.write_bytes(b'{"id": 1}')
            search.read_log(path, repair=True)
            search.append(path, {'id': 2})
            self.assertEqual(search.read_log(path), [{'id': 1}, {'id': 2}])
            path.write_bytes(b'{"id": 0}\n  \n\xff')
            self.assertEqual(search.read_log(path, repair=True), [{'id': 0}])
            self.assertEqual(path.read_bytes(), b'{"id": 0}\n  \n')
            self.assertEqual(path.with_suffix('.jsonl.tail').read_bytes(), b'{"id":\n\xff\n')
            path.write_bytes(b'{bad}\n')
            with self.assertRaises(ValueError):
                search.read_log(path, repair=True)

    def test_nearest_and_eviction_protect_pending_and_in_use(self):
        checkpoints = [dict(id=i, x=[str(i)], sequence=i, last_used=i) for i in range(4)]
        checkpoints[1]['in_use'] = True
        self.assertEqual(search.nearest(['1.5'], checkpoints, ['1'])['id'], 2)
        self.assertIsNone(search.nearest(['5'], checkpoints, ['1'], radius='1'))
        tied = [dict(c, sequence=0) for c in checkpoints[:2]]
        self.assertIs(search.nearest(['0.5'], tied, ['1'], radius='0.5'), tied[0])
        result = search.eviction_order(checkpoints, [['0.1']], [['3']], ['1'], 1)
        self.assertEqual([c['id'] for c in result], [2, 3])
        # Differences far beyond the default Decimal precision remain visible.
        self.assertGreater(search.distance2(['1.0000000000000000000000000000001'], ['1'], ['1']), 0)
        self.assertEqual(search.distance2(['5181/10000'], ['0.5181'], ['1']), 0)

    def test_linked_log_or_tail_never_modifies_target_or_truncates_log(self):
        for link in ('symlink_to', 'hardlink_to'):
            with self.subTest(link=link), tempfile.TemporaryDirectory() as d:
                log = Path(d) / 'points.jsonl'
                target = Path(d) / 'outside'
                original = b'keep this file'
                target.write_bytes(original)
                try:
                    getattr(log, link)(target)
                except OSError:
                    self.skipTest('file links unavailable')
                with self.assertRaises(ValueError):
                    search.read_log(log, repair=True)
                with self.assertRaises(ValueError):
                    search.append(log, {'id': 1})
                log.unlink()
                log.write_bytes(b'{"id":')
                getattr(log.with_suffix('.jsonl.tail'), link)(target)
                with self.assertRaises(ValueError):
                    search.read_log(log, repair=True)
                self.assertEqual(log.read_bytes(), b'{"id":')
                self.assertEqual(target.read_bytes(), original)

    def test_dangling_link_and_linked_parent_cannot_redirect_append(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            alias = root / 'alias'
            journal = root / 'queue.jsonl'
            try:
                alias.symlink_to(root, target_is_directory=True)
                journal.symlink_to(root / 'outside')
            except OSError:
                self.skipTest('symlinks unavailable')
            for path in (journal, alias / 'outside'):
                with self.assertRaises(ValueError):
                    search.append(path, {'id': 0})
            self.assertFalse((root / 'outside').exists())

    def test_tail_sync_failure_preserves_original_record(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'points.jsonl'
            data = b'{"id": 1}\n{"id":'
            path.write_bytes(data)
            with patch.object(search.os, 'fsync', side_effect=OSError('sync failed')), self.assertRaises(OSError):
                search.read_log(path, repair=True)
            self.assertEqual(path.read_bytes(), data)

    def test_slot_capacity_respects_memory_and_core_limits(self):
        self.assertEqual(search.slot_capacity(256, 376000, 4000, 48, 100000), 3)
        with self.assertRaises(ValueError):
            search.slot_capacity(4, 100, 10, 8, 10)
        with self.assertRaises(ValueError):
            search.slot_capacity(4, 100, 10, True, 10)

    def test_prune_only_verified_terminal_attempts_and_preserve_recent(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [dict(id=i, attempt=1, verdict='allowed') for i in range(5)]
            for i in range(6):
                path = root / 'checkpoint' / str(i) / '1'
                path.mkdir(parents=True)
                (path / 'rank0').write_bytes(b'abc')
            # Point 5 is not in the verified committed list; point 1 is in use.
            self.assertEqual(search.prune_checkpoints(root, rows, keep=2, protected={1}), [(0, 1), (2, 1)])
            self.assertTrue((root / 'checkpoint/1/1/rank0').exists())
            self.assertTrue((root / 'checkpoint/3/1/rank0').exists())
            self.assertTrue((root / 'checkpoint/4/1/rank0').exists())
            self.assertTrue((root / 'checkpoint/5/1/rank0').exists())
            events = search.read_log(root / 'files.jsonl')
            self.assertEqual([e['action'] for e in events], ['delete_intent', 'deleted'] * 2)
            self.assertTrue(all(e['bytes'] == 3 for e in events))
            self.assertEqual(search.prune_checkpoints(root, rows, keep=2, protected={1}), [])
            with self.assertRaises(ValueError):
                search.prune_checkpoints(root, [dict(id=5, attempt=1, verdict='aborted')])

    def test_prune_crash_after_delete_can_retry(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [dict(id=i, attempt=1, verdict='allowed') for i in range(3)]
            for i in range(3):
                (root / 'checkpoint' / str(i) / '1').mkdir(parents=True)
            real_append = search.append
            def interrupted(path, row):
                if row['action'] == 'deleted':
                    raise OSError('simulated interruption')
                real_append(path, row)
            with patch.object(search, 'append', side_effect=interrupted):
                with self.assertRaises(OSError):
                    search.prune_checkpoints(root, rows, keep=2)
            self.assertEqual(search.prune_checkpoints(root, rows, keep=2), [])
            self.assertEqual(search.read_log(root / 'files.jsonl')[0]['action'], 'delete_intent')

    def test_prune_repairs_torn_deletion_log_before_append(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [dict(id=i, attempt=1, verdict='allowed') for i in range(3)]
            for i in range(3):
                (root / 'checkpoint' / str(i) / '1').mkdir(parents=True)
            (root / 'files.jsonl').write_bytes(b'{"action":')
            self.assertEqual(search.prune_checkpoints(root, rows, keep=2), [(0, 1)])
            self.assertEqual((root / 'files.jsonl.tail').read_bytes(), b'{"action":\n')
            self.assertEqual([e['action'] for e in search.read_log(root / 'files.jsonl')],
                             ['delete_intent', 'deleted'])

    def test_prune_refuses_linked_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            outside = root / 'outside'
            outside.mkdir()
            parent = root / 'checkpoint' / '0'
            parent.mkdir(parents=True)
            try:
                (parent / '1').symlink_to(outside, target_is_directory=True)
            except OSError:
                self.skipTest('symlink creation unavailable')
            with self.assertRaises(ValueError):
                search.prune_checkpoints(root, [dict(id=0, attempt=1, verdict='allowed')])
            self.assertTrue(outside.exists())

    def test_prune_refuses_nested_link_before_any_deletion(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [dict(id=i, attempt=1, verdict='allowed') for i in range(3)]
            for i in range(3):
                (root / 'checkpoint' / str(i) / '1').mkdir(parents=True)
            entry = root / 'checkpoint/0/1/linked'
            entry.touch()
            original = Path.is_symlink
            with patch.object(Path, 'is_symlink', lambda p: p == entry or original(p)):
                with self.assertRaises(ValueError):
                    search.prune_checkpoints(root, rows, keep=2)
            self.assertTrue(entry.exists())
            self.assertFalse((root / 'files.jsonl').exists())


if __name__ == '__main__':
    unittest.main()

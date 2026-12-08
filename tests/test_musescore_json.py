"""Tests for musescore_json.py. Run with: python -m unittest discover tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from musescore_json import (tpc_to_note_name, note_name_to_midi,  # noqa: E402
                            choose_spelling, quantize_voice, decode_region,
                            steps_region, enharmonic_names)


class TestSpelling(unittest.TestCase):
    def test_tpc_to_note_name(self):
        self.assertEqual(tpc_to_note_name(14, 60), 'C4')
        self.assertEqual(tpc_to_note_name(20, 66), 'F#4')
        self.assertEqual(tpc_to_note_name(12, 70), 'B-4')
        self.assertEqual(tpc_to_note_name(26, 60), 'B#3')   # B# below middle C
        self.assertEqual(tpc_to_note_name(7, 59), 'C-4')    # Cb4 = B3
        self.assertEqual(tpc_to_note_name(None, 61), 'C#4')
        self.assertEqual(tpc_to_note_name(-1, 63), 'D#4')

    def test_round_trip(self):
        for tpc in range(0, 34):
            for midi in range(36, 85):
                fifths = tpc - 14
                alter = (fifths + 1) // 7
                step = 'FCGDAEB'[(fifths + 1) % 7]
                steps = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
                if (steps[step] + alter - midi) % 12:
                    continue  # tpc does not match this pitch
                self.assertEqual(note_name_to_midi(tpc_to_note_name(tpc, midi)), midi)

    def test_note_name_to_midi_specials(self):
        for symbol in ['__', 'START', 'END', 'OOR', 'XX', 'rest']:
            self.assertIsNone(note_name_to_midi(symbol))
        self.assertEqual(note_name_to_midi('E--4'), 62)

    def test_enharmonics(self):
        names = enharmonic_names(65)
        self.assertIn('F4', names)
        self.assertIn('E#4', names)
        self.assertIn('G--4', names)
        for name in names:
            self.assertEqual(note_name_to_midi(name), 65)

    def test_choose_spelling(self):
        known = {'F4': 1, 'G4': 2}
        self.assertEqual(choose_spelling('E#4', 65, known), 'F4')
        self.assertEqual(choose_spelling('G4', 67, known), 'G4')
        self.assertIsNone(choose_spelling('A4', 69, known))
        # out of range is left to the dataset's OOR handling
        self.assertEqual(choose_spelling('C7', 96, known, (60, 81)), 'C7')


class TestQuantize(unittest.TestCase):
    def test_simple_voice(self):
        events = [
            {'tick': 0, 'duration': 480, 'pitch': 60, 'tpc': 14},
            {'tick': 480, 'duration': 240, 'pitch': None},
            {'tick': 720, 'duration': 240, 'pitch': 62, 'tpc': 16, 'fermata': True},
        ]
        out = quantize_voice(events, 120, 8)
        self.assertEqual(out, [
            {'start': 0, 'duration': 4, 'name': 'C4', 'fermata': False},
            {'start': 4, 'duration': 2, 'name': None, 'fermata': False},
            {'start': 6, 'duration': 2, 'name': 'D4', 'fermata': True},
        ])

    def test_gaps_and_padding_become_rests(self):
        events = [{'tick': 240, 'duration': 240, 'pitch': 60, 'tpc': 14}]
        out = quantize_voice(events, 120, 8)
        self.assertEqual([(e['start'], e['duration'], e['name']) for e in out],
                         [(0, 2, None), (2, 2, 'C4'), (4, 4, None)])
        self.assertEqual(sum(e['duration'] for e in out), 8)

    def test_triplets_are_snapped(self):
        # eighth-note triplet: 160 ticks each
        events = [{'tick': t, 'duration': 160, 'pitch': 60 + i, 'tpc': None}
                  for i, t in enumerate([0, 160, 320])]
        out = quantize_voice(events, 120, 4)
        self.assertEqual(sum(e['duration'] for e in out), 4)
        self.assertEqual(out[0]['start'], 0)


class TestDecode(unittest.TestCase):
    index2note = {0: '__', 1: 'C4', 2: 'D4', 3: 'rest', 4: 'START', 5: 'OOR'}

    def test_decode_region(self):
        indices = [1, 0, 0, 0, 2, 0, 3, 3]
        out = decode_region(indices, 0, 8, self.index2note, 0)
        self.assertEqual(out, [
            {'start': 0, 'duration': 4, 'pitch': 60},
            {'start': 4, 'duration': 2, 'pitch': 62},
            {'start': 6, 'duration': 2, 'pitch': None},
        ])

    def test_region_starting_inside_held_note(self):
        indices = [1, 0, 0, 0, 2, 0, 0, 0]
        out = decode_region(indices, 2, 6, self.index2note, 0)
        self.assertEqual(out, [
            {'start': 2, 'duration': 2, 'pitch': 60},
            {'start': 4, 'duration': 2, 'pitch': 62},
        ])

    def test_special_symbols_are_rests(self):
        indices = [4, 5, 1]
        out = decode_region(indices, 0, 3, self.index2note, 0)
        self.assertEqual(out, [
            {'start': 0, 'duration': 2, 'pitch': None},
            {'start': 2, 'duration': 1, 'pitch': 60},
        ])

    def test_covers_whole_region(self):
        indices = [0, 0, 1, 0, 3, 2, 0, 0]
        out = decode_region(indices, 1, 7, self.index2note, 0)
        self.assertEqual(out[0]['start'], 1)
        self.assertEqual(sum(e['duration'] for e in out), 6)


class TestRegion(unittest.TestCase):
    def test_steps_region(self):
        self.assertEqual(steps_region(480, 1920, 120, 64), (4, 16))
        self.assertEqual(steps_region(500, 1900, 120, 64), (4, 16))
        self.assertEqual(steps_region(0, 99999, 120, 64), (0, 64))


if __name__ == '__main__':
    unittest.main()

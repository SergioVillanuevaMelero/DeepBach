"""
Pure-Python helpers for the MuseScore 4 JSON protocol (see /compose_json in
musescore_flask_server.py and musescore4/DeepBach/DeepBach.qml).

MuseScore 4 plugins can no longer export the score to a file (writeScore was
removed), so the plugin reads the notes itself and sends them as JSON.
Nothing in this module depends on torch or music21, so it can be unit-tested
on its own.

Conventions
-----------
* "MuseScore ticks": MuseScore's own time unit (`division` ticks per quarter,
  480 by default).
* "steps": DeepBach's time unit, `subdivision` steps per quarter
  (4, i.e. sixteenth notes).
* Note names use music21 spelling: step letter, '#' for sharp, '-' for flat,
  then the octave, e.g. 'C#4', 'B-3'.
"""
import math

STEP_SEMITONES = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
# Order of the steps along the line of fifths, starting from F.
FIFTHS_ORDER = 'FCGDAEB'
SHARP_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def midi_to_sharp_name(midi):
    """Default spelling (sharps) of a MIDI pitch, e.g. 61 -> 'C#4'."""
    return SHARP_NAMES[midi % 12] + str(midi // 12 - 1)


def tpc_to_note_name(tpc, midi):
    """
    Convert MuseScore's tonal pitch class plus MIDI pitch to a music21 name.

    MuseScore's tpc is the position on the line of fifths with C = 14,
    G = 15, F = 13, F# = 20, Bb = 12, ... (valid range -1..33, -1 = invalid).
    Falls back to sharp spelling when tpc is missing or invalid.
    """
    if tpc is None or not (-1 < tpc <= 33):
        return midi_to_sharp_name(midi)
    fifths = tpc - 14
    step = FIFTHS_ORDER[(fifths + 1) % 7]
    alter = (fifths + 1) // 7  # floor division, also correct for flats
    octave = (midi - alter) // 12 - 1
    accidental = '#' * alter if alter > 0 else '-' * (-alter)
    return step + accidental + str(octave)


def note_name_to_midi(name):
    """
    music21 note name -> MIDI pitch. Returns None for anything that is not a
    pitched note (rests and DeepBach's special symbols: '__', 'START', 'END',
    'OOR', 'XX', 'rest').
    """
    if not name or name[0] not in STEP_SEMITONES:
        return None
    step = name[0]
    i = 1
    alter = 0
    while i < len(name) and name[i] in '#-':
        alter += 1 if name[i] == '#' else -1
        i += 1
    try:
        octave = int(name[i:])
    except ValueError:
        return None
    return (octave + 1) * 12 + STEP_SEMITONES[step] + alter


def enharmonic_names(midi):
    """All spellings of a MIDI pitch with at most two sharps or flats."""
    names = []
    for step, semitones in STEP_SEMITONES.items():
        for alter in (0, 1, -1, 2, -2):
            pitch_class = (semitones + alter) % 12
            if pitch_class != midi % 12:
                continue
            octave = (midi - alter - semitones) // 12 - 1
            accidental = '#' * alter if alter > 0 else '-' * (-alter)
            names.append(step + accidental + str(octave))
    return names


def choose_spelling(name, midi, known_names, voice_range=None):
    """
    Return a spelling of `midi` that DeepBach knows for this voice.

    DeepBach's vocabulary is per voice and fixed after training; feeding it an
    unknown spelling (e.g. 'E#4' when it only saw 'F4') would add a new index
    and crash the embedding layer. Out-of-range pitches are left alone: the
    dataset code maps them to its OOR symbol. Returns None when no known
    spelling exists (the caller then uses a rest).
    """
    if voice_range is not None:
        low, high = voice_range
        if midi < low or midi > high:
            return name
    if name in known_names:
        return name
    for candidate in enharmonic_names(midi):
        if candidate in known_names:
            return candidate
    return None


def quantize_voice(events, ticks_per_step, length_steps):
    """
    Quantize one voice read from MuseScore to DeepBach's step grid.

    :param events: list of dicts with keys 'tick', 'duration' (MuseScore
        ticks), 'pitch' (MIDI or None for a rest), optional 'tpc' and
        'fermata'.
    :param ticks_per_step: MuseScore ticks per DeepBach step (120 for
        division 480 and sixteenth-note steps).
    :param length_steps: total length of the voice in steps.
    :return: contiguous list of dicts {'start', 'duration' (steps),
        'name' (music21 name or None for rest), 'fermata'} covering exactly
        [0, length_steps). Gaps become rests; consecutive rests are merged.
    """
    # slot value: None = nothing yet, or ('onset', name, fermata) / 'cont'
    slots = [None] * length_steps
    for ev in sorted(events, key=lambda e: e['tick']):
        start = int(round(ev['tick'] / float(ticks_per_step)))
        end = int(round((ev['tick'] + ev['duration']) / float(ticks_per_step)))
        start = max(0, min(start, length_steps))
        end = max(0, min(end, length_steps))
        if end <= start:
            continue  # shorter than a step after quantization: dropped
        pitch = ev.get('pitch')
        name = None if pitch is None else tpc_to_note_name(ev.get('tpc'), pitch)
        slots[start] = ('onset', name, bool(ev.get('fermata')))
        for i in range(start + 1, end):
            slots[i] = 'cont'

    result = []
    for i, slot in enumerate(slots):
        if isinstance(slot, tuple):
            _, name, fermata = slot
            if name is None and result and result[-1]['name'] is None \
                    and not fermata and not result[-1]['fermata']:
                result[-1]['duration'] += 1
            else:
                result.append({'start': i, 'duration': 1,
                               'name': name, 'fermata': fermata})
        elif slot == 'cont' and result:
            result[-1]['duration'] += 1
        else:  # gap or orphan continuation -> rest
            if result and result[-1]['name'] is None and not result[-1]['fermata']:
                result[-1]['duration'] += 1
            else:
                result.append({'start': i, 'duration': 1,
                               'name': None, 'fermata': False})
    return result


def decode_region(indices, start, end, index2note, slur_index):
    """
    Turn one voice of DeepBach's output tensor into note events.

    :param indices: list of ints, one per step, WITHOUT the START/END padding.
    :param start, end: region to decode, in steps.
    :param index2note: DeepBach's index -> note-name dict for this voice.
    :param slur_index: index of the '__' (hold) symbol for this voice.
    :return: list of {'start', 'duration' (steps), 'pitch' (MIDI or None)}
        covering exactly [start, end). A region that starts in the middle of
        a held note starts with that note re-articulated.
    """
    events = []
    for t in range(start, end):
        idx = indices[t]
        if idx == slur_index and events:
            events[-1]['duration'] += 1
            continue
        if idx == slur_index:
            # region starts while a note is held: find which note
            j = t - 1
            while j >= 0 and indices[j] == slur_index:
                j -= 1
            idx = indices[j] if j >= 0 else None
        name = index2note.get(idx) if idx is not None else None
        pitch = note_name_to_midi(name) if name is not None else None
        if pitch is None and events and events[-1]['pitch'] is None:
            events[-1]['duration'] += 1  # merge consecutive rests
        else:
            events.append({'start': t, 'duration': 1, 'pitch': pitch})
    return events


def steps_region(start_tick, end_tick, ticks_per_step, length_steps):
    """MuseScore tick range -> step range [a, b), widened to whole steps."""
    a = int(start_tick // ticks_per_step)
    b = int(math.ceil(end_tick / float(ticks_per_step)))
    a = max(0, min(a, length_steps))
    b = max(0, min(b, length_steps))
    return a, b

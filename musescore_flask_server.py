import math
import os
import pickle
import click
import tempfile
from glob import glob
import subprocess

import music21
import numpy as np
from flask import Flask, request, make_response, jsonify
from music21 import musicxml, converter
from tqdm import tqdm
import torch
import logging
from logging import handlers as logging_handlers

from DatasetManager.chorale_dataset import ChoraleDataset
from DatasetManager.dataset_manager import DatasetManager
from DatasetManager.metadata import FermataMetadata, TickMetadata, KeyMetadata
from DeepBach.model_manager import DeepBach
from DatasetManager.helpers import SLUR_SYMBOL
from musescore_json import (quantize_voice, decode_region, steps_region,
                            choose_spelling)

UPLOAD_FOLDER = '/tmp'
ALLOWED_EXTENSIONS = {'xml', 'mxl', 'mid', 'midi'}

app = Flask(__name__)

deepbach = None
_tensor_metadata = None
_num_iterations = None
_sequence_length_ticks = None
_ticks_per_quarter = None
_tensor_sheet = None

# TODO use this parameter or extract it from the metadata somehow
timesignature = music21.meter.TimeSignature('4/4')

# generation parameters
# todo put in click?
batch_size_per_voice = 8

metadatas = [
    FermataMetadata(),
    TickMetadata(subdivision=_ticks_per_quarter),
    KeyMetadata()
]

response_headers = {"Content-Type": "text/html",
                    "charset":      "utf-8"
                    }


@click.command()
@click.option('--note_embedding_dim', default=20,
              help='size of the note embeddings')
@click.option('--meta_embedding_dim', default=20,
              help='size of the metadata embeddings')
@click.option('--num_layers', default=2,
              help='number of layers of the LSTMs')
@click.option('--lstm_hidden_size', default=256,
              help='hidden size of the LSTMs')
@click.option('--dropout_lstm', default=0.5,
              help='amount of dropout between LSTM layers')
@click.option('--dropout_lstm', default=0.5,
              help='amount of dropout between LSTM layers')
@click.option('--linear_hidden_size', default=256,
              help='hidden size of the Linear layers')
@click.option('--num_iterations', default=100,
              help='number of parallel pseudo-Gibbs sampling iterations (for a single update)')
@click.option('--sequence_length_ticks', default=64,
              help='length of the generated chorale (in ticks)')
@click.option('--ticks_per_quarter', default=4,
              help='number of ticks per quarter note')
@click.option('--port', default=5000,
              help='port to serve on')
def init_app(note_embedding_dim,
             meta_embedding_dim,
             num_layers,
             lstm_hidden_size,
             dropout_lstm,
             linear_hidden_size,
             num_iterations,
             sequence_length_ticks,
             ticks_per_quarter,
             port
             ):
    global metadatas
    global _sequence_length_ticks
    global _num_iterations
    global _ticks_per_quarter
    global bach_chorales_dataset

    _ticks_per_quarter = ticks_per_quarter
    _sequence_length_ticks = sequence_length_ticks
    _num_iterations = num_iterations

    dataset_manager = DatasetManager()
    chorale_dataset_kwargs = {
        'voice_ids':      [0, 1, 2, 3],
        'metadatas':      metadatas,
        'sequences_size': 8,
        'subdivision':    4
    }

    _bach_chorales_dataset: ChoraleDataset = dataset_manager.get_dataset(
        name='bach_chorales',
        **chorale_dataset_kwargs
    )
    bach_chorales_dataset = _bach_chorales_dataset

    assert sequence_length_ticks % bach_chorales_dataset.subdivision == 0

    global deepbach
    deepbach = DeepBach(
        dataset=bach_chorales_dataset,
        note_embedding_dim=note_embedding_dim,
        meta_embedding_dim=meta_embedding_dim,
        num_layers=num_layers,
        lstm_hidden_size=lstm_hidden_size,
        dropout_lstm=dropout_lstm,
        linear_hidden_size=linear_hidden_size
    )
    deepbach.load()
    deepbach.cuda()

    # launch the script
    # use threaded=True to fix Chrome/Chromium engine hanging on requests
    # [https://stackoverflow.com/a/30670626]
    local_only = False
    if local_only:
        # accessible only locally:
        app.run(threaded=True)
    else:
        # accessible from outside:
        app.run(host='0.0.0.0', port=port, threaded=True)


def get_fermatas_tensor(metadata_tensor: torch.Tensor) -> torch.Tensor:
    """
    Extract the fermatas tensor from a metadata tensor
    """
    fermatas_index = [m.__class__ for m in metadatas].index(
        FermataMetadata().__class__)
    # fermatas are shared across all voices so we only consider the first voice
    soprano_voice_metadata = metadata_tensor[0]

    # `soprano_voice_metadata` has shape
    # `(sequence_duration, len(metadatas + 1))`  (accouting for the voice
    # index metadata)
    # Extract fermatas for all steps
    return soprano_voice_metadata[:, fermatas_index]


def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def compose_from_scratch():
    """
    Return a new, generated sheet
    Usage:
        - Request: empty, generation is done in an unconstrained fashion
        - Response: a sheet, MusicXML
    """
    global deepbach
    global _sequence_length_ticks
    global _num_iterations
    global _tensor_sheet
    global _tensor_metadata

    # Use more iterations for the initial generation step
    # FIXME hardcoded 4/4 time-signature
    num_measures_generation = math.floor(_sequence_length_ticks /
                                         deepbach.dataset.subdivision)
    initial_num_iterations = math.floor(_num_iterations * num_measures_generation
                                        / 3)  # HACK hardcoded reduction

    (generated_sheet, _tensor_sheet, _tensor_metadata) = (
        deepbach.generation(num_iterations=initial_num_iterations,
                            sequence_length_ticks=_sequence_length_ticks)
    )
    return generated_sheet


@app.route('/compose', methods=['POST'])
def compose():
    global deepbach
    global _num_iterations
    global _sequence_length_ticks
    global _tensor_sheet
    global _tensor_metadata
    global bach_chorales_dataset

    # global models
    NUM_MIDI_TICKS_IN_SIXTEENTH_NOTE = 120
    start_tick_selection = int(float(
        request.form['start_tick']) / NUM_MIDI_TICKS_IN_SIXTEENTH_NOTE)
    end_tick_selection = int(
        float(request.form['end_tick']) / NUM_MIDI_TICKS_IN_SIXTEENTH_NOTE)
    file_path = request.form['file_path']
    root, ext = os.path.splitext(file_path)
    dir = os.path.dirname(file_path)
    assert ext == '.mxl'
    xml_file = f'{root}.xml'

    # if no selection REGENERATE and set chorale length
    if start_tick_selection == 0 and end_tick_selection == 0:
        generated_sheet = compose_from_scratch()
        generated_sheet.write('xml', xml_file)
        return sheet_to_response(generated_sheet)
    else:        
        # --- Parse request---
        # Old method: does not work because the MuseScore plugin does not export to xml but only to compressed .mxl
        # with tempfile.NamedTemporaryFile(mode='wb', suffix='.xml') as file:
        #     print(file.name)
        #     xml_string = request.form['xml_string']
        #     file.write(xml_string)
        #     music21_parsed_chorale = converter.parse(file.name)

        # file_path points to an mxl file: we extract it
        subprocess.run(f'unzip -o {file_path} -d  {dir}', shell=True)
        music21_parsed_chorale = converter.parse(xml_file)
        
        
        _tensor_sheet, _tensor_metadata = bach_chorales_dataset.transposed_score_and_metadata_tensors(music21_parsed_chorale, semi_tone=0)

        start_voice_index = int(request.form['start_staff'])
        end_voice_index = int(request.form['end_staff']) + 1

        time_index_range_ticks = [start_tick_selection, end_tick_selection]

        region_length = end_tick_selection - start_tick_selection

        # compute batch_size_per_voice:
        if region_length <= 8:
            batch_size_per_voice = 2
        elif region_length <= 16:
            batch_size_per_voice = 4
        else:
            batch_size_per_voice = 8


        num_total_iterations = int(_num_iterations * region_length / batch_size_per_voice)

        fermatas_tensor = get_fermatas_tensor(_tensor_metadata)

        # --- Generate---
        (output_sheet,
            _tensor_sheet,
            _tensor_metadata) = deepbach.generation(
            tensor_chorale=_tensor_sheet,
            tensor_metadata=_tensor_metadata,
            temperature=1.,
            batch_size_per_voice=batch_size_per_voice,
            num_iterations=num_total_iterations,
            sequence_length_ticks=_sequence_length_ticks,
            time_index_range_ticks=time_index_range_ticks,
            fermatas=fermatas_tensor,
            voice_index_range=[start_voice_index, end_voice_index],
            random_init=True
        )


        
        output_sheet.write('xml', xml_file)
        response = sheet_to_response(sheet=output_sheet)
        return response


def get_fermatas_tensor(metadata_tensor: torch.Tensor) -> torch.Tensor:
    """
    Extract the fermatas tensor from a metadata tensor
    """
    fermatas_index = [m.__class__ for m in metadatas].index(
        FermataMetadata().__class__)
    # fermatas are shared across all voices so we only consider the first voice
    soprano_voice_metadata = metadata_tensor[0]

    # `soprano_voice_metadata` has shape
    # `(sequence_duration, len(metadatas + 1))`  (accouting for the voice
    # index metadata)
    # Extract fermatas for all steps
    return soprano_voice_metadata[:, fermatas_index]


def sheet_to_response(sheet):
    # convert sheet to xml
    goe = musicxml.m21ToXml.GeneralObjectExporter(sheet)
    xml_chorale_string = goe.parse()

    response = make_response((xml_chorale_string, response_headers))
    return response


@app.route('/test', methods=['POST', 'GET'])
def test_generation():
    response = make_response(('TEST', response_headers))

    if request.method == 'POST':
        print(request)

    return response


@app.route('/models', methods=['GET'])
def get_models():
    models_list = ['Deepbach']
    return jsonify(models_list)


@app.route('/current_model', methods=['POST', 'PUT'])
def current_model_update():
    return 'Model is only loaded once'


@app.route('/current_model', methods=['GET'])
def current_model_get():
    return 'DeepBach'


# ---------------------------------------------------------------------------
# MuseScore 4 protocol (JSON instead of MusicXML files)
# ---------------------------------------------------------------------------

def _json_error(message, status=400):
    response = jsonify(error=message)
    response.status_code = status
    return response


def _build_music21_score(quantized_voices, time_signature):
    """Build a music21 score from voices returned by quantize_voice()."""
    dataset = deepbach.dataset
    score = music21.stream.Score()
    part_names = ['Soprano', 'Alto', 'Tenor', 'Bass']
    for voice_index, events in enumerate(quantized_voices):
        part = music21.stream.Part(id=part_names[voice_index])
        part.append(music21.meter.TimeSignature(time_signature))
        known_names = dataset.note2index_dicts[voice_index]
        voice_range = dataset.voice_ranges[voice_index]
        for ev in events:
            element = music21.note.Rest()
            if ev['name'] is not None:
                midi = music21.pitch.Pitch(ev['name']).midi
                name = choose_spelling(ev['name'], midi, known_names,
                                       voice_range)
                if name is None:
                    app.logger.warning('Voice %d: %s unknown to the model, '
                                       'replaced with a rest',
                                       voice_index, ev['name'])
                else:
                    element = music21.note.Note(name)
            element.duration = music21.duration.Duration(
                ev['duration'] / dataset.subdivision)
            if ev['fermata'] and element.isNote:
                element.expressions.append(music21.expressions.Fermata())
            part.append(element)
        score.insert(0, part)
    return score


@app.route('/compose_json', methods=['POST'])
def compose_json():
    """
    Used by the MuseScore 4 plugin (musescore4/DeepBach/DeepBach.qml).

    Request (JSON):
        division        MuseScore ticks per quarter note (usually 480)
        score_end_tick  length of the score in MuseScore ticks
        time_signature  e.g. "4/4" (optional)
        voices          4 lists of {tick, duration, pitch|null, tpc, fermata}
        start_tick, end_tick    selected range in MuseScore ticks;
                                omit both to compose from scratch
        start_staff, end_staff  selected staves, end exclusive

    Response (JSON):
        steps_per_quarter, start, end (steps), start_voice, end_voice,
        from_scratch, voices: {voice_index: [{start, duration, pitch|null}]}
    """
    payload = request.get_json(force=True, silent=True)
    if payload is None:
        return _json_error('Expected a JSON body')

    dataset = deepbach.dataset
    subdivision = dataset.subdivision
    num_voices = dataset.num_voices
    timesteps_ticks = dataset.sequences_size * subdivision // 2

    division = int(payload.get('division', 480))
    if division % subdivision != 0:
        return _json_error(f'division {division} is not a multiple of '
                           f'{subdivision}')
    ticks_per_step = division // subdivision

    start_tick = payload.get('start_tick')
    end_tick = payload.get('end_tick')
    from_scratch = (start_tick is None or end_tick is None
                    or end_tick <= start_tick)

    if from_scratch:
        num_measures = math.floor(_sequence_length_ticks / subdivision)
        initial_num_iterations = math.floor(_num_iterations * num_measures / 3)
        _, tensor_chorale, _ = deepbach.generation(
            num_iterations=initial_num_iterations,
            sequence_length_ticks=_sequence_length_ticks)
        a, b = 0, _sequence_length_ticks
        start_voice, end_voice = 0, num_voices
    else:
        voices_in = payload.get('voices') or []
        if len(voices_in) != num_voices:
            return _json_error(f'Expected {num_voices} voices (one per staff, '
                               f'SATB), got {len(voices_in)}')
        score_end_tick = int(payload['score_end_tick'])
        length_steps = int(math.ceil(score_end_tick / float(ticks_per_step)))
        a, b = steps_region(start_tick, end_tick, ticks_per_step,
                            length_steps)
        if b <= a:
            return _json_error('Selected region is shorter than one '
                               'sixteenth note')
        start_voice = max(0, int(payload.get('start_staff', 0)))
        end_voice = min(num_voices, int(payload.get('end_staff', num_voices)))
        if end_voice <= start_voice:
            return _json_error('Select at least one of the first four staves')

        quantized = [quantize_voice(v, ticks_per_step, length_steps)
                     for v in voices_in]
        notes_per_voice = [sum(1 for e in voice if e['name'] is not None)
                           for voice in quantized]
        app.logger.info('compose_json: %d steps, region %d-%d, staves %d-%d, '
                        'notes per voice %s', length_steps, a, b,
                        start_voice, end_voice, notes_per_voice)
        if sum(notes_per_voice) == 0:
            return _json_error('No notes were received from the score. '
                               'Are the first four staves empty?')
        score = _build_music21_score(
            quantized, payload.get('time_signature') or '4/4')
        tensor_sheet, tensor_metadata = \
            dataset.transposed_score_and_metadata_tensors(score, semi_tone=0)

        region_length = b - a
        if region_length <= 8:
            batch_size = 2
        elif region_length <= 16:
            batch_size = 4
        else:
            batch_size = 8
        num_total_iterations = max(
            1, int(_num_iterations * region_length / batch_size))

        fermata_index = [isinstance(m, FermataMetadata)
                         for m in dataset.metadatas].index(True)
        fermatas = tensor_metadata[0, :, fermata_index]

        _, tensor_chorale, _ = deepbach.generation(
            tensor_chorale=tensor_sheet,
            tensor_metadata=tensor_metadata,
            temperature=1.,
            batch_size_per_voice=batch_size,
            num_iterations=num_total_iterations,
            time_index_range_ticks=[a, b],
            fermatas=fermatas,
            voice_index_range=[start_voice, end_voice],
            random_init=True)

    # generation() returns the chorale with START/END padding on both sides
    tensor_chorale = tensor_chorale[:, timesteps_ticks:
                                    tensor_chorale.size(1) - timesteps_ticks]

    voices_out = {}
    for v in range(start_voice, end_voice):
        indices = [int(x) for x in tensor_chorale[v]]
        voices_out[str(v)] = decode_region(
            indices, a, b,
            dataset.index2note_dicts[v],
            dataset.note2index_dicts[v][SLUR_SYMBOL])

    return jsonify(steps_per_quarter=subdivision,
                   start=a, end=b,
                   start_voice=start_voice, end_voice=end_voice,
                   from_scratch=from_scratch,
                   voices=voices_out)


if __name__ == '__main__':
    file_handler = logging_handlers.RotatingFileHandler(
        'app.log', maxBytes=10000, backupCount=5)

    app.logger.addHandler(file_handler)
    app.logger.setLevel(logging.INFO)
init_app()

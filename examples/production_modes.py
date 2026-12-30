"""Run all four modes: python -m examples.production_modes (no MIDI hardware)."""

import json

from ctor.continuator import Continuator2
from ctor.production import ProductionRequest
from midi_stuff.mini_muse import Note


CORPUS = (
    (60, 62, 64, 62, 60, 65, 67, 65, 60),
    (60, 64, 67, 64, 60, 62, 65, 62, 60),
    (60, 65, 64, 62, 60, 67, 65, 64, 60),
    (60, 62, 60, 64, 60, 65, 60, 67, 60),
)


def make_phrase(pitches):
    notes = [Note(pitch, 80, 1, i) for i, pitch in enumerate(pitches)]
    Continuator2.set_delta_notes(notes)
    return notes


def learned_engine(seed=17):
    engine = Continuator2(kmax=4, seed=seed)
    for pitches in CORPUS:
        engine.learn_phrase(make_phrase(pitches), False)
    return engine


def scenarios():
    source = make_phrase(CORPUS[0])
    return (
        (ProductionRequest('continue', note_count=4), source[:2]),
        (ProductionRequest('answer', note_count=7, return_to_opening=True), source[:2]),
        (ProductionRequest('vary'), source),
        (ProductionRequest('generate', note_count=9, close=True), None),
    )


def main():
    engine = learned_engine()
    for request, source in scenarios():
        result = engine.produce(request, source)
        assert result.details['failure_reason'] is None, result.details
        # Keep result.notes/trace/details for raw continuation context. The
        # prepared copy is the common source for display, playback and export.
        played = engine.prepare_piano_output(result.notes)
        print(json.dumps(dict(mode=request.mode, pitches=[n.pitch for n in played], details=result.details)))


if __name__ == '__main__':
    main()

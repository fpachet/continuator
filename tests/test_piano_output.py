from io import BytesIO
import random

import mido

import pytest

from ctor.continuator import Continuator2
from midi_stuff.mini_muse import Note


def state(notes):
    return [vars(n).copy() for n in notes]


def test_simultaneous_duplicates_merge_and_a_later_restrike_takes_over():
    raw = [Note(60, 53, 2), Note(64, 77, 1), Note(60, 85, 4),
           Note(67, 80, 1), Note(60, 55, .4, 2)]
    engine = Continuator2()
    engine.set_delta_notes(raw)
    engine.learn_phrase(raw, False)
    saved = state(raw)
    clean = engine.prepare_piano_output(raw)
    assert state(raw) == state(engine.get_phrase(0)) == saved
    assert [(x.pitch, x.start_time) for x in clean] == [(60, 0), (64, 0), (67, 0), (60, 2)]
    assert clean[0].velocity == 85 and clean[-1].velocity == 55
    assert clean[0].get_end_time() == pytest.approx(1.996)
    assert clean[-1].get_end_time() == 4
    assert clean[0].overlaps_right() and not clean[-1].overlaps_left()
    assert state(engine.prepare_piano_output(clean)) == state(clean)


def test_adjacent_restrikes_remain_separate_and_delta_roundoff_is_not_a_new_chord():
    raw = [Note(63, 52, .4, .25), Note(63, 85, 1, .25 - 1e-14),
           Note(62, 70, 1, .2505), Note(63, 65, .005, .251)]
    clean = Continuator2.prepare_piano_output(raw)
    assert len(clean) == 3
    assert clean[0].velocity == 85
    assert .2505 < clean[0].get_end_time() < .251
    assert clean[2].get_end_time() == pytest.approx(1.25)


def test_played_keys_at_every_attack_and_balanced_midi():
    rng = random.Random(151)
    engine = Continuator2()
    for _ in range(250):
        t = 0
        raw = []
        for i in range(30):
            t += rng.choice((0, 0, 1, 2)) / 16
            raw.append(Note(rng.randrange(50, 56), 75, rng.randrange(1, 20) / 16, t))
        clean = engine.prepare_piano_output(raw)
        assert len(clean) == len({(n.pitch, n.start_time) for n in raw})
        assert {(n.pitch, n.start_time) for n in clean} == {(n.pitch, n.start_time) for n in raw}
        for t in {n.start_time for n in raw}:
            assert {n.pitch for n in clean if n.start_time <= t < n.get_end_time()} == {
                n.pitch for n in raw if n.start_time <= t < n.get_end_time()
            }
        down = set()
        for e in engine.create_mido_sequence(clean).tracks[0]:
            if e.type == "note_on":
                assert e.note not in down
                down.add(e.note)
            elif e.type == "note_off":
                down.remove(e.note)
        assert not down


def test_empty_zero_length_and_invalid_notes():
    prepare = Continuator2.prepare_piano_output
    assert prepare([]) == []
    assert prepare([Note(60, 60, 0)])[0].duration > 0
    with pytest.raises(ValueError):
        prepare([Note(60, 60, 1, 1), Note(60, 60, 1, .5)])
    with pytest.raises(ValueError):
        prepare([Note(60, 60, -1)])


def midi_events(engine, notes):
    """Inspect an actual serialized SMF, retaining event order within a tick."""
    buffer = BytesIO()
    engine.create_mido_sequence(notes).save(file=buffer)
    buffer.seek(0)
    decoded = mido.MidiFile(file=buffer)
    tick = 0
    events = []
    for message in decoded.tracks[0]:
        assert isinstance(message.time, int) and message.time >= 0
        tick += message.time
        if message.type in ("note_on", "note_off"):
            events.append((tick, message))
    return decoded.ticks_per_beat, events


def assert_balanced(events):
    down = set()
    for _, message in events:
        if message.type == "note_on" and message.velocity > 0:
            assert message.note not in down
            down.add(message.note)
        else:
            assert message.note in down
            down.remove(message.note)
    assert not down


def test_piano_retrigger_gaps_do_not_accumulate_midi_drift():
    engine = Continuator2()
    raw = [Note(60, 80, 2, start_time=i) for i in range(100)]
    saved = state(raw)
    prepared = engine.prepare_piano_output(raw)
    prepared_state = state(prepared)
    resolution, events = midi_events(engine, prepared)
    onsets = [tick for tick, message in events if message.type == "note_on"]
    assert onsets == [i * resolution for i in range(100)]
    assert_balanced(events)
    assert state(raw) == saved
    assert state(prepared) == prepared_state


def test_fractional_rolled_attacks_round_absolute_times_without_drift():
    engine = Continuator2()
    raw = [Note(60 + i % 3, 80, .75, i / 37) for i in range(300)]
    prepared = engine.prepare_piano_output(raw)
    resolution, events = midi_events(engine, prepared)
    onsets = [tick for tick, message in events if message.type == "note_on"]
    assert len(prepared) == len(raw)
    assert onsets == [round(note.start_time * resolution) for note in prepared]
    assert all(abs(tick / resolution - note.start_time) <= .5 / resolution + 1e-12
               for tick, note in zip(onsets, prepared))
    assert_balanced(events)


def test_collapsed_retrigger_gap_keeps_old_off_before_new_on():
    engine = Continuator2()
    raw = [Note(60, 80, .002, 0), Note(60, 90, .1, .001)]
    prepared = engine.prepare_piano_output(raw)
    assert 0 < prepared[0].get_end_time() < prepared[1].start_time
    _, events = midi_events(engine, prepared)
    # Distinct floating-point attacks can share a tick. Preserve their event
    # sequence rather than moving attacks or merging keys in the generic writer.
    assert [(tick, message.type) for tick, message in events[:3]] == [
        (0, "note_on"), (0, "note_off"), (0, "note_on")]
    assert_balanced(events)


def test_adjacent_release_and_restrike_share_a_tick_in_safe_order():
    engine = Continuator2()
    resolution, events = midi_events(engine, [Note(60, 80, 1, 0), Note(60, 90, 1, 1)])
    assert [(tick, message.type) for tick, message in events] == [
        (0, "note_on"), (resolution, "note_off"),
        (resolution, "note_on"), (2 * resolution, "note_off")]
    assert_balanced(events)


def test_prepared_zero_length_note_has_a_positive_one_tick_hold():
    engine = Continuator2()
    raw = [Note(60, 80, 0, .25)]
    prepared = engine.prepare_piano_output(raw)
    assert state(engine.prepare_piano_output(prepared)) == state(prepared)
    resolution, events = midi_events(engine, prepared)
    assert events[0][0] == round(.25 * resolution)
    assert events[1][0] - events[0][0] == 1
    assert raw[0].duration == 0
    assert_balanced(events)


def test_generic_export_does_not_apply_piano_repair():
    engine = Continuator2()
    raw = [Note(60, 40, 2, 0), Note(60, 90, 1, 0)]
    saved = state(raw)
    resolution, events = midi_events(engine, raw)
    assert [(tick, message.velocity) for tick, message in events if message.type == "note_on"] == [
        (0, 40), (0, 90)]
    assert [tick for tick, message in events if message.type == "note_off"] == [
        resolution, 2 * resolution]
    assert state(raw) == saved


def test_generic_zero_length_note_keeps_its_own_on_before_off():
    engine = Continuator2()
    resolution, events = midi_events(engine, [Note(60, 80, 0, .25)])
    assert [(tick, message.type) for tick, message in events] == [
        (round(.25 * resolution), "note_on"), (round(.25 * resolution), "note_off")]
    assert_balanced(events)


def test_piano_output_preserves_the_accepted_raw_trace_and_handoff():
    engine = Continuator2()
    learned = [Note(60, 80, 1, 0), Note(64, 80, 1, 1), Note(67, 80, 1, 2)]
    engine.set_delta_notes(learned)
    engine.learn_phrase(learned, False)
    symbols = engine.sample_sequence(length=4, start_vp=engine.get_start_vp(),
                                     constraints={3: engine.get_end_vp()}, raise_on_fail=True)
    raw = engine.realize_vp_sequence(symbols)
    trace = engine.get_last_generation_trace()
    raw_state = state(raw)
    handoff = (engine.get_viewpoint(raw[-1]), raw[-1].start_time)
    engine.prepare_piano_output(raw)
    assert state(raw) == raw_state
    assert engine.get_last_generation_trace() == trace
    assert (engine.get_viewpoint(raw[-1]), raw[-1].start_time) == handoff

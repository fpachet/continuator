"""Production intent, exact constraints, realization provenance and piano previews."""

from copy import deepcopy
import inspect
import json
from unittest.mock import patch

import pytest
from vo_regular_bp import SharedBackoffPolicy

from benchmarks.engine_audit import phrase
from ctor.continuator import Continuator2
from ctor.production import MAX_PRODUCTION_DRAWS, ProductionRequest, ProductionResult
from midi_stuff.mini_muse import Note


def material(pitches, starts=None, durations=None, velocity=80):
    starts = list(range(len(pitches))) if starts is None else starts
    durations = [1] * len(pitches) if durations is None else durations
    notes = [Note(p, velocity, d, t) for p, t, d in zip(pitches, starts, durations)]
    Continuator2.set_delta_notes(notes)
    return notes


def model(*phrases, **kwargs):
    engine = Continuator2(kmax=2, seed=7, **kwargs)
    for notes in phrases:
        engine.learn_phrase(notes, False)
    return engine


def pitches(result):
    return [n.pitch for n in result.notes]


def state(engine):
    return [[vars(n).copy() for n in row] for row in engine.realization_store.input_sequences]


def assert_success(result, count):
    assert isinstance(result, ProductionResult)
    assert len(result.notes) == count
    assert result.details['raw_note_count'] == count
    assert result.details['failure_reason'] is None
    assert result.details['applied']['note_count'] == count
    assert result.trace
    json.dumps(result.details, allow_nan=False)
    json.dumps(result.trace, allow_nan=False)


def assert_failure(engine, result, reason):
    assert result.notes == result.trace == []
    assert result.details['failure_reason'] == reason
    assert result.details['handoff_viewpoint'] is None
    assert result.details['handoff_time'] is None
    assert result.details['applied'] is None
    assert result.details['prefix_depth'] is None
    assert engine.get_last_generation_trace() == []
    json.dumps(result.details, allow_nan=False)


def test_contract_and_open_versus_closed_connected_response():
    notes = phrase([60, 62, 64])
    e = model(notes)
    assert inspect.signature(e.produce).parameters['handoff_viewpoint'].kind == inspect.Parameter.KEYWORD_ONLY
    response = e.produce(ProductionRequest('continue'), notes[:1])
    assert_success(response, 1)
    assert pitches(response) == [62]
    assert response.details['end_reason'] == 'length'
    assert response.details['prefix_depth'] == 1
    assert all(step['symbol'] != repr(e.get_end_vp()) for step in response.trace)
    answer = e.produce(ProductionRequest('answer', note_count=2), notes[:1])
    assert_success(answer, 2)
    assert pitches(answer) == [62, 64]
    assert answer.trace[-1]['symbol'] == repr(e.get_end_vp())
    assert len(answer.trace) == 3
    assert answer.details['end_reason'] == 'learned_end'
    assert answer.details['handoff_viewpoint'][0] == 64
    assert answer.details['handoff_time'] == answer.notes[-1].start_time
    assert_failure(e, e.produce(ProductionRequest('answer'), notes[:1]), 'no_solution')


def test_shorter_known_suffix_and_dead_prefix_are_explicit():
    notes = phrase([60, 62, 64])
    e = model(notes)
    incoming = phrase([99, 60])
    response = e.produce(ProductionRequest('continue', note_count=1), incoming)
    assert_success(response, 1)
    assert pitches(response) == [62] and response.details['prefix_depth'] == 1
    assert response.trace[0]['context'] == [list(e.get_viewpoint(notes[0]))]
    assert_failure(e, e.produce(ProductionRequest('continue', note_count=1), phrase([99])), 'unusable_prefix')


def test_handoff_replaces_only_the_last_viewpoint_and_preserves_its_bin():
    notes = phrase([60, 62, 64])
    e = model(notes)
    incoming = material([60, 99], durations=[1, .1])
    saved = deepcopy([vars(n) for n in incoming])
    with patch.object(e.sequence_model, '_prepare_fixed_sequence', wraps=e.sequence_model._prepare_fixed_sequence) as prepare:
        out = e.produce(ProductionRequest('continue', note_count=1), incoming,
                        handoff_viewpoint=list(e.get_viewpoint(notes[1])))
    assert pitches(out) == [64]
    assert prepare.call_args.kwargs['prefix'] == [e.get_viewpoint(notes[0]), e.get_viewpoint(notes[1])]
    assert [vars(n) for n in incoming] == saved
    for bad in ([99, 1, False, False], e.get_end_vp(), {'bad': 1}):
        assert_failure(e, e.produce(ProductionRequest('continue', note_count=1), incoming, handoff_viewpoint=bad), 'unusable_handoff')


def test_answer_return_is_a_final_pitch_condition_and_does_not_stop_early():
    notes = phrase([60, 62, 60, 64, 60])
    e = model(notes)
    out = e.produce(ProductionRequest('answer', note_count=4, return_to_opening=True), notes[:1])
    assert_success(out, 4)
    assert pitches(out)[-1] == 60 and 60 in pitches(out)[:-1]
    assert len(out.trace) == 5


def test_answer_return_uses_all_viewpoints_for_first_input_pitch():
    notes = material([60, 62, 60], durations=[1, 1, 2])
    e = model(notes)
    with patch.object(e, 'get_vp_for_pitch', side_effect=AssertionError('Do not pick an arbitrary bin')):
        out = e.produce(ProductionRequest('answer', note_count=2, return_to_opening=True), notes[:1])
    assert pitches(out) == [62, 60]
    assert out.notes[-1].duration == 2


def test_first_pitch_return_preserves_opening_chord_input_order():
    notes = material([64, 60, 62, 64], starts=[0, 0, 1, 2])
    e = model(notes)
    out = e.produce(ProductionRequest('answer', note_count=2, return_to_opening=True), notes[:2])
    assert_success(out, 2)
    assert pitches(out) == [62, 64]


def test_range_selects_shortest_feasible_close_with_the_same_shared_policy():
    notes = phrase([60, 62, 64])
    e = model(notes)
    with patch.object(e, 'continue_until_end', side_effect=AssertionError('No policy switch')), \
         patch.object(e.sequence_model, '_prepare_fixed_sequence', wraps=e.sequence_model._prepare_fixed_sequence) as prepare:
        out = e.produce(ProductionRequest('answer', min_notes=1, max_notes=3), notes[:1])
    assert_success(out, 2)
    assert [call.args[0] for call in prepare.call_args_list] == [2, 3]
    assert out.details['requested']['note_count'] is None
    assert out.details['policy']['parameters']['mode'] == 'fixed'
    assert out.details['policy']['parameters']['escape_probability'] == .02
    assert all(step['policy'] == 'shared_fixed' for step in out.trace)
    assert out.details['attempts'] == 1


def test_new_realization_uses_join_occurrence_and_legacy_start_preference_survives():
    notes = material([60, 62, 60, 65], starts=[0, 2, 3, 4])
    e = model(notes)
    vp = e.get_viewpoint(notes[0])
    assert vp == e.get_viewpoint(notes[2])
    assert e.realize_vp_sequence([vp])[0].next_start_delta == 1
    connected = e.produce(ProductionRequest('continue', note_count=1), notes[1:2])
    assert pitches(connected) == [60]
    assert connected.notes[0].next_start_delta == 0
    assert e.realize_vp_sequence([vp], preceding_notes=notes[1:2])[0].next_start_delta == 0
    fresh = e.produce(ProductionRequest('generate', note_count=1))
    assert fresh.notes[0].next_start_delta == 1


def test_closed_response_uses_an_actual_ending_occurrence():
    notes = material([60, 62, 60], starts=[0, 2, 3])
    e = model(notes)
    out = e.produce(ProductionRequest('continue', note_count=1, close=True), notes[1:2])
    assert pitches(out) == [60]
    assert out.notes[-1].next_start_delta == 0
    assert out.trace[-1]['symbol'] == repr(e.get_end_vp())


def test_generate_defaults_to_twelve_and_requires_learned_beginning():
    e = model(phrase([60, 62, 60, 62, 60]))
    out = e.produce(ProductionRequest('generate'))
    assert_success(out, 12)
    assert out.notes[0].pitch == 60
    assert out.trace[0]['context'] == [repr(e.get_start_vp())]
    assert out.details['prefix_depth'] is None
    empty = Continuator2()
    assert_failure(empty, empty.produce(ProductionRequest('generate')), 'empty_memory')


@pytest.mark.parametrize('mode', ['continue', 'answer', 'vary', 'generate'])
def test_production_never_learns_or_mutates_source_even_with_learning_enabled(mode):
    source = phrase([60, 62, 64])
    alternate = phrase([60, 65, 64])
    e = model(source, alternate)
    e.set_forget(True)
    e.set_keep_last(1)
    saved, revision = state(e), e.sequence_model.revision
    source_state = deepcopy([vars(n) for n in source])
    request = ProductionRequest(mode, **({'note_count': 3} if mode != 'vary' else {}))
    e.produce(request, None if mode == 'generate' else source)
    assert state(e) == saved
    assert e.sequence_model.revision == revision
    assert [vars(n) for n in source] == source_state


@pytest.mark.parametrize('spec,notes,handoff', [
    (ProductionRequest('bad'), None, None),
    (ProductionRequest(['continue']), phrase([60]), None),
    (ProductionRequest('continue'), [Note(60, 80.5, 1)], None),
    (ProductionRequest('continue'), None, None),
    (ProductionRequest('answer'), [], None),
    (ProductionRequest('generate'), [], None),
    (ProductionRequest('generate'), None, [60, 1, False, False]),
    (ProductionRequest('continue', note_count=True), phrase([60]), None),
    (ProductionRequest('continue', note_count=0), phrase([60]), None),
    (ProductionRequest('answer', close=False), phrase([60]), None),
    (ProductionRequest('continue', min_notes=1), phrase([60]), None),
    (ProductionRequest('continue', min_notes=3, max_notes=1), phrase([60]), None),
    (ProductionRequest('continue', note_count=1, min_notes=1, max_notes=2), phrase([60]), None),
    (ProductionRequest('continue', min_notes=1, max_notes=2, close=False), phrase([60]), None),
    (ProductionRequest('generate', return_to_opening=True), None, None),
    (ProductionRequest('continue', preserve_anchor_timing=True), phrase([60]), None),
    (ProductionRequest('answer', anchor_groups=2), phrase([60]), None),
    (ProductionRequest('vary', note_count=3), phrase([60, 62, 64]), None),
    (ProductionRequest('vary', anchor_groups=3), phrase([60, 62, 64]), None),
    (ProductionRequest('vary'), phrase([60, 62, 64]), [60, 1, False, False]),
    (ProductionRequest('continue'), material([60, 62], starts=[1, 0]), None),
    (ProductionRequest('vary'), material([60, 62, 64], starts=[0, -.8e-9, -1.6e-9]), None),
    (ProductionRequest('continue'), [Note(60, 80, -1)], None),
    (ProductionRequest('continue'), [Note(60, 80, 1, float('nan'))], None),
])
def test_invalid_combinations_raise_and_clear_stale_trace(spec, notes, handoff):
    e = model(phrase([60, 62, 64]))
    e.sample_sequence(length=2)
    with pytest.raises(ValueError):
        e.produce(spec, notes, handoff_viewpoint=handoff)
    assert e.get_last_generation_trace() == []


def test_vary_mono_already_learned_source_changes_middle_and_reuses_retry_plan():
    source, alternate = phrase([60, 62, 64]), phrase([60, 65, 64])
    e = model(source, alternate)
    with patch.object(e.sequence_model, '_prepare_fixed_sequence', wraps=e.sequence_model._prepare_fixed_sequence) as prepare:
        out = e.produce(ProductionRequest('vary'), source)
    assert_success(out, 3)
    assert pitches(out) == [60, 65, 64]
    assert prepare.call_count == 1
    assert out.details['end_reason'] == 'template_boundary'
    assert out.details['prefix_depth'] is None


def test_vary_only_replay_exhaustion_is_not_a_proof_of_no_solution():
    source = phrase([60, 62, 64])
    e = model(source)
    out = e.produce(ProductionRequest('vary'), source)
    assert_failure(e, out, 'attempts_exhausted')
    assert out.details['attempts'] == out.details['rejected_copies'] == MAX_PRODUCTION_DRAWS
    assert out.details['last_rejection_reason'] == 'exact_replay'
    short = phrase([60, 62])
    assert_failure(e, e.produce(ProductionRequest('vary'), short), 'insufficient_interior')


def test_vary_pitch_anchors_do_not_require_learned_closure_unless_requested():
    template = phrase([60, 62, 64])
    learned = phrase([60, 65, 64, 67])
    e = model(learned)
    assert pitches(e.produce(ProductionRequest('vary'), template)) == [60, 65, 64]
    assert_failure(e, e.produce(ProductionRequest('vary', close=True), template), 'no_solution')


def test_chord_anchors_accept_key_permutations_and_keep_rolled_groups():
    source = material([60, 64, 62, 65, 69], starts=[0, 0, 1, 2, 2], durations=[.5]*5)
    alternate = material([64, 60, 67, 69, 65], starts=[0, 0, 1, 2, 2], durations=[.5]*5)
    e = model(alternate)
    out = e.produce(ProductionRequest('vary'), source)
    assert_success(out, 5)
    played = e.prepare_piano_output(out.notes)
    assert {n.pitch for n in played if n.start_time == 0} == {60, 64}
    assert {n.pitch for n in played if n.start_time == played[-1].start_time} == {65, 69}
    assert played[2].pitch == 67


def test_vary_can_invent_a_duplicate_key_chord_and_reports_actual_played_count():
    source = material([60, 62, 65, 67], starts=[0, 1, 1, 2], durations=[.5]*4)
    alternate = material([60, 64, 64, 67], starts=[0, 1, 1, 2], durations=[.5]*4)
    e = model(alternate)
    out = e.produce(ProductionRequest('vary'), source)
    assert_success(out, 4)
    assert pitches(out) == [60, 64, 64, 67]
    assert out.details['played_note_count'] == 3
    assert len(e.prepare_piano_output(out.notes)) == 3


def test_two_timed_anchor_groups_can_retime_within_the_same_viewpoint_bins():
    starts = [0, .75, 2, 3, 4.5]
    source = material([60, 62, 64, 67, 69], starts=starts, durations=[1.2, 1.4, .4, 1.3, 1.6])
    alternate = material([60, 62, 65, 67, 69], starts=starts, durations=[1.3, 1.5, .4, 1.4, 1.9])
    e = model(alternate)
    out = e.produce(ProductionRequest('vary', anchor_groups=2, preserve_anchor_timing=True), source)
    assert_success(out, 5)
    assert pitches(out) == [60, 62, 65, 67, 69]
    assert [n.start_time for n in out.notes] == pytest.approx(starts)
    assert [out.notes[i].duration for i in (0, 1, 3, 4)] == pytest.approx([1.2, 1.4, 1.3, 1.6])
    assert [list(e.get_viewpoint(n)) for n in out.notes] == [step['symbol'] for step in out.trace]


def test_repair_cannot_silently_change_a_hard_timed_anchor():
    source = material([60, 62, 60], starts=[0, 1, 2], durations=[4, .5, 1])
    alternate = material([60, 64, 60], starts=[0, 1, 2], durations=[4, .5, 1])
    e = model(alternate)
    out = e.produce(ProductionRequest('vary', preserve_anchor_timing=True), source)
    assert_failure(e, out, 'attempts_exhausted')
    assert out.details['last_rejection_reason'] == 'anchor_mismatch'
    untimed = e.produce(ProductionRequest('vary'), source)
    assert_success(untimed, 3)
    assert untimed.notes[-1].duration == 1
    assert e.prepare_piano_output(untimed.notes)[-1].duration == 2
    assert untimed.details['handoff_viewpoint'] == list(e.get_viewpoint(untimed.notes[-1]))
    assert untimed.details['handoff_viewpoint'][1] == 1


def test_zero_length_padding_alone_is_not_an_audible_variation():
    source = material([60, 62, 64], durations=[.5, 0, .5])
    padded = material([60, 62, 64], durations=[.5, 1/480, .5])
    e = model(padded)
    out = e.produce(ProductionRequest('vary'), source)
    assert_failure(e, out, 'attempts_exhausted')
    assert out.details['rejected_copies'] == MAX_PRODUCTION_DRAWS
    assert out.details['last_rejection_reason'] == 'inaudible_change'
    assert source[1].duration == 0


@pytest.mark.parametrize('augmentation_mode', ['explicit', 'virtual'])
def test_production_keeps_transposition_and_its_supported_policy(augmentation_mode):
    e = Continuator2(kmax=2, seed=7, transposition=True, augmentation_mode=augmentation_mode,
                     transposition_offsets=(0, 1))
    e.learn_phrase(phrase([60, 62, 64]), True)
    out = e.produce(ProductionRequest('generate', note_count=3, close=True))
    assert_success(out, 3)
    assert pitches(out) in ([60, 62, 64], [61, 63, 65])
    assert out.details['policy']['type'] == ('SingletonAvoidingBackoffPolicy' if augmentation_mode == 'virtual' else 'SharedBackoffPolicy')


def test_unsupported_virtual_policy_is_not_reported_as_musical_infeasibility():
    e = Continuator2(augmentation_mode='virtual', transposition=True, transposition_offsets=(0, 1),
                     policy=SharedBackoffPolicy('fixed', escape_probability=.02))
    e.learn_phrase(phrase([60, 62, 64]), False)
    with pytest.raises(ValueError, match='unsupported'):
        e.produce(ProductionRequest('generate', note_count=3))


def test_seeded_four_mode_results_and_retry_counts_are_reproducible():
    corpus = [phrase([60, 62, 64]), phrase([60, 65, 64])]
    a, b = model(*corpus), model(*corpus)
    for mode in ('continue', 'answer', 'vary', 'generate'):
        options = {} if mode == 'vary' else {'note_count': 3}
        r = ProductionRequest(mode, **options)
        x = a.produce(r, None if mode == 'generate' else corpus[0])
        y = b.produce(r, None if mode == 'generate' else corpus[0])
        assert [vars(n) for n in x.notes] == [vars(n) for n in y.notes]
        # Legacy traces serialize boundary objects with repr, including their
        # per-engine identity. Compare the same public fields with marker names.
        def stable_trace(trace, engine):
            value = json.dumps(trace)
            return value.replace(repr(engine.get_start_vp()), 'START').replace(repr(engine.get_end_vp()), 'END')
        assert stable_trace(x.trace, a) == stable_trace(y.trace, b)
        assert x.details == y.details


@pytest.mark.parametrize('mode', ['continue', 'answer', 'vary', 'generate'])
def test_four_modes_preserve_raw_novel_chords_restrikes_and_rolled_attacks(mode):
    from io import BytesIO
    import mido
    starts = [0, 1, 1, 1.0005, 2, 3]
    durations = [.5, 1, 2, .1, .1, .5]
    learned = material([60, 64, 64, 67, 64, 60], starts=starts, durations=durations)
    template = material([60, 62, 65, 67, 62, 60], starts=starts, durations=durations)
    e = model(learned)
    if mode == 'generate':
        request, incoming, count = ProductionRequest(mode, note_count=6, close=True), None, 6
    elif mode == 'vary':
        request, incoming, count = ProductionRequest(mode), template, 6
    else:
        request, incoming, count = ProductionRequest(mode, note_count=5), learned[:1], 5
    out = e.produce(request, incoming)
    assert_success(out, count)
    saved, trace = deepcopy([vars(n) for n in out.notes]), deepcopy(out.trace)
    played = e.prepare_piano_output(out.notes)
    assert len(played) == count - 1 == out.details['played_note_count']
    assert [vars(n) for n in e.prepare_piano_output(played)] == [vars(n) for n in played]
    assert [vars(n) for n in out.notes] == saved and out.trace == trace
    for t in {n.start_time for n in out.notes}:
        assert {n.pitch for n in out.notes if n.start_time <= t < n.get_end_time()} == {
            n.pitch for n in played if n.start_time <= t < n.get_end_time()}
    strikes = [n for n in played if n.pitch == 64]
    assert len(strikes) == 2
    assert strikes[-1].duration > out.notes[-2].duration
    assert any(n.pitch == 67 and 0 < n.start_time - strikes[0].start_time < .001 for n in played)
    buffer = BytesIO()
    e.create_mido_sequence(played).save(file=buffer)
    buffer.seek(0)
    down = set()
    for message in mido.MidiFile(file=buffer).tracks[0]:
        if message.type == 'note_on':
            assert message.note not in down
            down.add(message.note)
        elif message.type == 'note_off':
            assert message.note in down
            down.remove(message.note)
    assert not down


def test_handoff_uses_last_raw_symbol_when_its_duplicate_is_merged_earlier():
    learned = material([60, 64, 67, 64], starts=[0, 1, 1, 1], durations=[.5, 1, 1, 1])
    e = model(learned)
    out = e.produce(ProductionRequest('generate', note_count=4, close=True))
    assert_success(out, 4)
    played = e.prepare_piano_output(out.notes)
    assert played[-1].pitch == 67 and out.notes[-1].pitch == 64
    assert out.details['handoff_viewpoint'][0] == 64
    assert out.details['raw_note_count'] == 4 and out.details['played_note_count'] == 3
    assert out.details['handoff_time'] == out.notes[-1].start_time == 1
    assert out.trace[-1]['symbol'] == repr(e.get_end_vp())


def test_timed_chord_anchors_preserve_each_keys_duration_after_piano_preparation():
    starts = [0, 0, 1, 2, 2]
    source = material([60, 64, 62, 67, 71], starts=starts, durations=[1.2, .7, .25, .6, 1.3])
    learned = material([60, 64, 65, 67, 71], starts=starts, durations=[1.4, .8, .25, .8, 1.7])
    e = model(learned)
    out = e.produce(ProductionRequest('vary', preserve_anchor_timing=True), source)
    assert_success(out, 5)
    played = e.prepare_piano_output(out.notes)
    assert [n.pitch for n in played] == [60, 64, 65, 67, 71]
    assert [played[i].duration for i in (0, 1, 3, 4)] == pytest.approx([1.2, .7, .6, 1.3])


def test_timed_two_group_anchors_keep_close_rolled_attacks_separate():
    starts = [0, .0005, 1.2, 2, 2.0005]
    source = material([60, 64, 62, 67, 71], starts=starts, durations=[.1]*5)
    learned = material([60, 64, 65, 67, 71], starts=[0, .0008, 1.2, 2, 2.0008], durations=[.1]*5)
    e = model(learned)
    out = e.produce(ProductionRequest('vary', anchor_groups=2, preserve_anchor_timing=True), source)
    assert_success(out, 5)
    played = e.prepare_piano_output(out.notes)
    assert len(played) == 5
    assert played[1].start_time - played[0].start_time == pytest.approx(.0005)
    assert played[-1].start_time - played[-2].start_time == pytest.approx(.0005)


def test_tiny_middle_timing_noise_and_simultaneous_key_order_are_not_variation():
    source = material([60, 62, 65, 67], starts=[0, 1, 1, 2], durations=[.5]*4)
    noisy = material([60, 65, 62, 67], starts=[0, 1, 1 + .5e-6, 2], durations=[.5]*4)
    e = model(noisy)
    out = e.produce(ProductionRequest('vary'), source)
    assert_failure(e, out, 'attempts_exhausted')
    assert out.details['rejected_copies'] == MAX_PRODUCTION_DRAWS
    assert out.details['last_rejection_reason'] == 'exact_replay'


def test_learning_and_memory_removal_cannot_reuse_stale_production_plans():
    first, second = phrase([60, 62, 64]), phrase([60, 65, 67])
    e = model(first)
    assert pitches(e.produce(ProductionRequest('answer', note_count=2), first[:1])) == [62, 64]
    e.learn_phrase(second, False)
    assert e.get_last_generation_trace() == []
    out = e.produce(ProductionRequest('continue', note_count=1), second[1:2])
    assert pitches(out) == [67]
    e.clear_first_n_phrases(1)
    assert pitches(e.produce(ProductionRequest('answer', note_count=2), first[:1])) == [65, 67]
    e.clear_memory()
    assert_failure(e, e.produce(ProductionRequest('generate', note_count=2)), 'empty_memory')


def test_note_level_production_can_create_a_chord_never_seen_as_a_whole():
    first = material([70, 60, 62, 65, 72], starts=[0, 1, 1, 1, 2], durations=[.5]*5)
    second = material([70, 64, 62, 60, 67, 72], starts=[0, 1, 1, 1, 1, 2], durations=[.5]*6)
    e = Continuator2(kmax=1, seed=7)
    e.learn_phrase(first, False)
    e.learn_phrase(second, False)
    out = e.produce(ProductionRequest('vary'), second)
    assert_success(out, 6)
    assert pitches(out) == [70, 60, 62, 60, 67, 72]
    played = e.prepare_piano_output(out.notes)
    keys = {n.pitch for n in played if n.start_time == 1}
    assert keys == {60, 62, 67}
    assert keys not in [{n.pitch for n in source if n.start_time == 1} for source in (first, second)]
    assert out.details['played_note_count'] == 5

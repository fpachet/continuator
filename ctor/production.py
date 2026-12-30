"""Musical intent planning over the maintained symbolic engine and MIDI realizer.

No learning, BP or sampling policy is implemented here. Request-local backends
are prepared by SequenceModel and may be reused for at most 32 conditional draws.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
from math import isfinite
from typing import Any, Literal

import numpy as np
from vo_regular_bp import ConstraintSet, DFA, SharedBackoffPolicy, VirtualAugmentedOrderStackModel

from midi_stuff.mini_muse import Note

MAX_PRODUCTION_DRAWS = 32
ONSET_EPSILON = 1e-9
TIMING_EPSILON = 1e-6


@dataclass(frozen=True)
class ProductionRequest:
    mode: Literal["continue", "answer", "vary", "generate"]
    note_count: int | None = None
    min_notes: int | None = None
    max_notes: int | None = None
    close: bool | None = None
    return_to_opening: bool = False
    anchor_groups: int = 1
    preserve_anchor_timing: bool = False


@dataclass
class ProductionResult:
    notes: list[Note]
    trace: list[dict[str, Any]]
    details: dict[str, Any]


@dataclass(frozen=True)
class _Group:
    indices: tuple[int, ...]
    notes: tuple[Note, ...]

    @property
    def onset(self):
        return self.notes[0].start_time

    @property
    def pitches(self):
        return frozenset(n.pitch for n in self.notes)


def _groups(notes, *, epsilon=ONSET_EPSILON):
    groups = []
    for i, note in enumerate(notes):
        if not groups or note.start_time > notes[groups[-1][0]].start_time + epsilon:
            groups.append([])
        groups[-1].append(i)
    return [_Group(tuple(indices), tuple(notes[i] for i in indices)) for indices in groups]


def _valid_notes(notes):
    onset = None
    try:
        for note in notes:
            if not (isinstance(note, Note) and isinstance(note.pitch, int)
                    and not isinstance(note.pitch, bool) and 0 <= note.pitch <= 127
                    and isinstance(note.velocity, int) and not isinstance(note.velocity, bool)
                    and 0 < note.velocity <= 127 and isfinite(note.start_time)
                    and isfinite(note.duration) and isfinite(note.get_end_time()) and note.duration >= 0):
                return False
            # Match piano grouping: roundoff is relative to the attack leader,
            # not a chain of almost-equal notes that can drift backwards.
            if onset is not None and note.start_time < onset - ONSET_EPSILON:
                return False
            if onset is None or note.start_time > onset + ONSET_EPSILON:
                onset = note.start_time
        return True
    except (TypeError, ValueError, OverflowError):
        return False


def _resolve(request, input_phrase, handoff):
    if (not isinstance(request, ProductionRequest) or not isinstance(request.mode, str)
            or request.mode not in {"continue", "answer", "vary", "generate"}):
        raise ValueError("request must be a ProductionRequest with a valid mode")
    for name in ("return_to_opening", "preserve_anchor_timing"):
        if not isinstance(getattr(request, name), bool):
            raise ValueError(f"{name} must be a boolean")
    if request.close is not None and not isinstance(request.close, bool):
        raise ValueError("close must be a boolean or None")
    if type(request.anchor_groups) is not int or request.anchor_groups not in (1, 2):
        raise ValueError("anchor_groups must be 1 or 2")
    if request.mode == "generate":
        if input_phrase is not None or handoff is not None:
            raise ValueError("Generate takes neither input nor a handoff")
        notes = []
    else:
        if input_phrase is None:
            raise ValueError("This mode requires a nonempty onset-ordered input phrase")
        try:
            notes = list(input_phrase)
        except TypeError as exc:
            raise ValueError("input_phrase must be an iterable of MIDI Notes") from exc
        if not notes or not _valid_notes(notes):
            raise ValueError("Expected nonempty, finite, onset-ordered MIDI Notes with nonnegative durations")
        notes = [n.copy() for n in notes]
    if handoff is not None and request.mode not in ("continue", "answer"):
        raise ValueError("Only Continue and Answer accept a handoff")
    if request.return_to_opening and request.mode != "answer":
        raise ValueError("return_to_opening belongs only to Answer")
    if request.mode != "vary" and (request.anchor_groups != 1 or request.preserve_anchor_timing):
        raise ValueError("Anchor options belong only to Vary")
    for name in ("note_count", "min_notes", "max_notes"):
        value = getattr(request, name)
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    ranged = request.min_notes is not None or request.max_notes is not None
    if ranged and (request.min_notes is None or request.max_notes is None
                   or request.note_count is not None or request.min_notes > request.max_notes):
        raise ValueError("Use an exact count or both inclusive ordered bounds")
    if request.mode == "vary" and (request.note_count is not None or ranged):
        raise ValueError("Vary takes its length from the template")
    if request.mode == "answer" and request.close is False:
        raise ValueError("Answer requires a learned close")
    if ranged and request.close is False:
        raise ValueError("A range requires a learned close")
    close = (ranged or request.mode == "answer") if request.close is None else request.close
    default_count = 12 if request.mode == "generate" else len(notes)
    lengths = (range(request.min_notes, request.max_notes + 1) if ranged else
               (request.note_count or default_count,))
    return notes, lengths, bool(close)


def _clear_generation(engine):
    engine.sequence_model._reset_generation()
    engine._last_generation_trace = []
    engine._last_generation_diagnostics = {}


def _json_value(value):
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if isfinite(value) else str(value)
    if is_dataclass(value):
        return {f.name: _json_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    return {"type": type(value).__name__}


def _policy_details(policy):
    return {"type": type(policy).__name__,
            "parameters": _json_value(policy) if is_dataclass(policy) else {},
            "name": _json_value(getattr(policy, "policy_name", type(policy).__name__))}


def _same_middle(left, right, anchors):
    def events(notes):
        origin = notes[0].start_time
        result = []
        middle = [n for group in _groups(notes)[anchors:-anchors] for n in group.notes]
        # Comparison tolerance does not quantize playback or redefine anchors.
        for group in _groups(middle, epsilon=TIMING_EPSILON):
            for pitch in sorted(group.pitches):
                # Duplicate strikes and velocity changes do not invent content.
                end = max(n.get_end_time() for n in group.notes if n.pitch == pitch)
                result.append((pitch, group.onset - origin, end - group.onset))
        return sorted(result)
    a, b = events(left), events(right)
    return len(a) == len(b) and all(x[0] == y[0] and abs(x[1] - y[1]) <= TIMING_EPSILON
                                  and abs(x[2] - y[2]) <= TIMING_EPSILON for x, y in zip(a, b))


def _anchors_match(template, played, anchors, timed):
    source, output = _groups(template), _groups(played)
    if len(output) < 2 * anchors + 1:
        return False
    for a, b in ((source[:anchors], output[:anchors]), (source[-anchors:], output[-anchors:])):
        for original, candidate in zip(a, b):
            if original.pitches != candidate.pitches:
                return False
            if timed:
                if abs((original.onset - a[0].onset) - (candidate.onset - b[0].onset)) > TIMING_EPSILON:
                    return False
                for pitch in original.pitches:
                    expected = max(n.get_end_time() - original.onset for n in original.notes if n.pitch == pitch)
                    actual = max(n.get_end_time() - candidate.onset for n in candidate.notes if n.pitch == pitch)
                    if abs(expected - actual) > TIMING_EPSILON:
                        return False
    return True


class _Production:
    def __init__(self, engine, request, input_phrase, handoff):
        self.engine = engine
        self.core = engine.sequence_model
        _clear_generation(engine)
        self.notes, self.lengths, self.close = _resolve(request, input_phrase, handoff)
        self.request = request
        self.prefix = [engine.get_viewpoint(n) for n in self.notes]
        self.handoff = handoff
        self.anchor_at = {}
        self.details = dict(mode=request.mode, requested=asdict(request), applied=None,
                            prefix_depth=None, policy=_policy_details(engine.policy), end_reason=None,
                            attempts=0, rejected_copies=0, failure_reason=None, last_rejection_reason=None,
                            raw_note_count=0, played_note_count=0, handoff_viewpoint=None, handoff_time=None)

    def failure(self, reason):
        _clear_generation(self.engine)
        self.details["failure_reason"] = reason
        return ProductionResult([], [], self.details)

    def pitch_values(self, pitches, group=None):
        values = {vp for vp in self.engine.realization_store.viewpoints_realizations
                  if vp[0] in pitches}
        if group is not None and self.request.preserve_anchor_timing:
            values = {vp for vp in values if any(n.pitch == vp[0] and int(n.duration) == vp[1]
                                               for n in group.notes)}
        return frozenset(values)

    def constraints(self, count):
        masks = {count: frozenset((self.engine.get_end_vp(),))} if self.close else {}
        if self.request.return_to_opening:
            masks[count - 1] = self.pitch_values({self.notes[0].pitch})
        acceptors = ()
        if self.request.mode == "vary":
            groups = _groups(self.notes)
            k = self.request.anchor_groups
            for group in groups[:k] + groups[-k:]:
                for position in group.indices:
                    self.anchor_at[position] = group
                    masks[position] = self.pitch_values(group.pitches, group)
            if any(len(g.pitches) > 1 for g in groups[:k] + groups[-k:]):
                # Domain-specific chord membership, expressed with the external
                # DFA API. The solver still builds and solves the product.
                anchor_keys = {i: (g.indices[-1], g.pitches) for i, g in self.anchor_at.items()}
                start, end = self.engine.get_start_vp(), self.engine.get_end_vp()
                closed = self.close
                horizon = count + int(closed)

                def step(state, symbol):
                    position, seen = state
                    if position >= count:
                        return (position + 1, frozenset()) if closed and symbol is end else None
                    if symbol is start or symbol is end:
                        return None
                    group = anchor_keys.get(position)
                    if group is None:
                        return position + 1, frozenset()
                    last_position, pitches = group
                    if symbol[0] not in pitches:
                        return None
                    seen = seen | {symbol[0]}
                    if position == last_position:
                        return (position + 1, frozenset()) if seen == pitches else None
                    return position + 1, seen
                acceptors = (DFA(start_state=(0, frozenset()), transition_func=step,
                                 accept_func=lambda q: q[0] == horizon,
                                 name="production_anchor_keys"),)
        return ConstraintSet(positional=masks, regular_acceptors=acceptors)

    def _retime_anchors(self, raw, symbols):
        result = [n.copy() for n in raw]
        groups = _groups(self.notes)
        closing = groups[-self.request.anchor_groups].indices[0]
        closing_origin = raw[closing].start_time
        for i, group in self.anchor_at.items():
            note = result[i]
            durations = [n.duration for n in group.notes if n.pitch == note.pitch
                         and int(n.duration) == symbols[i][1]]
            if not durations:
                return None
            note.duration = max(durations)
            origin = self.notes[0].start_time if i < closing else self.notes[closing].start_time
            note.start_time = group.onset - origin + (0 if i < closing else closing_origin)
        if not _valid_notes(result):
            return None
        # Keep the first source-context flag and final future-handoff delta;
        # update actual neighbouring relationships affected by retiming.
        for i, note in enumerate(result):
            if i:
                note.overlaps_left_flag = note.start_time < result[i - 1].get_end_time()
            if i + 1 < len(result):
                note.next_start_delta = result[i + 1].start_time - note.get_end_time()
        if any(self.engine.get_viewpoint(n) != vp for n, vp in zip(result, symbols)):
            return None
        return result

    def realize(self, symbols):
        e = self.engine
        viewpoints = symbols[:-1] if self.close else symbols
        domains = e._realization_domains(viewpoints, force_ending_realization=self.close,
                                         prefer_start=False, strict_ending=True)
        if self.request.mode == "generate":
            domains[0] = [a for a in domains[0] if e.is_starting_address(a)]
        if any(not domain for domain in domains):
            return None
        initial = terminal = transition_filter = None
        if self.request.mode in ("continue", "answer"):
            initial = e._preceding_realization_costs(domains[0], self.notes, viewpoint=self.prefix[-1])
        elif self.request.mode == "vary":
            initial = np.array([0 if e.is_starting_address(a) else 100 for a in domains[0]])
            terminal = np.array([0 if e.is_ending_address(a) else 100 for a in domains[-1]])
            if not self.request.preserve_anchor_timing:
                def transition_filter(position, left, right):
                    delta = left["delta"][:, None]
                    a, b = self.anchor_at.get(position), self.anchor_at.get(position + 1)
                    if a is not None and b is a:
                        allowed = np.abs(delta) <= ONSET_EPSILON
                    elif a is not None or b is not None:
                        allowed = delta > ONSET_EPSILON
                    else:
                        allowed = np.ones_like(delta, dtype=bool)
                    return np.broadcast_to(allowed, (len(left["index"]), len(right["index"])))
        addresses = e._best_realization_address_sequence(domains, initial_costs=initial,
                                                        terminal_costs=terminal, transition_filter=transition_filter)
        if not addresses or (self.close and not e.is_ending_address(addresses[-1])):
            return None
        raw = e.set_timing(addresses)
        if self.request.mode == "vary" and self.request.preserve_anchor_timing:
            raw = self._retime_anchors(raw, viewpoints)
        return raw if raw is not None and _valid_notes(raw) else None

    def run(self):
        e, r = self.engine, self.request
        if self.handoff is not None:
            try:
                value = tuple(self.handoff) if isinstance(self.handoff, list) else self.handoff
                known = value in e.realization_store.viewpoints_realizations
            except TypeError:
                known = False
            if not known:
                return self.failure("unusable_handoff")
            self.prefix[-1] = value
        if not e.realization_store.input_sequences:
            return self.failure("empty_memory")
        if r.mode in ("continue", "answer") and self.prefix[-1] not in e.realization_store.viewpoints_realizations:
            return self.failure("unusable_prefix")
        if r.mode == "vary" and len(_groups(self.notes)) < 2 * r.anchor_groups + 1:
            return self.failure("insufficient_interior")
        if isinstance(e.policy, SharedBackoffPolicy) and isinstance(e.order_model, VirtualAugmentedOrderStackModel):
            raise ValueError("Shared backoff is unsupported for virtual source graphs")
        self.core.policy = e.policy
        context = self.prefix if r.mode in ("continue", "answer") else ([e.get_start_vp()] if r.mode == "generate" else None)
        template_preview = e.prepare_piano_output(self.notes) if r.mode == "vary" else None
        for count in self.lengths:
            spec = self.constraints(count)
            backend = self.core._prepare_fixed_sequence(count + int(self.close), prefix=context, spec=spec)
            if not any(isfinite(log_mass) for _, log_mass in backend.result.start_log_order_masses()):
                continue
            while self.details["attempts"] < MAX_PRODUCTION_DRAWS:
                self.core._reset_generation()
                self.details["attempts"] += 1
                symbols = self.core._sample(backend)
                trace = e.get_last_generation_trace()
                if r.mode in ("continue", "answer"):
                    first = self.core.last_trace[0]
                    if not first.order or tuple(first.context) != tuple(self.prefix[-first.order:]):
                        return self.failure("unusable_prefix")
                raw = self.realize(symbols)
                if raw is None:
                    self.details["last_rejection_reason"] = "anchor_mismatch" if r.mode == "vary" else "invalid_realization"
                    continue
                preview = e.prepare_piano_output(raw)
                if r.mode == "vary":
                    if not _anchors_match(self.notes, preview, r.anchor_groups, r.preserve_anchor_timing):
                        self.details["last_rejection_reason"] = "anchor_mismatch"
                        continue
                    if _same_middle(self.notes, raw, r.anchor_groups):
                        self.details["rejected_copies"] += 1
                        self.details["last_rejection_reason"] = "exact_replay"
                        continue
                    if _same_middle(template_preview, preview, r.anchor_groups):
                        self.details["rejected_copies"] += 1
                        self.details["last_rejection_reason"] = "inaudible_change"
                        continue
                self.details.update(
                    applied=dict(note_count=len(raw), close=self.close,
                                 return_to_opening=r.return_to_opening, anchor_groups=r.anchor_groups if r.mode == "vary" else None,
                                 preserve_anchor_timing=r.preserve_anchor_timing if r.mode == "vary" else None),
                    prefix_depth=self.core.last_trace[0].order if r.mode in ("continue", "answer") else None,
                    end_reason="learned_end" if self.close else "template_boundary" if r.mode == "vary" else "length",
                    raw_note_count=len(raw), played_note_count=len(preview),
                    handoff_viewpoint=list(e.get_viewpoint(raw[-1])),
                    handoff_time=raw[-1].start_time - raw[0].start_time)
                return ProductionResult(raw, trace, self.details)
            return self.failure("attempts_exhausted")
        return self.failure("no_solution")


def produce(engine, request, input_phrase=None, *, handoff_viewpoint=None):
    """Plan, condition and realize a response; never learn from it or its input."""
    return _Production(engine, request, input_phrase, handoff_viewpoint).run()


__all__ = ["ProductionRequest", "ProductionResult"]

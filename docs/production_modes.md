# Musical production modes

The MIDI facade exposes four musical intents over the existing learned memory.
Production never learns. The caller may learn once before producing a response,
or condition on an input without learning it. Existing sampling and realization
APIs retain their defaults. The backend pin and external/frontend sources are
unchanged by this feature.

```python
from ctor.continuator import Continuator2
from ctor.production import ProductionRequest, ProductionResult

result = engine.produce(request, input_phrase=None, handoff_viewpoint=None)
```

`input_phrase` contains parsed `midi_stuff.mini_muse.Note` objects in finite,
nondecreasing onset order. The implementation copies them. Negative durations,
invalid MIDI pitches/velocities and malformed request combinations raise
ValueError. MIDI parsing itself is unchanged.

## Requests

`ProductionRequest` is a frozen dataclass. `mode` is required; all other defaults
are shown here:

```python
ProductionRequest(
    mode,                       # "continue", "answer", "vary", "generate"
    note_count=None,
    min_notes=None,
    max_notes=None,
    close=None,
    return_to_opening=False,
    anchor_groups=1,
    preserve_anchor_timing=False,
)
```

| Mode | Input and output | Default length | Learned close |
| --- | --- | --- | --- |
| Continue | A nonempty played prefix; output is its extension only. | Input note count | Optional, off by default |
| Answer | A nonempty played prefix; output is an extension reaching an observed ending. | Input note count | Required |
| Vary | A nonempty template; output is a complete new phrase preserving boundary attack groups and changing its middle. | Template count; explicit counts are invalid | Optional, off by default |
| Generate | No input or handoff; output begins at a learned START. | 12 | Optional, off by default |

Counts are positive integers excluding markers and refer to raw generated notes,
before piano duplicate merging. Specify either `note_count` or both inclusive
`min_notes` and `max_notes`. A range implies learned closure and rejects
`close=False`. Answer also rejects `close=False`. Continue with `close=True` and
Answer without return-to-opening intentionally have the same generation contract.

Vary alone accepts `anchor_groups=2` and `preserve_anchor_timing=True`. One is the
default number of opening/closing groups per side. Vary requires at least one
free interior attack group. Its requested opening/closing pitches are hard
anchors regardless of `close`; learned END is an additional condition when asked.
`preserve_anchor_timing` is the new name; no `preserve_rhythm` alias is provided.

`return_to_opening=True` belongs only to Answer. Its final pitch must equal the
first input pitch, with supplied order breaking simultaneous-note ties. An
earlier occurrence of that pitch does not terminate generation. Inference uses
all learned viewpoints for that pitch, not one randomly selected duration bin.

## Examples

These runnable examples require no ports or audio playback:

```bash
python -m examples.production_modes
```

With a learned `engine` and nonempty onset-ordered `played` phrase:

```python
extension = engine.produce(ProductionRequest("continue", note_count=8), played)
answer = engine.produce(
    ProductionRequest("answer", note_count=8, return_to_opening=True), played)
variation = engine.produce(ProductionRequest("vary"), played)
fresh = engine.produce(ProductionRequest("generate", note_count=12, close=True))

bounded = engine.produce(
    ProductionRequest("answer", min_notes=2, max_notes=16), played)
```

A learned close adds one END symbol after the requested sounding notes. END is
retained during realization to select an actual ending occurrence, then omitted
from returned Notes. It denotes an observed phrase boundary, not a tonal cadence.

Ranged production prepares exact horizons in ascending order under the same
configured policy, returning the first accepted length. It does not call the
legacy first-hit APIs, which have different backoff semantics. This is a bounded
shortest-first search, not uniform length selection or a first-hit mass mixture.
The global 32-draw budget can be exhausted at an earlier length; failure then
reports exhaustion rather than asserting that no later solution exists.

Fixed shared backoff with 2% escape remains the ordinary engine default. Virtual
augmentation keeps its supported independent policy. Unsupported explicit virtual
shared configurations raise ValueError. Selected orders, skipped singletons and
multi-successor escapes remain in the accepted trace. The escape setting is a
prior; conditioning can make actual escapes much more frequent.

## Raw results, piano playback and continuation

`ProductionResult` has `notes`, `trace` and `details`. Notes are the raw realization
in onset order; trace uses the existing public dictionary format and may include
END. The production request and any retries never change learned phrases.

```python
if result.details["failure_reason"] is None:
    # Save these raw objects/metadata for subsequent continuation.
    raw_prefix = result.notes
    handoff = result.details["handoff_viewpoint"]

    # One prepared copy supplies sound, displayed notes and MIDI export.
    played_output = engine.prepare_piano_output(result.notes)
    midi = engine.create_mido_sequence(played_output)

    next_result = engine.produce(
        ProductionRequest("continue", note_count=8),
        raw_prefix,
        handoff_viewpoint=handoff,
    )
```

Handoff replaces only the final prefix viewpoint, retaining the rest. A handoff
without input is invalid. The first actual emitted context must be a suffix of
the input; a shorter selected order is normal backoff. No new START is inserted
into a connected reply. Realization considers preceding source occurrences and
held input notes instead of unconditionally preferring a phrase-start occurrence.
Legacy `realize_vp_sequence(viewpoints)` still prefers starts; optional
`preceding_notes=` requests connected realization.

`prepare_piano_output` returns copies, merges simultaneous duplicate keys with
strongest velocity/latest release and resolves held-key restrikes. It is
idempotent. Generated Gradio playback uses it; generic parsing/export and source
playback do not invoke repair. Piano repair never updates the model or trace.

Absolute MIDI timestamps are rounded once at 480 PPQ before deriving deltas.
This prevents cumulative drift; a sub-tick retrigger gap can still collapse to
one timestamp. Stable chronological ordering preserves old-off/new-on order.
This does not guarantee that another MIDI player can audibly distinguish
sub-tick attacks. Holds across replies, pedal and multiple instruments are outside
the one-phrase piano contract.

## Vary and hard timing

Notes remain separate Markov symbols; there are no whole-chord tokens or inferred
meter. Anchors use all compatible pitch viewpoints. For multi-key boundary groups,
a domain acceptor built with the external DFA API requires every key in the group
while permitting key-order permutations. All automaton compilation, BP and policy
sampling remain in `vo_regular_bp`.

The MIDI realization optimizer chooses source occurrences with compatible anchor
onsets. Untimed anchors preserve whole attack groups. Timed anchors preserve the
per-key hold and within-side onset offsets, allowing exact timing adjustment only
when duration bins and overlap categories remain those of the accepted trace.
Incompatible timing is rejected, not silently approximated. Learned starts/endings
are preferred when compatible; Vary does not force an unrelated learned opening.

A disposable piano preview validates audible groups and hard anchor timing.
If repair shortens or extends a required anchor, that candidate is rejected.
Novelty requires both a genuine raw-middle change and a change after equivalent
piano normalization of source/candidate. Velocity changes, key permutations,
duplicate merging, inherited holds and zero-length padding alone are insufficient.
The source preview is never learned or used in place of original source playback.

Attack groups use a 1e-9 internal-beat roundoff tolerance. Timing comparison uses
1e-6 beat; it does not quantize returned notes. Global time-origin shifts are
ignored; pitch transposition of the middle is a genuine pitch change. Raw and
prepared note counts can differ after duplicate merging.

## Metadata and failures

| Details field | Meaning |
| --- | --- |
| `mode`, `requested` | Mode and original dataclass values, including unresolved defaults |
| `applied` | Resolved successful count, closure and anchor options; null on failure |
| `policy` | Effective policy type/name and JSON-safe parameters |
| `prefix_depth` | Selected first-emission order for Continue/Answer; otherwise null |
| `end_reason` | `length`, `learned_end` or `template_boundary`; null on failure |
| `attempts` | Backend draws used, including rejected candidates |
| `rejected_copies` | Replay or inaudible-middle rejections |
| `last_rejection_reason` | Last rejection code, or null |
| `failure_reason` | Null on success; stable failure code otherwise |
| `raw_note_count`, `played_note_count` | Raw and preview counts; both zero on failure |
| `handoff_viewpoint` | JSON-safe final raw musical viewpoint, never END |
| `handoff_time` | Its raw onset relative to the raw phrase's first onset, in internal beats |

Handoff metadata is null on failure. It refers to the raw final musical event,
even if that event merges into an earlier played note. It is not the final audible
release or wall-clock time. Raw durations and overlap categories remain available
on `result.notes`. Legacy boundary trace strings retain their existing repr format;
consumers should use handoff metadata rather than parse END from trace strings.

A valid but infeasible request returns empty notes and trace. Failure codes are
`empty_memory`, `unusable_prefix`, `unusable_handoff`, `insufficient_interior`,
`no_solution`, or `attempts_exhausted`. `no_solution` uses the backend's log-mass
feasibility evidence, including underflow-safe support. A failed realization or
repeated replay does not prove infeasibility.

Production makes at most **32 draws**. Infeasible preparations do not count as
draws. Prepared inference is reused within a request, including regular anchor
requests that bypass the cross-request cache. Rejected draws consume seeded RNG
state. All stale traces and handoffs are cleared on failure; programming errors
are not converted into musical failures.

```python
# Empty memory is a valid request with a structured failure.
empty = Continuator2().produce(ProductionRequest("generate"))
assert empty.notes == empty.trace == []
assert empty.details["failure_reason"] == "empty_memory"

# Contradictory requests raise ValueError instead.
try:
    engine.produce(ProductionRequest("answer", close=False), played)
except ValueError:
    pass
```

## Validation and frontend handoff

The feature builds on piano commit `11040d9`; it is not installed into the
frontend. The frontend/backend dependency pin is unchanged.
The 144-test local suite and 500-request production workload pass. The
implementation hash and local measurements are recorded in
[the production audit](../benchmarks/results/production_modes.json).

```bash
python -m pytest -q
python -m benchmarks.engine_audit --samples 100 --repeats 5 --long-until --output /tmp/continuator-audit.json
python -m benchmarks.production_audit --samples 100 --output /tmp/production-audit.json
python -m examples.production_modes
```

The production workload compares one raw constrained draw with full mode
validation/retries, including realization and piano preview. It records latency,
failures and rejection counts; raw Vary replays are counted as failures. Replay-only
Vary separately demonstrates bounded exhaustion. These are local synthetic
measurements, not claims about MIDI hardware or hosted latency.

Frontend implementation checklist:

1. Pin the backend to the tested four-mode commit, including its piano prerequisite.
   Keep the solver dependency at the revision declared by the backend package.
2. Map HTTP/UI fields to `ProductionRequest` using the defaults and valid
   combinations above. Continue/Answer return an extension; Vary/Generate return
   a whole phrase. Keep learning as an explicit, separate caller decision.
3. Call `produce` in the session's existing engine lock. Preserve raw notes and
   `details["handoff_viewpoint"]` for subsequent connected generation. Do not
   reconstruct continuation context from repaired or serialized playback notes.
4. Prepare one piano copy of successful generated output for display, playback
   and export. Preserve original source playback. Keep raw and played counts
   distinct in the response.
5. Translate `ValueError` to an invalid-request response and expose structured
   `failure_reason` values to the user. Remove legacy fallbacks that silently
   relax closure, anchors or an unknown handoff. A shorter supported context is
   normal model backoff and remains visible in `prefix_depth`.
6. Convert timing units explicitly. Backend `handoff_time` is the final raw
   **onset** in internal beats relative to the phrase's first onset. The existing
   frontend `handoff_seconds` instead schedules the **next onset** in seconds;
   these are not interchangeable. Preserve raw duration and `next_start_delta`
   when calculating that scheduling point using the frontend's beat/second
   convention. Keep handoff scheduling separate from the last audible release.
7. Add adapter/HTTP/UI tests for all four modes, validation/failures, learning
   exactly once, raw handoff across replies and shared piano output. The backend
   tests and runnable examples provide fixtures and expected semantics.

No frontend or solver changes are part of this work.

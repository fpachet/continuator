"""Compare raw constrained calls and musical production; no timing thresholds.

python -m benchmarks.production_audit --samples 100 --output /tmp/production-audit.json
The raw baseline makes one constrained draw; Vary's baseline can therefore fail
its musical novelty check. Production may reject and resample within its budget.
Timings include MIDI realization and piano preview but not learning or playback.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import time

import vo_regular_bp
from vo_regular_bp import ConstraintSet

from ctor.production import ProductionRequest
from examples.production_modes import learned_engine, make_phrase, scenarios


def implementation_hash():
    digest = hashlib.sha256()
    for path in sorted(Path('ctor').rglob('*.py')):
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def raw_request(engine, request, source):
    count = request.note_count or len(source)
    close = request.mode in ('answer', 'generate')
    masks = {count: {engine.get_end_vp()}} if close else {}
    values = engine.realization_store.viewpoints_realizations
    if request.mode == 'vary':
        for position, pitch in ((0, source[0].pitch), (count - 1, source[-1].pitch)):
            masks[position] = {vp for vp in values if vp[0] == pitch}
    if request.return_to_opening:
        masks[count - 1] = {vp for vp in values if vp[0] == source[0].pitch}
    symbols = engine.sample_sequence(
        prefix=source if request.mode in ('continue', 'answer') else None,
        start_vp=engine.get_start_vp() if request.mode == 'generate' else None,
        length=count + int(close), constraints=ConstraintSet(positional=masks))
    if symbols is None:
        return [], None
    notes = engine.realize_vp_sequence(symbols, preceding_notes=source if request.mode in ('continue', 'answer') else None)
    engine.prepare_piano_output(notes)
    return notes, engine.get_last_generation_trace()


def validate(request, source, notes, trace):
    if not notes:
        return 'no_solution'
    count = request.note_count or len(source)
    assert len(notes) == count
    assert trace
    if request.mode == 'continue':
        assert trace[0]['effective_order'] >= 1
    if request.mode in ('answer', 'generate'):
        assert len(trace) == count + 1
    if request.return_to_opening:
        assert notes[-1].pitch == source[0].pitch
    if request.mode == 'vary':
        assert notes[0].pitch == source[0].pitch and notes[-1].pitch == source[-1].pitch
        if [n.pitch for n in notes[1:-1]] == [n.pitch for n in source[1:-1]]:
            return 'exact_replay'
    return None


def run(samples):
    rows = []
    def branching_engine():
        engine = learned_engine()
        engine.clear_memory()
        for pitches in ([60, 62, 64], [60, 65, 64]):
            engine.learn_phrase(make_phrase(pitches), False)
        return engine

    cases = [(r.mode, r, source, learned_engine) for r, source in scenarios()]
    cases.append(('branching_middle', ProductionRequest('vary'), make_phrase([60, 62, 64]), branching_engine))
    for scenario, request, source, factory in cases:
        for method in ('raw_constrained', 'production'):
            engine = factory()
            before = len(engine.get_phrase_titles())
            timings, failures, attempts, rejected = [], Counter(), [], 0
            for _ in range(samples):
                start = time.perf_counter()
                if method == 'production':
                    result = engine.produce(request, source)
                    notes, trace = result.notes, result.trace
                    error = result.details['failure_reason']
                    attempts.append(result.details['attempts'])
                    rejected += result.details['rejected_copies']
                    if error is None:
                        assert validate(request, source, notes, trace) is None
                else:
                    notes, trace = raw_request(engine, request, source)
                    error = validate(request, source, notes, trace)
                    attempts.append(1)
                    rejected += int(error == 'exact_replay')
                timings.append(1000 * (time.perf_counter() - start))
                if error:
                    failures[error] += 1
            assert len(engine.get_phrase_titles()) == before
            rows.append(dict(scenario=scenario, mode=request.mode, method=method, requests=samples,
                             successes=samples - sum(failures.values()), failures=dict(failures),
                             first_ms=timings[0], median_ms=statistics.median(timings),
                             max_ms=max(timings), total_attempts=sum(attempts), rejected_copies=rejected))
    engine = learned_engine()
    engine.clear_memory()
    source = make_phrase([60, 62, 64])
    engine.learn_phrase(source, False)
    replay = engine.produce(ProductionRequest('vary'), source)
    assert replay.details['failure_reason'] == 'attempts_exhausted'
    dependency_root = Path(vo_regular_bp.__file__).resolve().parent.parent
    revision = subprocess.run(['git', '-C', str(dependency_root), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True)
    base_revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return dict(environment=dict(platform=platform.platform(), python=platform.python_version(),
                                 backend_commit=revision.stdout.strip() or None,
                                 base_commit=base_revision.stdout.strip() or None,
                                 implementation_sha256=implementation_hash()),
                comparison=rows, replay_only=replay.details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('samples must be positive')
    result = run(args.samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    if any(row['failures'] for row in result['comparison'] if row['method'] == 'production'):
        raise SystemExit('Production failures; inspect the JSON report')
    print('Four-mode workload passed; replay-only Vary correctly exhausted its bounded attempts.')


if __name__ == '__main__':
    main()

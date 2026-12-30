"""One-piano playback of an onset-ordered, fully realized answer."""

from math import isfinite, nextafter

from midi_stuff.mini_muse import Note


def _release_at(note: Note, end: float) -> None:
    note.duration = end - note.start_time
    if note.get_end_time() > end:
        note.duration = nextafter(note.duration, 0.0)


def piano_output(notes: list[Note]) -> list[Note]:
    """Copy the generated notes and resolve repeated keys for playback only.

    The newest strike takes over the outstanding hold. The gap before a
    retrigger is at most .004 beats (2 ms at 120 BPM), and cannot extend
    back to the previous distinct attack. No temporal clustering of chords.
    """
    result = []
    last = {}
    previous = onset = None
    for original in notes:
        note = original.copy()
        start = note.start_time
        if not (isfinite(start) and isfinite(note.get_end_time()) and note.duration >= 0):
            raise ValueError("Expected finite piano notes with nonnegative duration")
        if onset is None or start > onset + 1e-9:
            previous, onset = onset, start
        elif start < onset - 1e-9:
            raise ValueError("Piano output requires onset order")
        else:
            note.start_time = onset  # absorb roundoff from accumulated deltas
        old = last.get(note.pitch)
        if old is not None:
            if old.start_time == onset:
                old.velocity = max(old.velocity, note.velocity)
                old.duration = max(old.duration, note.duration)
                continue
            if old.get_end_time() > onset:
                release = old.get_end_time()
                _release_at(old, onset - min(.004, (onset - previous) / 2))
                if release > note.get_end_time():
                    _release_at(note, release)
        if note.duration == 0:
            # The web player sorts a zero-length note's off before its on.
            note.duration = 1 / 480
        last[note.pitch] = note
        result.append(note)
    return result

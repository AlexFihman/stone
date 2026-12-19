# astrolith_midi.py TABLE.bin DIM FEATURES.npz OUTDIR [piece numbers]: the Astrolith suite as
# multi-track MIDI (one file per piece, instrument names on the tracks, CC74 = filter sweeps
# from the flames data), plus General MIDI previews if libfluidsynth and a .sf2 are present.
#
# The material comes from the P-position table f(i, j) of the three-pile game:
#  lane(i, j)   = 1 if f(i, j) > j else 0        (row 0 is the Fibonacci word)
#  upper lane   = the j where f(i, j) > j; its gaps -> note lengths, its k steps -> melodic steps
#  diagonal     = f(i, i)                         (the Thread)
# Patterns repeat for a few bars and then slide one step along the row, so they evolve slowly.
# Harmony moves by the Fibonacci word of the row at bar level. Form, keys, phrasing and
# instruments are chosen per piece.
import sys, os, ctypes, struct, numpy as np

TAB, DIM = sys.argv[1], int(sys.argv[2])
F = np.fromfile(TAB, '<i4').reshape(DIM, DIM)
FEAT = dict(np.load(sys.argv[3])); OUT = sys.argv[4]; os.makedirs(OUT, exist_ok=True)
PPQ = 480; S16 = PPQ // 4

MODES = {'minor': [0, 2, 3, 5, 7, 8, 10], 'dorian': [0, 2, 3, 5, 7, 9, 10], 'lydian': [0, 2, 4, 6, 7, 9, 11],
         'mixolydian': [0, 2, 4, 5, 7, 9, 10], 'major': [0, 2, 4, 5, 7, 9, 11], 'phrygian': [0, 1, 3, 5, 7, 8, 10]}

def lane(i, j0, n):
    n = min(n, DIM - j0); return (F[i, j0:j0 + n] > np.arange(j0, j0 + n)).astype(int)
def upper(i, j0, n):
    n = min(n, DIM - j0); js = np.arange(j0, j0 + n); m = F[i, j0:j0 + n] > js; return js[m], F[i, j0:j0 + n][m]

# ----------------------------------------------------------------- MIDI writing
class Track:
    def __init__(s, name, ch, prog, vol=100, pan=64):
        s.name, s.ch, s.ev = name, ch, []
        if ch != 9: s.ev.append((0, 1, bytes([0xC0 | ch, prog])))
        s.ev += [(0, 1, bytes([0xB0 | ch, 7, vol])), (0, 1, bytes([0xB0 | ch, 10, pan]))]
    def note(s, t, d, m, v):
        m = int(m); v = int(np.clip(v, 1, 127))
        if not 0 <= m < 128 or d <= 0: return
        s.ev.append((int(t), 2, bytes([0x90 | s.ch, m, v]))); s.ev.append((int(t + d) - 1, 0, bytes([0x80 | s.ch, m, 0])))
    def cc(s, t, c, v): s.ev.append((int(t), 1, bytes([0xB0 | s.ch, c, int(np.clip(v, 0, 127))])))

def vlq(n):
    b = [n & 0x7F]; n >>= 7
    while n: b.append(0x80 | (n & 0x7F)); n >>= 7
    return bytes(reversed(b))

def write_midi(path, tempo_bpm, tracks, meters=(), title=''):
    def chunk(evs, name):
        evs = sorted(evs, key=lambda e: (e[0], e[1])); data = b'\x00\xff\x03' + vlq(len(name)) + name.encode(); last = 0
        for t, _, b in evs: data += vlq(max(0, t - last)) + b; last = max(last, t)
        data += b'\x00\xff\x2f\x00'; return b'MTrk' + struct.pack('>I', len(data)) + data
    us = int(60e6 / tempo_bpm)
    meta = [(0, 0, b'\xff\x51\x03' + us.to_bytes(3, 'big'))]
    for t, num, den in meters: meta.append((t, 0, b'\xff\x58\x04' + bytes([num, {4: 2, 8: 3}[den], 24, 8])))
    with open(path, 'wb') as f:
        f.write(b'MThd' + struct.pack('>IHHH', 6, 1, len(tracks) + 1, PPQ))
        f.write(chunk(meta, title))
        for tr in tracks: f.write(chunk(tr.ev, tr.name))

# ----------------------------------------------------------------- music helpers
class Key:
    def __init__(s, tonic, mode): s.t, s.m = tonic, MODES[mode]
    def note(s, d, octv=0): return s.t + 12 * (octv + d // 7) + s.m[d % 7]
    def chord(s, d, seventh=False): return [s.note(d + x) for x in ((0, 2, 4, 6) if seventh else (0, 2, 4))]
    def deg(s, m):                                    # nearest scale degree of a midi note
        best = min(range(-40, 60), key=lambda d: abs(s.note(d) - m)); return best

def curve(name, bars, piece):                          # flames data stretched over the piece, 0..1
    NF = len(FEAT['flick']); seg = FEAT[name][piece * NF // 8:(piece + 1) * NF // 8] if name != 'fill' else \
        np.log10(FEAT['band'].sum(1)[piece * NF // 8:(piece + 1) * NF // 8] + 1)
    k = 25; c = np.convolve(np.pad(seg, k, 'edge'), np.ones(2 * k + 1) / (2 * k + 1), 'valid')
    c = (c - c.min()) / (np.ptp(c) + 1e-9); return np.interp(np.linspace(0, 1, bars), np.linspace(0, 1, len(c)), c)

def form(plan, total_bars):
    """plan: list of (name, weight, layers); weights scaled so the sections fill total_bars (multiples of 4)."""
    w = np.array([p[1] for p in plan], float); n = np.maximum(4, np.round(w / w.sum() * total_bars / 4) * 4).astype(int)
    out, b = [], 0
    for (name, _, layers), k in zip(plan, n): out.append((name, b, int(k), set(layers))); b += int(k)
    return out, b

def harmony(key, row, j0, nbars, pairs, per=1, seventh=False):
    """Chord per bar: the row's lane word picks between the two chords of the current pair."""
    word = lane(row, j0, nbars // per + 8)
    ch = []
    for b in range(nbars):
        a, c = pairs[(b // 16) % len(pairs)]
        ch.append(key.chord(a if word[b // per] else c, seventh))
    return ch

def sequencer(tr, key, chords, sec, row, j0, L=16, slide=4, octv=1, vel=(96, 58), cc74=None, rest0=False, step=1):
    """16th-note sequence; pattern = lane bits of row (length L) sliding one step every `slide` bars."""
    name, b0, nb, _ = sec
    for b in range(b0, b0 + nb):
        bits = lane(row, j0 + (b // slide), L); c = chords[b]; up = 0
        for s16 in range(0, 16, step):
            k = (b * 16 + s16) // step % L; t = (b * 16 + s16) * S16
            if bits[k]:
                up += 1; m = c[up % 3] + 12 * (octv + (up // 3) % 2)
                tr.note(t, S16 * step * .9, m, vel[0] - 12 * (s16 % 4 != 0))
            elif not rest0:
                tr.note(t, S16 * step * .5, c[0] + 12 * octv, vel[1])
        if cc74 is not None: tr.cc(b * 16 * S16, 74, 40 + 80 * cc74[b])

def melody(tr, key, chords, sec, row, j0, lo, hi, unit=2, vel=92, phrase=4, transpose=0, start_deg=None):
    """Lead from the upper lane: gaps -> durations (in `unit` 16ths), k steps -> scale steps,
    phrases of `phrase` bars that end on a chord tone with a breath."""
    name, b0, nb, _ = sec
    js, ks = upper(row, j0, 4000); gaps = np.diff(js); dk = np.diff(ks)
    med = np.median(dk); steps = np.clip(np.round((dk - med) / max(1, np.std(dk)) * 1.6), -3, 3).astype(int)
    steps[steps == 0] = np.where(np.arange((steps == 0).sum()) % 2, 1, -1)
    d = key.deg((lo + hi) // 2) if start_deg is None else start_deg
    t = b0 * 16 * S16; end = (b0 + nb) * 16 * S16; i = 0; notes = []
    while t < end:
        ph_end = min(end, (t // (16 * S16 * phrase) + 1) * 16 * S16 * phrase)
        while t < ph_end - S16:
            dur = int(np.clip(gaps[i % len(gaps)], 1, 4)) * unit * S16
            d += steps[i % len(steps)]
            while key.note(d) > hi: d -= 2
            while key.note(d) < lo: d += 2
            bar = t // (16 * S16); m = key.note(d)
            if (t % (16 * S16)) == 0 or dur >= 8 * S16:        # strong: land on a chord tone
                c = [x + 12 * o for x in chords[min(bar, len(chords) - 1)] for o in range(-2, 4)]
                m = min(c, key=lambda x: abs(x - m)); d = key.deg(m)
            if t + dur >= ph_end - S16:                         # last note of the phrase: hold, then breathe
                dur = max(S16 * 2, ph_end - t - 4 * S16)
            notes.append((t, dur, m + transpose)); t += dur; i += 1
        t = ph_end
    for t0, dd, m in notes: tr.note(t0, dd * .95, m, vel + 8 * ((t0 % (16 * S16)) == 0))
    return notes

def pads(tr, chords, sec, vel=70, octv=0, hold=1):
    name, b0, nb, _ = sec
    for b in range(b0, b0 + nb, hold):
        for m in chords[b]: tr.note(b * 16 * S16, hold * 16 * S16 * .98, m + 12 * octv, vel)

def bassline(tr, chords, sec, row, j0, vel=100, octv=-2, slide=4):
    name, b0, nb, _ = sec
    for b in range(b0, b0 + nb):
        bits = lane(row, j0 + b // slide, 8); r = chords[b][0] + 12 * octv
        for e in range(8):
            if e == 0 or bits[e]:
                tr.note((b * 16 + e * 2) * S16, S16 * 1.8, r + 12 * (e % 4 == 3 and bits[e]), vel - 10 * (e % 2))

def drums(tr, sec, row, j0, style='straight', vel=100, slide=8):
    name, b0, nb, _ = sec
    for b in range(b0, b0 + nb):
        bits = lane(row, j0 + b // slide, 16); t0 = b * 16 * S16
        for s in range(16):
            t = t0 + s * S16
            if style != 'perc':
                if s == 0 or (bits[s] and s % 2 == 0 and s not in (4, 12)): tr.note(t, S16, 36, vel - 15 * (s != 0))
                if s in (4, 12) and style == 'straight': tr.note(t, S16, 38, vel - 8)
                if s in (8,) and style == 'half': tr.note(t, S16, 38, vel - 8)
                tr.note(t, S16 // 2, 42, (70 if s % 2 else 52) + 14 * bits[s])
            else:
                if bits[s]: tr.note(t, S16, 75 if s % 3 else 76, 60 + 25 * (s % 4 == 0))
                if s % 4 == 2: tr.note(t, S16, 82, 55)

def bells(tr, chords, sec, row, j0, vel=70, octv=2):
    """Sparse bells on the 1s of the row, rising through the chord."""
    name, b0, nb, _ = sec
    bits = lane(row, j0, nb * 8 + 8); k = 0
    for b in range(b0, b0 + nb):
        for e in range(8):
            if bits[(b - b0) * 8 + e] and (e % 3 == 0 or bits[(b - b0) * 8 + e - 1] == 0):
                c = chords[b]; tr.note((b * 16 + 2 * e) * S16, S16 * 6, c[k % 3] + 12 * octv, vel - 10 * (e % 2)); k += 1

# ----------------------------------------------------------------- the pieces
def piece_golden(P):           # 1: row 0, the Fibonacci word everywhere
    key = Key(57, 'dorian'); bpm = 112; bars = 168
    sec, nb = form([('intro', 1, 'q'), ('A', 2, 'qp'), ('B', 2, 'qpbm'), ('C', 2, 'qpbmd'), ('D', 2, 'qpbmdc'),
                    ('break', 1, 'pe'), ('E', 2, 'qpbmdc'), ('outro', 1, 'qp')], bars)
    ch = harmony(key, 0, 1, nb, [(0, 3), (5, 3), (0, 6), (3, 4)], per=1, seventh=True)
    cc = curve('flick', nb, P)
    T = dict(q=Track('Sequencer (pluck/saw)', 0, 81), p=Track('Pad (strings/poly)', 1, 89, 80), b=Track('Bass', 2, 38),
             m=Track('Lead', 3, 80, 92), c=Track('Counter lead (canon)', 4, 82, 80, 90), e=Track('Bells', 5, 14, 80), d=Track('Drums', 9, 0))
    for s in sec:
        L = s[3]
        if 'q' in L: sequencer(T['q'], key, ch, s, 0, 1 + s[1] // 2, L=13, slide=8, cc74=cc)
        if 'p' in L: pads(T['p'], ch, s, 62 if s[0] != 'break' else 80)
        if 'b' in L: bassline(T['b'], ch, s, 0, 5)
        if 'm' in L: melody(T['m'], key, ch, s, 0, 20 + s[1], 64, 81)
        if 'c' in L: melody(T['c'], key, ch, s, 0, 21 + s[1], 57, 74, unit=3, vel=78)
        if 'd' in L: drums(T['d'], s, 0, 3)
        if 'e' in L: bells(T['e'], ch, s, 0, 40)
    return 'Golden Row', bpm, list(T.values()), []

def piece_twins(P):            # 2: rows 1 and 2 as two voices, sequencers of length 12 and 13 phasing
    key = Key(62, 'dorian'); bpm = 96; bars = 144
    sec, nb = form([('intro', 1, 'xy'), ('A', 2, 'xyp'), ('B', 2, 'xypm'), ('C', 2, 'xypmnb'), ('break', 1, 'pe'),
                    ('D', 2, 'xypmnbd'), ('outro', 1, 'xy')], bars)
    ch = harmony(key, 1, 30, nb, [(0, 4), (3, 6), (5, 0), (2, 4)], per=2)
    cc = curve('flick', nb, P)
    T = dict(x=Track('Sequencer L (12 steps)', 0, 81, 90, 24), y=Track('Sequencer R (13 steps)', 1, 87, 90, 104),
             p=Track('Pad', 2, 90, 78), m=Track('Lead row 1', 3, 73, 95, 44), n=Track('Lead row 2', 4, 71, 88, 84),
             b=Track('Bass', 5, 39), e=Track('Bells', 6, 10), d=Track('Drums', 9, 0, 90))
    for s in sec:
        L = s[3]
        if 'x' in L: sequencer(T['x'], key, ch, s, 1, 40, L=12, slide=16, octv=1, cc74=cc, rest0=True)
        if 'y' in L: sequencer(T['y'], key, ch, s, 2, 40, L=13, slide=16, octv=2, cc74=cc, rest0=True)
        if 'p' in L: pads(T['p'], ch, s, 64, hold=2)
        if 'm' in L: melody(T['m'], key, ch, s, 1, 60 + 3 * s[1], 62, 79, unit=2, phrase=4)
        if 'n' in L: melody(T['n'], key, ch, s, 2, 60 + 3 * s[1], 57, 72, unit=2, phrase=4)
        if 'b' in L: bassline(T['b'], ch, s, 1, 90)
        if 'd' in L: drums(T['d'], s, 2, 100, 'perc')
        if 'e' in L: bells(T['e'], ch, s, 1, 200)
    return 'Twins', bpm, list(T.values()), []

def piece_spear(P):            # 3: driving; rows deepen 3 -> 5 -> 10 section by section
    key = Key(52, 'minor'); bpm = 124; bars = 184
    rows = [3, 3, 5, 5, 10, 10, 5, 3]
    sec, nb = form([('intro', 1, 'qd'), ('A', 2, 'qdb'), ('B', 2, 'qdbp'), ('C', 2, 'qdbpm'), ('D', 2, 'qdbpmc'),
                    ('E', 2, 'qdbpmc'), ('break', 1, 'pe'), ('outro', 2, 'qdbm')], bars)
    ch = harmony(key, 3, 20, nb, [(0, 5), (5, 6), (3, 0), (6, 4)], per=2)
    cc = curve('flick', nb, P)
    T = dict(q=Track('Sequencer (acid/saw)', 0, 87), d=Track('Drums', 9, 0), b=Track('Bass (octave saw)', 1, 38),
             p=Track('Pad (brass strings)', 2, 61, 70), m=Track('Lead (sync)', 3, 84, 95), c=Track('Second lead', 4, 81, 80, 96), e=Track('Bells', 5, 11))
    for si, s in enumerate(sec):
        L = s[3]; r = rows[si]
        if 'q' in L: sequencer(T['q'], key, ch, s, r, r + 10 + s[1] // 4, L=16, slide=4, octv=0, cc74=cc)
        if 'd' in L: drums(T['d'], s, r, r + 40, 'straight', 105, slide=4)
        if 'b' in L: bassline(T['b'], ch, s, r, r + 60, slide=2)
        if 'p' in L: pads(T['p'], ch, s, 58, hold=2)
        if 'm' in L: melody(T['m'], key, ch, s, r, r + 100 + s[1], 64, 83, unit=2)
        if 'c' in L: melody(T['c'], key, ch, s, r + 1, r + 140 + s[1], 59, 76, unit=4, vel=75)
        if 'e' in L: bells(T['e'], ch, s, r, r + 200)
    return 'Spear', bpm, list(T.values()), []

def piece_bird(P):             # 4: ambient, row 0 slowed down, Lydian, no drums
    key = Key(65, 'lydian'); bpm = 70; bars = 104
    sec, nb = form([('intro', 1, 'pe'), ('A', 2, 'pem'), ('B', 2, 'pemq'), ('C', 2, 'pemqc'), ('outro', 1, 'pe')], bars)
    ch = harmony(key, 0, 100, nb, [(0, 1), (0, 4), (5, 1), (3, 4)], per=1, seventh=True)
    cc = curve('flick', nb, P)
    T = dict(p=Track('Pad (warm, slow attack)', 0, 89, 85), e=Track('Bells / celesta', 1, 8, 85), m=Track('Lead (flute / whistle)', 2, 73, 90),
             q=Track('Sequencer (soft 8ths)', 3, 88, 70), c=Track('Counter (choir)', 4, 52, 70))
    for s in sec:
        L = s[3]
        if 'p' in L: pads(T['p'], ch, s, 72)
        if 'e' in L: bells(T['e'], ch, s, 0, 300 + s[1] * 8, 64, 2)
        if 'm' in L: melody(T['m'], key, ch, s, 0, 500 + s[1], 69, 86, unit=4, phrase=4)
        if 'q' in L: sequencer(T['q'], key, ch, s, 0, 700, L=13, slide=8, octv=0, vel=(66, 40), cc74=cc, step=2)
        if 'c' in L: melody(T['c'], key, ch, s, 0, 900 + s[1], 60, 72, unit=8, vel=62, phrase=8)
    return 'Bird', bpm, list(T.values()), []

def piece_moth(P):             # 5: odd meters; bar lengths (in 8ths) from runs of row 50's lane word
    key = Key(60, 'phrygian'); bpm = 132
    bits = lane(50, 120, 4000); runs = np.diff(np.flatnonzero(np.diff(np.r_[-1, bits, -1]) != 0))
    lens = [5 + int(r % 3) for r in runs]                 # 5/8, 6/8, 7/8
    # build bars of varying length; 16 "phrase bars" per section
    T = dict(q=Track('Sequencer (marimba-like)', 0, 12, 95), b=Track('Bass', 1, 33), p=Track('Pad', 2, 50, 72),
             m=Track('Lead (reed)', 3, 69, 95), d=Track('Percussion', 9, 0, 95))
    names = ['intro', 'A', 'B', 'C', 'break', 'D', 'outro']; lay = ['q', 'qb', 'qbp', 'qbpmd', 'p', 'qbpmd', 'q']
    t, bi, meters = 0, 0, []
    chords_cycle = [key.chord(d) for d in (0, 1, 0, 6, 5, 1, 0, 3)]
    for sname, L in zip(names, lay):
        for k in range(52 if sname not in ('intro', 'outro', 'break') else 24):
            n8 = lens[bi % len(lens)]; meters.append((t, n8, 8)); c = chords_cycle[(bi // 2) % len(chords_cycle)]
            grp = [3, 2] if n8 == 5 else ([3, 3] if n8 == 6 else [2, 2, 3])
            if 'q' in L:
                pos = 0; up = 0
                for g in grp:
                    for e in range(g):
                        on = bits[(bi * 7 + pos) % len(bits)]
                        if on or e == 0: up += 1; T['q'].note(t + pos * 2 * S16, S16 * 2 * .8, c[up % 3] + 12 * (1 + (e == 0)), 100 if e == 0 else 70)
                        pos += 1
            if 'b' in L:
                pos = 0
                for g in grp: T['b'].note(t + pos * 2 * S16, g * 2 * S16 * .9, c[0] - 24, 100); pos += g
            if 'p' in L: [T['p'].note(t, n8 * 2 * S16, x, 60) for x in c]
            if 'd' in L:
                pos = 0
                for g in grp:
                    T['d'].note(t + pos * 2 * S16, S16, 36 if pos == 0 else 64, 100); pos += g
                for e in range(n8): T['d'].note(t + e * 2 * S16, S16, 42, 60 + 20 * bits[(bi + e) % len(bits)])
            t += n8 * 2 * S16; bi += 1
    # lead melody over the whole length on a fixed 8th grid, phrases follow the bars
    js, ks = upper(50, 200, 3000); dk = np.diff(ks); st = np.clip(np.round((dk - np.median(dk)) / np.std(dk) * 1.6), -3, 3).astype(int)
    lead_from = meters[24 + 52 + 52][0]; lead_to = meters[-24][0]; d = key.deg(72); i = 0; tt = lead_from
    bstarts = [m_[0] for m_ in meters]
    while tt < lead_to:
        dur = int(np.clip(np.diff(js)[i % (len(js) - 1)], 1, 3)) * 2 * S16; d += st[i % len(st)] or 1
        while key.note(d) > 84: d -= 2
        while key.note(d) < 67: d += 2
        if tt in bstarts:                                  # downbeats land on a chord tone
            c = chords_cycle[(bstarts.index(tt) // 2) % 8]
            d = key.deg(min([x + 12 * o for x in c for o in range(-1, 3)], key=lambda x: abs(x - key.note(d))))
        T['m'].note(tt, dur * .92, key.note(d), 92)
        tt += dur; i += 1
        if i % 9 == 8: tt += 4 * S16                      # breathe
    return 'Moth', bpm, list(T.values()), meters

def piece_thread(P):           # 6: the diagonal f(i, i) as a slow ballad melody
    key = Key(55, 'minor'); bpm = 80; bars = 120
    diag = np.array([F[i, i] for i in range(DIM)])
    sec, nb = form([('intro', 1, 'p'), ('A', 2, 'pmb'), ('B', 2, 'pmbq'), ('C', 2, 'pmbqcd'), ('break', 1, 'pe'),
                    ('D', 2, 'pmbqcd'), ('outro', 1, 'pm')], bars)
    ch = harmony(key, 0, 400, nb, [(0, 5), (3, 6), (5, 2), (3, 4)], per=2, seventh=True)
    cc = curve('flick', nb, P)
    T = dict(p=Track('Pad (strings)', 0, 49, 80), m=Track('Lead (the Thread)', 1, 73, 100), b=Track('Bass (fretless)', 2, 35),
             q=Track('Arpeggio (harp)', 3, 46, 80), c=Track('Cello counter', 4, 42, 85, 50), e=Track('Bells', 5, 9), d=Track('Brushes', 9, 0, 70))
    for s in sec:
        L = s[3]
        if 'p' in L: pads(T['p'], ch, s, 64, hold=2)
        if 'b' in L:
            for b in range(s[1], s[1] + s[2], 2): T['b'].note(b * 16 * S16, 32 * S16 * .95, ch[b][0] - 24, 90)
        if 'q' in L: sequencer(T['q'], key, ch, s, 0, 1300, L=8, slide=16, octv=0, vel=(70, 45), rest0=True, step=2, cc74=cc)
        if 'c' in L: melody(T['c'], key, ch, s, 0, 1500 + s[1], 48, 62, unit=8, vel=70, phrase=8)
        if 'e' in L: bells(T['e'], ch, s, 0, 1700)
        if 'd' in L: drums(T['d'], s, 0, 1800, 'half', 70)
        if 'm' in L:                                       # melody: steps of the diagonal, 2 notes per diagonal entry
            d = key.deg(70); t = s[1] * 16 * S16; end = (s[1] + s[2]) * 16 * S16; i = s[1] * 3 + 20
            while t < end:
                step = int(np.clip(np.round((diag[i + 1] - diag[i]) / 6), -3, 3)) or (1 if i % 2 else -1)
                d += step
                while key.note(d) > 79: d -= 2
                while key.note(d) < 62: d += 2
                dur = [4, 2, 2, 6, 2, 8][int(diag[i]) % 6] * S16
                if (t % (64 * S16)) + dur >= 64 * S16: dur = 64 * S16 - (t % (64 * S16)) - 4 * S16   # 4-bar phrases
                if dur <= 0: t = (t // (64 * S16) + 1) * 64 * S16; continue
                bar = t // (16 * S16)
                if t % (16 * S16) == 0:
                    m = min([x + 12 * o for x in ch[bar] for o in range(-1, 3)], key=lambda x: abs(x - key.note(d))); d = key.deg(m)
                T['m'].note(t, dur * .96, key.note(d), 88 + 10 * (t % (16 * S16) == 0)); t += dur; i += 1
                if t % (64 * S16) >= 60 * S16: t = (t // (64 * S16) + 1) * 64 * S16
    return 'Thread', bpm, list(T.values()), []

def piece_sparks(P):           # 7: pointillistic, row 300: sparse bells and plucks, fast
    key = Key(58, 'mixolydian'); bpm = 136; bars = 200
    sec, nb = form([('intro', 1, 'e'), ('A', 2, 'eq'), ('B', 2, 'eqbp'), ('C', 2, 'eqbpmd'), ('break', 1, 'ep'),
                    ('D', 2, 'eqbpmd'), ('outro', 1, 'eq')], bars)
    ch = harmony(key, 300, 600, nb, [(0, 6), (3, 0), (0, 4), (5, 6)], per=2)
    cc = curve('flick', nb, P)
    T = dict(e=Track('Bells (FM)', 0, 14, 90), q=Track('Pluck sequencer', 1, 45, 85), b=Track('Bass', 2, 34),
             p=Track('Pad', 3, 91, 70), m=Track('Lead (square)', 4, 80, 92), d=Track('Drums', 9, 0, 95))
    for s in sec:
        L = s[3]
        if 'e' in L: bells(T['e'], ch, s, 300, 620 + s[1] * 4, 75, 2)
        if 'q' in L: sequencer(T['q'], key, ch, s, 300, 640, L=16, slide=2, octv=1, rest0=True, cc74=cc)
        if 'b' in L: bassline(T['b'], ch, s, 300, 660, slide=2)
        if 'p' in L: pads(T['p'], ch, s, 55, hold=2)
        if 'm' in L: melody(T['m'], key, ch, s, 300, 700 + s[1], 65, 84)
        if 'd' in L: drums(T['d'], s, 300, 680, 'straight', 100, slide=2)
    return 'Sparks', bpm, list(T.values()), []

def piece_gate(P):             # 8: finale: rows walk back from 300 to 0, D minor ending in D major
    key = Key(62, 'minor'); bpm = 100; bars = 200
    rows = [300, 120, 50, 20, 10, 5, 2, 0, 0]
    sec, nb = form([('intro', 1, 'pe'), ('A', 2, 'peq'), ('B', 2, 'peqb'), ('C', 2, 'peqbm'), ('D', 2, 'peqbmd'),
                    ('E', 2, 'peqbmdc'), ('F', 2, 'peqbmdc'), ('G', 2, 'pqbmc'), ('outro', 1, 'pe')], bars)
    ch = []
    for si, s in enumerate(sec):
        part = harmony(key, rows[si], 2 * rows[si] + 50, s[2], [(0, 5), (3, 6), (5, 2), (3, 4)], per=2)
        if s[0] == 'outro': part = [[62, 66, 69]] * s[2]          # D major at the end
        ch += part
    cc = curve('flick', nb, P)
    T = dict(p=Track('Pad (big strings)', 0, 48, 85), e=Track('Bells', 1, 14, 80), q=Track('Sequencer', 2, 81, 85),
             b=Track('Bass', 3, 38), m=Track('Lead', 4, 80, 95), d=Track('Drums', 9, 0), c=Track('Counter lead', 5, 82, 80, 92))
    for si, s in enumerate(sec):
        L = s[3]; r = rows[si]; r0 = 2 * r
        if 'p' in L: pads(T['p'], ch, s, 66, hold=2)
        if 'e' in L: bells(T['e'], ch, s, r, r0 + 80)
        if 'q' in L: sequencer(T['q'], key, ch, s, r, r0 + 120, L=13 if r == 0 else 16, slide=4, cc74=cc)
        if 'b' in L: bassline(T['b'], ch, s, r, r0 + 160)
        if 'm' in L: melody(T['m'], key, ch, s, r, r0 + 200 + s[1], 64, 81)
        if 'c' in L: melody(T['c'], key, ch, s, r, r0 + 230 + s[1], 57, 74, unit=4, vel=78)
        if 'd' in L: drums(T['d'], s, r, r0 + 260, 'straight', 100)
    return 'Desert Gate', bpm, list(T.values()), []

PIECES = [piece_golden, piece_twins, piece_spear, piece_bird, piece_moth, piece_thread, piece_sparks, piece_gate]

# ----------------------------------------------------------------- preview with fluidsynth (if present)
def preview(mid, wav, sf2='/usr/share/sounds/sf2/default-GM.sf2'):
    try: fl = ctypes.CDLL('libfluidsynth.so.3')
    except OSError: return False
    fl.new_fluid_settings.restype = ctypes.c_void_p; fl.new_fluid_synth.restype = ctypes.c_void_p
    fl.new_fluid_player.restype = ctypes.c_void_p; fl.new_fluid_file_renderer.restype = ctypes.c_void_p
    for fn in ('fluid_settings_setstr', 'fluid_settings_setnum', 'fluid_settings_setint'):
        getattr(fl, fn).argtypes = [ctypes.c_void_p, ctypes.c_char_p, {'fluid_settings_setstr': ctypes.c_char_p, 'fluid_settings_setnum': ctypes.c_double, 'fluid_settings_setint': ctypes.c_int}[fn]]
    for fn in ('new_fluid_synth', 'new_fluid_player', 'new_fluid_file_renderer', 'fluid_player_play', 'fluid_player_get_status',
               'fluid_file_renderer_process_block', 'delete_fluid_file_renderer', 'delete_fluid_player', 'delete_fluid_synth', 'delete_fluid_settings'):
        getattr(fl, fn).argtypes = [ctypes.c_void_p]
    fl.fluid_synth_sfload.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    fl.fluid_player_add.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    st = fl.new_fluid_settings()
    fl.fluid_settings_setstr(st, b'audio.file.name', wav.encode()); fl.fluid_settings_setstr(st, b'player.timing-source', b'sample')
    fl.fluid_settings_setint(st, b'synth.lock-memory', 0); fl.fluid_settings_setnum(st, b'synth.gain', .45)
    sy = fl.new_fluid_synth(st); fl.fluid_synth_sfload(sy, sf2.encode(), 1)
    pl = fl.new_fluid_player(sy); fl.fluid_player_add(pl, mid.encode()); fl.fluid_player_play(pl)
    rd = fl.new_fluid_file_renderer(sy)
    while fl.fluid_player_get_status(pl) == 1:
        if fl.fluid_file_renderer_process_block(rd) != 0: break
    fl.delete_fluid_file_renderer(rd); fl.delete_fluid_player(pl); fl.delete_fluid_synth(sy); fl.delete_fluid_settings(st)
    return True

if __name__ == '__main__':
    sel = [int(x) - 1 for x in sys.argv[5:]] or range(len(PIECES))
    for p in sel:
        title, bpm, tracks, meters = PIECES[p](p)
        name = f'{p + 1:02d} {title}'; mid = os.path.join(OUT, name + '.mid')
        write_midi(mid, bpm, [t for t in tracks if len(t.ev) > 3], meters, title)
        last = max(e[0] for t in tracks for e in t.ev); mins = last / PPQ * 60 / bpm / 60
        nn = {t.name: sum(1 for e in t.ev if e[1] == 2) for t in tracks}
        print(f'{name}: {bpm} bpm, {mins:.2f} min, notes', nn, flush=True)
        if preview(mid, os.path.join(OUT, name + ' (GM preview).wav')): print('   preview rendered', flush=True)

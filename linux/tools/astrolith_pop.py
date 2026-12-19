# astrolith_pop.py FEATURES.npz OUT.wav SONG: 80s synth-pop songs with composed melodies.
# Melodies are written out by hand below (8 eighths per bar, checked); chords one per bar.
# The Astrolith flames data still steers the arpeggio filter and the intro swell.
import sys, wave, numpy as np
from scipy.signal import lfilter, fftconvolve

SR = 44100
rng = np.random.default_rng(1984)

# ----------------------------------------------------------------- notation
NAMES = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
def midi(s):
    n = NAMES[s[0]]; i = 1
    while i < len(s) and s[i] in '#b': n += 1 if s[i] == '#' else -1; i += 1
    return n + 12 * (int(s[i:]) + 1)

def mel(s, at=0., shift=0):
    """'E5:1 A5:1 ... | ...' durations in eighths; r = rest. Returns [(beat, beats, midi)]."""
    out, pos = [], at * 2
    for bi, bar in enumerate(s.split('|')):
        tot = 0
        for tok in bar.split():
            n, d = tok.split(':'); d = float(d); tot += d
            if n != 'r': out.append((pos / 2, d / 2, midi(n) + shift))
            pos += d
        assert abs(tot - 8) < 1e-9, f'bar {bi + 1} has {tot} eighths: {bar}'
    return out

def chord(sym):
    root = NAMES[sym[0]]; i = 1
    if i < len(sym) and sym[i] in '#b': root += 1 if sym[i] == '#' else -1; i += 1
    q = sym[i:]
    third = 3 if q.startswith('m') else 4
    pcs = [root % 12, (root + third) % 12, (root + 7) % 12]
    if q.endswith('7'): pcs.append((root + (10 if q in ('7', 'm7') else 11)) % 12)
    return root % 12, pcs

# ----------------------------------------------------------------- DSP helpers
def saw(f, n, ph=None):
    f = np.broadcast_to(np.asarray(f, float), (n,)); dt = f / SR
    ph = (rng.random() if ph is None else ph) + np.cumsum(dt); ph %= 1; y = 2 * ph - 1
    m = ph < dt; x = ph[m] / dt[m]; y[m] -= x + x - x * x - 1
    m = ph > 1 - dt; x = (ph[m] - 1) / dt[m]; y[m] -= x * x + x + x + 1
    return y

def pulse(f, n, w=.5):
    p = rng.random(); return .5 * (saw(f, n, p) - saw(f, n, (p + w) % 1))

def biquad(fc, Q, kind):
    w0 = 2 * np.pi * np.clip(fc, 20, SR * .45) / SR; al = np.sin(w0) / (2 * Q); c = np.cos(w0)
    b = {'lp': [(1 - c) / 2, 1 - c, (1 - c) / 2], 'hp': [(1 + c) / 2, -(1 + c), (1 + c) / 2], 'bp': [al, 0, -al]}[kind]
    return np.array(b) / (1 + al), np.array([1, -2 * c / (1 + al), (1 - al) / (1 + al)])

def filt(x, fc, Q=.707, kind='lp', blk=64):
    if np.ndim(fc) == 0: return lfilter(*biquad(fc, Q, kind), x)
    y = np.empty_like(x); zi = np.zeros(2)
    for i in range(0, len(x), blk):
        b, a = biquad(fc[i:i + blk].mean(), Q, kind); y[i:i + blk], zi = lfilter(b, a, x[i:i + blk], zi=zi)
    return y

def env(n, gate, a, d, s, r):
    t = np.arange(n) / SR
    e = np.where(t < a, t / a, s + (1 - s) * np.exp(-(t - a) / d))
    g = min(gate, (n - 1) / SR); lvl = np.interp(g, t, e)
    return np.where(t < g, e, lvl * np.exp(-(t - g) / r))

cents = lambda c: 2 ** (c / 1200)
hz = lambda m: 440 * 2 ** ((m - 69) / 12)

# ----------------------------------------------------------------- instruments (one note -> mono array)
def vib(n, f0, delay=.3, depth=15, rate=5.4):
    t = np.arange(n) / SR; return f0 * cents(depth * np.clip((t - delay) / .4, 0, 1) * np.sin(2 * np.pi * rate * t))

def inst(kind, m, dur, vel=1.):
    f0 = hz(m)
    if kind == 'brass':                                   # hook lead: two detuned saws, filter envelope
        n = int((dur + .25) * SR); t = np.arange(n) / SR; f = vib(n, f0, .35, 12)
        x = saw(f * cents(7), n) + saw(f * cents(-7), n) + .35 * pulse(f / 2, n)
        x = filt(x, 900 + 4200 * vel * np.exp(-t / .16) + 700 * (t < dur), 1.6)
        return x * env(n, dur, .006, .22, .72, .12) * .5
    if kind == 'vocal':                                   # the "singer": pulse + sine through vowel formants
        n = int((dur + .35) * SR); t = np.arange(n) / SR
        f = vib(n, f0, .28, 20) * cents(-35 * np.exp(-t / .03))
        src = .7 * pulse(f, n, .32) + .6 * np.sin(2 * np.pi * np.cumsum(f) / SR)
        x = .9 * filt(src, 650, 3.5, 'bp') + .7 * filt(src, 1100, 4.5, 'bp') + .35 * filt(src, 2600, 5, 'bp') + .25 * filt(src, 1400)
        return x * env(n, dur, .035, .3, .85, .22)
    if kind == 'bell':
        n = int((dur + 1.6) * SR); t = np.arange(n) / SR
        x = np.sin(2 * np.pi * f0 * t) + .45 * np.sin(2 * np.pi * f0 * 3.5 * t) * np.exp(-t / .25) + .2 * np.sin(2 * np.pi * f0 * 2 * t)
        return x * np.exp(-t / .7) * np.minimum(1, t * 800) * .6
    if kind == 'stab':                                    # supersaw chord stab
        n = int((dur + .3) * SR); t = np.arange(n) / SR
        x = sum(saw(f0 * cents(c), n) for c in (-14, -6, 0, 6, 14)) / 3
        return filt(x, 700 + 4200 * np.exp(-t / .09), 1.2) * env(n, dur, .003, .12, .35, .1)
    if kind == 'arp':
        n = int((dur + .2) * SR); t = np.arange(n) / SR
        x = .6 * saw(f0, n) + .5 * pulse(f0, n, .25)
        return filt(x, (500 + 3500 * vel) * np.exp(-t / .06) + 300, 2.5) * np.exp(-t / .11) * np.minimum(1, t * 600)
    if kind == 'bass':
        n = int((dur + .08) * SR); t = np.arange(n) / SR
        x = saw(f0, n) + .7 * pulse(f0 / 2, n)
        return filt(x, 260 + 1700 * vel * np.exp(-t / .07), 1.4) * env(n, dur, .003, .15, .7, .04)
    if kind == 'pad':
        n = int((dur + .9) * SR)
        x = sum(saw(f0 * cents(c), n) for c in (-9, 0, 9)) / 2
        return filt(x, 1700, .8) * env(n, dur, .35, 1.5, .8, .7)
    raise ValueError(kind)

# drums (one sample each)
def mk_drums():
    t = lambda s: np.arange(int(s * SR)) / SR
    k_t = t(.45); kick = np.sin(2 * np.pi * np.cumsum(48 + 115 * np.exp(-k_t / .035)) / SR) * np.exp(-k_t / .28)
    kick[:60] += np.linspace(.8, 0, 60) * rng.standard_normal(60)
    s_t = t(.6); sn = .55 * np.sin(2 * np.pi * 185 * s_t) * np.exp(-s_t / .07) + filt(rng.standard_normal(len(s_t)), 3200, .6, 'bp') * np.exp(-s_t / .13)
    ir = rng.standard_normal(int(.5 * SR)) * np.exp(-t(.5) / .25); ir = filt(ir, 5000)
    gated = fftconvolve(sn, ir)[:len(s_t)] * .06 * np.clip((.3 - s_t) / .03, 0, 1)   # 80s gated reverb
    snare = sn + gated
    c_t = t(.4); cl = np.zeros(len(c_t))
    for d in (0, .011, .022): i = int(d * SR); cl[i:] += np.exp(-c_t[:len(c_t) - i] / (.012 if d < .02 else .12))
    clap = filt(rng.standard_normal(len(c_t)), 1300, 1.2, 'bp') * cl
    h_t = t(.08); hat = filt(rng.standard_normal(len(h_t)), 7500, .7, 'hp') * np.exp(-h_t / .028)
    o_t = t(.4); ohat = filt(rng.standard_normal(len(o_t)), 7000, .7, 'hp') * np.exp(-o_t / .17)
    cr_t = t(2.2); crash = filt(rng.standard_normal(len(cr_t)), 4500, .6, 'hp') * np.exp(-cr_t / .7) * .7
    tom = lambda f: np.sin(2 * np.pi * np.cumsum(f * (1 + .6 * np.exp(-t(.4) / .05))) / SR) * np.exp(-t(.4) / .2)
    return dict(kick=kick, snare=snare, clap=clap, hat=hat, ohat=ohat, crash=crash, tom1=tom(190), tom2=tom(145), tom3=tom(105))
DR = mk_drums()

# ----------------------------------------------------------------- songs
SONGS = {}
SONGS['point'] = dict(
    title='Point', bpm=118,
    hook=('Am F C G Am F C E',
          'E5:1 A5:1 G5:1 A5:1 C6:2 B5:1 A5:1 | A5:3 G5:1 F5:2 E5:2 | E5:1 G5:1 C6:1 G5:1 E6:2 D6:1 C6:1 | D6:6 B5:1 G5:1 |'
          'E5:1 A5:1 G5:1 A5:1 C6:2 B5:1 A5:1 | A5:3 G5:1 F5:1 G5:1 A5:2 | G5:2 E5:2 C6:2 B5:1 C6:1 | B5:4 G#5:2 E5:2'),
    verse=('Am Am F F C C G G Am Am F F C C G G',
           'r:2 A4:1 A4:1 C5:2 A4:2 | E5:3 D5:1 C5:2 r:2 | r:2 A4:1 A4:1 C5:2 F5:2 | E5:3 D5:1 C5:4 |'
           'r:2 G4:1 G4:1 C5:2 E5:2 | G5:3 F5:1 E5:2 D5:2 | D5:3 C5:1 B4:2 G4:2 | B4:6 r:2 |'
           'r:2 A4:1 A4:1 C5:2 A4:2 | E5:3 D5:1 C5:2 r:2 | r:2 A4:1 C5:1 F5:2 A5:2 | G5:3 F5:1 E5:2 C5:2 |'
           'r:2 G4:1 C5:1 E5:2 G5:2 | A5:3 G5:1 E5:2 C5:2 | D5:3 E5:1 D5:2 B4:2 | D5:6 r:2'),
    pre=('Dm Dm Em Em F F G G',
         'F5:2 E5:2 D5:2 A4:2 | F5:3 E5:1 D5:4 | G5:2 E5:2 B4:2 E5:2 | G5:3 A5:1 B5:4 |'
         'A5:2 G5:2 F5:2 C5:2 | A5:4 C6:4 | B5:2 A5:2 G5:2 D5:2 | B5:2 C6:2 D6:4'),
    chorus=('F G Am Am F G C E F G Am Am F G C E',
            'C6:3 A5:1 C6:2 D6:2 | D6:3 B5:1 G5:4 | E6:3 D6:1 C6:2 B5:2 | A5:8 |'
            'C6:3 A5:1 C6:2 F6:2 | D6:3 E6:1 D6:2 B5:2 | C6:2 D6:2 E6:4 | D6:3 C6:1 B5:4 |'
            'C6:3 A5:1 C6:2 D6:2 | D6:3 B5:1 G5:4 | E6:3 D6:1 C6:2 B5:2 | A5:8 |'
            'C6:3 A5:1 C6:2 F6:2 | D6:3 E6:1 D6:2 B5:2 | C6:2 D6:2 E6:4 | D6:2 C6:2 B5:2 G#5:2'),
    bridge=('F F Em Em Dm Dm E E',
            'A5:8 | C6:4 A5:4 | G5:8 | B5:4 G5:4 | F5:8 | A5:4 F5:4 | E5:4 G#5:4 | B5:8'),
    form=['intro', 'hook', 'verse', 'pre', 'chorus', 'hook', 'verse', 'pre', 'chorus', 'bridge', 'breakdown',
          'chorus', 'chorus2', 'outro', 'end'],
)

# ----------------------------------------------------------------- arrangement
def build(song, feat, out_path):
    beat = 60 / song['bpm']; bar = 4 * beat
    secs = []                                       # (name, chords list, melody string or None)
    for name in song['form']:
        if name == 'intro': secs.append((name, song['hook'][0].split()[:4], None))
        elif name in ('hook', 'outro'): secs.append((name, song['hook'][0].split(), song['hook'][1]))
        elif name == 'breakdown': secs.append((name, song['verse'][0].split()[:8], song['verse'][1].split('|')[:8]))
        elif name == 'chorus2': secs.append((name, song['chorus'][0].split(), song['chorus'][1]))
        elif name == 'end': secs.append((name, ['Am', 'Am'], None))
        else: secs.append((name, song[name][0].split(), song[name][1]))
    nbars = sum(len(c) for _, c, _ in secs); T = int((nbars * bar + 4) * SR); t = np.arange(T) / SR
    print(f"{song['title']}: {nbars} bars, {nbars * bar / 60:.2f} min")
    # data: one eighth of the flight, stretched over the song
    NF = len(feat['flick']); seg = slice(0, NF // 8); ft = np.linspace(0, nbars * bar, NF // 8)
    band = feat['band'][seg]; bird = band[:, 0] / (band.sum(1) + 1e-9)
    bird = np.convolve(np.pad(bird, 30, 'edge'), np.ones(61) / 61, 'valid'); bird = (bird - bird.min()) / (np.ptp(bird) + 1e-9)
    bird_at = lambda s: float(np.interp(s, ft, bird))

    stems = {k: np.zeros((T, 2), np.float32) for k in ('drums', 'bass', 'vocal', 'brass', 'bells', 'pad', 'stab', 'arp', 'fx')}
    send = {'drums': .08, 'bass': 0, 'vocal': .3, 'brass': .22, 'bells': .4, 'pad': .3, 'stab': .18, 'arp': .2, 'fx': .5}
    def put(stem, x, s, pan=.5, g=1.):
        i0 = int(s * SR); i1 = min(T, i0 + len(x))
        if i1 <= i0: return
        stems[stem][i0:i1, 0] += g * np.cos(pan * np.pi / 2) * x[:i1 - i0]
        stems[stem][i0:i1, 1] += g * np.sin(pan * np.pi / 2) * x[:i1 - i0]
    kicks = []
    def drum(name, s, g=1., pan=.5):
        put('drums', DR[name], s, pan, g)
        if name == 'kick': kicks.append(s)

    b0 = 0
    prev_voicing = [57, 60, 64, 69]
    for si, (name, chords, m) in enumerate(secs):
        nb = len(chords); S = b0 * bar                       # section start (s)
        nxt = secs[si + 1][0] if si + 1 < len(secs) else None
        full = name in ('hook', 'chorus', 'chorus2', 'outro')
        # ---- chords: pad, bass, arp, stabs
        for i, c in enumerate(chords):
            root, pcs = chord(c); s0 = S + i * bar
            if name != 'end' or i == 0:
                cands = sorted(m_ for m_ in range(53, 78) if m_ % 12 in pcs[:3])
                v = []
                for p in prev_voicing:
                    v.append(min((x for x in cands if x not in v), key=lambda x: abs(x - p)))
                if root not in [x % 12 for x in v]: v[0] = min((x for x in cands if x % 12 == root), key=lambda x: abs(x - v[0]))
                prev_voicing = v
                same_next = i + 1 < nb and chords[i + 1] == c
                if not (i > 0 and chords[i - 1] == c):
                    L = 1
                    while i + L < nb and chords[i + L] == c: L += 1
                    for x in v: put('pad', inst('pad', x, L * bar - .05 if name != 'end' else 2 * bar), s0, .3 + .4 * (x % 5) / 4, .5)
            if name == 'intro' and i < 2: pass
            # bass
            bn = 33 + (root - 33) % 12                       # A1..G#2
            if name in ('verse', 'pre'):
                for e in range(8): put('bass', inst('bass', bn + 12, beat * .42, .7 + .3 * (e % 2 == 0)), s0 + e * beat / 2)
            elif full:
                for e in range(16):
                    nn = bn + (12 if e % 4 in (2,) or e % 8 == 7 else 0)
                    put('bass', inst('bass', nn + 12, beat * .2, .8 + .2 * (e % 4 == 0)), s0 + e * beat / 4)
            elif name == 'bridge':
                put('bass', inst('bass', bn + 12, bar * .95, .6), s0)
            elif name == 'end' and i == 0:
                put('bass', inst('bass', bn + 12, 2 * bar, .8), s0)
            # arpeggio (16ths), filter follows the Bird ring in the data
            if name not in ('end',):
                tones = sorted({48 + (p - 48) % 12 for p in pcs[:3]}); tones = tones + [x + 12 for x in tones]
                pat = [0, 2, 3, 5, 4, 3, 2, 1]
                g_arp = .5 if name in ('verse', 'bridge', 'breakdown') else 1.
                if name == 'intro': g_arp = .4 + .6 * i / nb
                for e in range(16):
                    s = s0 + e * beat / 4
                    put('arp', inst('arp', tones[pat[e % 8]] + 12, beat * .2, .35 + .65 * bird_at(s)), s, .25 if e % 2 else .75, g_arp)
            # stabs on the off-beats
            if name in ('chorus', 'chorus2', 'hook', 'outro'):
                for e in (1, 3, 5, 7):
                    for x in v: put('stab', inst('stab', x + 12, beat * .3), s0 + e * beat / 2, .35 + .3 * (x % 3) / 2, .5)
        # ---- melodies
        if name == 'hook' or name == 'outro':
            for s, d, mm in mel(m): put('brass', inst('brass', mm, d * beat * .95), S + s * beat, .45)
        elif name in ('verse', 'pre', 'bridge'):
            for s, d, mm in mel(m): put('vocal', inst('vocal', mm, d * beat * .97), S + s * beat, .5)
        elif name in ('chorus', 'chorus2'):
            notes = mel(m)
            for s, d, mm in notes:
                put('vocal', inst('vocal', mm - 12, d * beat * .97), S + s * beat, .5)
                put('bells', inst('bell', mm, d * beat), S + s * beat, .6)
            if name == 'chorus2':                       # harmony a third below (diatonic, in A minor)
                scale = {9, 11, 0, 2, 4, 5, 7}
                for s, d, mm in notes:
                    ok = scale | set(chord(chords[min(int(s // 4), nb - 1)])[1])
                    h = mm - 3 if (mm - 3) % 12 in ok else mm - 4
                    put('vocal', inst('vocal', h - 12, d * beat * .97), S + s * beat, .62, .55)
        elif name == 'breakdown':
            for s, d, mm in mel('|'.join(m)): put('bells', inst('bell', mm + 12, d * beat), S + s * beat, .55)
        # ---- drums
        for i in range(nb):
            s0 = S + i * bar; last = i == nb - 1
            if name == 'intro':
                if i >= 2:
                    for q in range(4): drum('kick', s0 + q * beat)
                if i >= 3:
                    for e in range(8): drum('hat', s0 + e * beat / 2, .6 if e % 2 else .35)
            elif name in ('verse', 'pre'):
                for q in (0, 2): drum('kick', s0 + q * beat)
                if name == 'pre': drum('kick', s0 + 3.5 * beat, .7)
                for q in (1, 3): drum('snare', s0 + q * beat)
                for e in range(8): drum('hat', s0 + e * beat / 2, .55 if e % 2 else .35)
            elif full:
                for q in range(4): drum('kick', s0 + q * beat)
                for q in (1, 3): drum('snare', s0 + q * beat); drum('clap', s0 + q * beat, .6, .55)
                for e in range(16): drum('hat', s0 + e * beat / 4, .45 if e % 2 else .3)
                for e in (1, 3, 5, 7): drum('ohat', s0 + e * beat / 2, .35)
            elif name == 'bridge':
                drum('kick', s0); drum('kick', s0 + 2.5 * beat, .7); drum('snare', s0 + 2 * beat)
                for e in range(8): drum('hat', s0 + e * beat / 2, .4)
            elif name == 'end' and i == 0:
                drum('kick', s0); drum('crash', s0)
            if last and nxt in ('chorus', 'chorus2', 'hook', 'outro', 'verse') and name != 'intro':   # tom fill into the next part
                for e, tm in enumerate(['tom1', 'tom1', 'tom2', 'tom2', 'tom3', 'tom3', 'tom3', 'tom3']):
                    drum(tm, s0 + 2 * beat + e * beat / 4, .7, .3 + .1 * e)
        if name in ('chorus', 'chorus2', 'hook', 'outro', 'bridge'):
            drum('crash', S, .8)
        # ---- swells into the band (intro and breakdown)
        if name in ('intro', 'breakdown'):
            L = 2 * bar; n = int(L * SR); u = np.linspace(0, 1, n)
            sw = filt(rng.standard_normal(n), 300 * 2 ** (5 * u), 3, 'bp') * u ** 2
            put('fx', sw, S + nb * bar - L, .5)
        b0 += nb

    # ---- side-chain: pads, stabs and arp dip on every kick
    duck = np.ones(T, np.float32)
    for k in kicks:
        i0 = int(k * SR); n = min(T - i0, int(.25 * SR)); duck[i0:i0 + n] = np.minimum(duck[i0:i0 + n], 1 - .4 * np.exp(-np.arange(n) / SR / .09))
    for k in ('pad', 'stab', 'arp'): stems[k] *= duck[:, None]
    # ---- levels from measured loudness (rms while playing)
    target = {'drums': .16, 'bass': .11, 'vocal': .085, 'brass': .085, 'bells': .03, 'pad': .045, 'stab': .045, 'arp': .04, 'fx': .02}
    for k, x in stems.items():
        e = np.abs(x).sum(1); act = e > 1e-4 * (e.max() + 1e-12)
        r = np.sqrt((x[act] ** 2).mean()) if act.any() else 0
        if r > 0: stems[k] = x * (target[k] / r)
        print(f'  {k:6s} active {act.mean():4.0%}  gain {target[k] / r if r else 0:8.3f}')
    # ---- plate reverb (sends) and dotted-eighth echo on leads
    mix = sum(stems.values()).astype(np.float64)
    rs = sum(stems[k] * send[k] for k in stems).astype(np.float64)
    for k in ('brass', 'arp'):
        dl = int(.75 * beat * SR); e = stems[k].astype(np.float64)
        mix[dl:, 0] += .22 * e[:-dl, 1]; mix[dl:, 1] += .22 * e[:-dl, 0]
    L = int(1.9 * SR); irt = np.arange(L) / SR
    for c in range(2):
        ir = filt(rng.standard_normal(L), 6000) * np.exp(-irt / .45); ir[:int(.025 * SR)] = 0; ir /= np.sqrt((ir ** 2).sum())
        mix[:, c] += .55 * fftconvolve(rs[:, c], ir)[:T]
    # ---- master: slow leveller, soft clip
    w_ = int(.4 * SR); c_ = np.cumsum(np.pad((mix ** 2).mean(1), (w_ // 2, w_ - w_ // 2)))
    lvl = np.sqrt((c_[w_:] - c_[:-w_])[:T] / w_) + 1e-4
    g = np.clip(.2 / lvl, .5, 1.6) ** .5
    mix *= g[:, None]
    mix = np.tanh(1.1 * mix / np.percentile(np.abs(mix), 99.97)) * .93
    mix *= np.minimum(1, (t[-1] - t) / 1.5)[:, None]
    with wave.open(out_path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix * 32767).astype('<i2').tobytes())
    print('  wrote', out_path, f'rms {np.sqrt((mix ** 2).mean()):.3f}')


if __name__ == '__main__':
    build(SONGS[sys.argv[3]], dict(np.load(sys.argv[1])), sys.argv[2])

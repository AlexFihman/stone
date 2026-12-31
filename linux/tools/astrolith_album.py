# astrolith_album.py FEATURES.npz OUTDIR [track numbers...]: an album of late-70s
# analog-synth music (string-machine pads, sequencer, gliding leads, rhythm box, wind)
# made from the Astrolith flames data (the .feat npz written by flames_synth.py).
# Original music: own chords, motifs and melodies, built by rules (motif, answer,
# return, cadence on the tonic). Each track uses one eighth of the flight through the
# slices x+y+z = s: flicker -> wind and filter sweeps, star regions -> pad voices,
# where the picture changes -> the shape of the motifs.
import sys, os, subprocess, wave, numpy as np
from scipy.signal import fftconvolve, lfilter

SR = 44100
feat = dict(np.load(sys.argv[1])); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
NF = len(feat['flick'])

MODES = {'minor': [0, 2, 3, 5, 7, 8, 10], 'major': [0, 2, 4, 5, 7, 9, 11], 'dorian': [0, 2, 3, 5, 7, 9, 10],
         'lydian': [0, 2, 4, 6, 7, 9, 11], 'mixolydian': [0, 2, 4, 5, 7, 9, 10]}
PC = {'C': 0, 'C#': 1, 'D': 2, 'Eb': 3, 'E': 4, 'F': 5, 'F#': 6, 'G': 7, 'Ab': 8, 'A': 9, 'Bb': 10, 'B': 11}

# name, key, mode, bpm, minutes, progressions (scale degrees, (d,'M') = major chord), chord length in bars,
# lead sound, bass style, arp pattern (chord-tone indices), arp steps per beat, drums, sevenths
TRACKS = [
    dict(name='Point', key='D', mode='minor', bpm=100, minutes=5.5, chord_bars=2,
         prog={'A': [1, 6, 3, 7], 'B': [4, 7, 3, (5, 'M')], 'C': [6, 7, 1, 1]},
         lead='jarre', bass='pulse', arp=[0, 3, 2, 3, 1, 3, 2, 5], arp_rate=4, drums='minipops', sev=False),
    dict(name='Spear', key='A', mode='minor', bpm=116, minutes=6.5, chord_bars=1,
         prog={'A': [1, 7, 6, 7], 'B': [4, 6, 3, (5, 'M')], 'C': [6, 4, 1, 5]},
         lead='brass', bass='octave', arp=[0, 1, 2, 3, 2, 1, 3, 4], arp_rate=4, drums='four', sev=False),
    dict(name='Bird', key='F', mode='lydian', bpm=84, minutes=6.0, chord_bars=2,
         prog={'A': [1, 2, 1, 2], 'B': [6, 3, 5, 1], 'C': [2, 7, 6, 5]},
         lead='whistle', bass='held', arp=[0, 2, 3, 4, 3, 2], arp_rate=3, drums='none', sev=True),
    dict(name='Moth', key='E', mode='dorian', bpm=120, minutes=6.0, chord_bars=2,
         prog={'A': [1, 4, 1, 4], 'B': [3, 7, 4, 1], 'C': [7, 3, 4, 4]},
         lead='square', bass='pulse', arp=[0, 2, 1, 3, 2, 4, 3, 2], arp_rate=4, drums='bossa', sev=True),
    dict(name='Thread', key='C', mode='minor', bpm=72, minutes=6.5, chord_bars=1,
         prog={'A': [1, 6, 4, (5, 'M')], 'B': [6, 3, 7, 1], 'C': [4, 7, 3, 6]},
         lead='jarre', bass='held', arp=[0, 1, 2, 3, 4, 3, 2, 1], arp_rate=2, drums='half', sev=True),
    dict(name='Sparks', key='G', mode='mixolydian', bpm=112, minutes=6.0, chord_bars=1,
         prog={'A': [1, 7, 4, 1], 'B': [6, 4, 1, 7], 'C': [2, 5, 7, 4]},
         lead='square', bass='octave', arp=[0, 3, 1, 3, 2, 3, 1, 3], arp_rate=4, drums='minipops', sev=False),
    dict(name='Crown', key='Bb', mode='major', bpm=100, minutes=6.5, chord_bars=1,
         prog={'A': [1, 5, 6, 4], 'B': [4, 1, 2, 5], 'C': [6, 3, 4, 5]},
         lead='brass', bass='pulse', arp=[0, 1, 2, 3, 4, 5, 4, 3], arp_rate=4, drums='four', sev=False),
    dict(name='Desert Gate', key='D', mode='minor', bpm=90, minutes=7.0, chord_bars=2,
         prog={'A': [1, 4, 7, 3], 'B': [6, 7, 1, 1], 'C': [4, 6, (5, 'M'), (5, 'M')]},
         lead='jarre', bass='held', arp=[0, 2, 3, 2, 4, 2, 3, 2], arp_rate=4, drums='half', sev=True, final=True),
]

RHY = [[2, 1, 1, 3, 1], [1.5, .5, 2, 4], [1, 1, 1, 1, 2, 2], [3, 1, 2, 2], [.5, .5, 1, 2, 3, 1],
       [2, 2, 1, 1, 2], [1, .5, .5, 2, 2, 1, 1], [1.5, .5, 1, 1, 3, 1]]          # 2-bar motif rhythms
RESP = [[2, 1, 1, 4], [1, 1, 2, 4], [3, 1, 4], [1.5, .5, 1, 1, 4], [2, 2, 4]]       # 2-bar answers (long end)

hz = lambda m: 440 * 2 ** ((np.asarray(m, float) - 69) / 12)


def saw(freq, ph0=0.):
    dt = freq / SR; ph = (ph0 + np.cumsum(dt)) % 1; y = 2 * ph - 1
    m = ph < dt; x = ph[m] / dt[m]; y[m] -= x + x - x * x - 1
    m = ph > 1 - dt; x = (ph[m] - 1) / dt[m]; y[m] -= x * x + x + x + 1
    return y


def biquad(fc, Q, kind):
    w0 = 2 * np.pi * np.clip(fc, 20, SR * .45) / SR; al = np.sin(w0) / (2 * Q); c = np.cos(w0)
    b = {'lp': [(1 - c) / 2, 1 - c, (1 - c) / 2], 'hp': [(1 + c) / 2, -(1 + c), (1 + c) / 2], 'bp': [al, 0, -al]}[kind]
    return np.array(b) / (1 + al), np.array([1, -2 * c / (1 + al), (1 - al) / (1 + al)])


def sweep(x, fc, Q, kind='lp', blk=128):
    y = np.empty_like(x); zi = np.zeros(2); fc = np.broadcast_to(fc, x.shape)
    for i in range(0, len(x), blk):
        b, a = biquad(fc[i:i + blk].mean(), Q, kind); y[i:i + blk], zi = lfilter(b, a, x[i:i + blk], zi=zi)
    return y


def delay(x, d):
    idx = np.arange(len(x)) - d; i0 = np.floor(idx).astype(int); fr = idx - i0
    i0 = np.clip(i0, 0, len(x) - 2); return x[i0] * (1 - fr) + x[i0 + 1] * fr


def shift(x, sec):
    n = int(sec * SR); return np.concatenate([np.zeros(n), x[:len(x) - n]]) if n else x


def smooth(v, k):
    c = np.cumsum(np.pad(v, (k, k), 'edge')); return (c[2 * k:] - np.concatenate([[0], c[:-2 * k - 1]]))[:len(v)] / (2 * k + 1)


def render(num, tr):
    rng = np.random.default_rng(260 + num)
    key = PC[tr['key']]; scale = MODES[tr['mode']]; beat = 60 / tr['bpm']; bar = 4 * beat
    # ---- form: intro, cycles of A B A break C B A ... (cut after an A), outro
    target = tr['minutes'] * 60 / bar
    cycle = [('A', 16), ('B', 16), ('A', 16), ('break', 8), ('C', 16), ('B', 16), ('A', 16),
             ('break', 8), ('B', 16), ('A', 16), ('C', 16), ('A', 16)]
    best, cur, i = None, [('intro', 8)], 0
    while sum(n for _, n in cur) < target + 16:
        cur = cur + [cycle[i % len(cycle)]]; i += 1
        if cur[-1][0] == 'A':
            tot = sum(n for _, n in cur) + 8
            if best is None or abs(tot - target) < abs(best[1] - target): best = (list(cur), tot)
    form = best[0] + [('outro', 8)]
    nbars = sum(n for _, n in form); T = int(nbars * bar * SR) + int(6 * SR); t = np.arange(T) / SR
    # ---- data: this track's eighth of the flight, stretched over the track
    seg = slice(num * NF // 8, (num + 1) * NF // 8)
    ft = np.linspace(0, nbars * bar, seg.stop - seg.start)
    upd = lambda v: np.interp(t, ft, v[seg])
    band = feat['band'][seg]; frac = band / (band.sum(1, keepdims=True) + 1e-9)
    gust = upd(smooth(feat['flick'], 40)); gust = (gust - gust.min()) / (np.ptp(gust) + 1e-9)
    lvl = [np.interp(t, ft, smooth(frac[:, k], 40)) for k in (2, 1, 0)]
    lvl = [l / (l.mean() + 1e-9) for l in lvl]
    ang = smooth(feat['ang'][seg], 5)

    # ---- bars: section, chord
    def chord(spec):
        d, q = (spec, None) if isinstance(spec, int) else spec
        root = (key + scale[d - 1]) % 12
        third = (key + scale[(d + 1) % 7]) % 12; fifth = (key + scale[(d + 3) % 7]) % 12
        if q == 'M': third = (root + 4) % 12
        pcs = [root, third, fifth] + ([(key + scale[(d + 5) % 7]) % 12] if tr['sev'] and q is None else [])
        return root, pcs
    bars = []
    for sec, n in form:
        p = tr['prog'].get(sec, tr['prog']['A'] if sec in ('intro', 'outro') else tr['prog']['C'])
        for b in range(n):
            spec = p[(b // tr['chord_bars']) % len(p)]
            if sec == 'outro' and b >= n - 2:
                spec = (1, 'M') if tr.get('final') else 1
            bars.append((sec, b, n, chord(spec)))
    sec_idx = []                          # running count of sections, for build-up
    k = -1
    for b, (sec, bi, n, _) in enumerate(bars):
        if bi == 0: k += 1
        sec_idx.append(k)

    out = np.zeros((T, 2))
    def add(sig, pan, gain=1.):
        out[:, 0] += gain * sig * np.cos(pan * np.pi / 2); out[:, 1] += gain * sig * np.sin(pan * np.pi / 2)
    def mask(names, ramp=1.5):
        m = np.zeros(T)
        for b, (s, *_r) in enumerate(bars):
            if s in names: m[int(b * bar * SR):int((b + 1) * bar * SR)] = 1
        w = int(ramp * SR)
        return np.clip(smooth(m, w // 2), 0, 1)

    # ---- melodies (scale-step motifs, strong beats on chord tones, answers end on chord tones)
    mel_lo, mel_hi = 60 + key + (12 if tr['lead'] == 'whistle' else 0) - 2, 60 + key + (12 if tr['lead'] == 'whistle' else 0) + 17
    notes_sc = [m for m in range(mel_lo - 12, mel_hi + 13) if (m - key) % 12 in scale]
    near = lambda m: int(np.argmin([abs(x - m) for x in notes_sc]))
    sign_src = np.sign(np.diff(ang)); sign_src[sign_src == 0] = 1; sp = [int(rng.integers(len(sign_src)))]
    def step():
        sp[0] = (sp[0] + 7) % len(sign_src)
        return int(sign_src[sp[0]]) * int(rng.choice([1, 1, 1, 2, 2, 3]))
    inr = [j for j in range(len(notes_sc)) if mel_lo <= notes_sc[j] <= mel_hi]
    def fit(idx, pcs, strong, prev=None):
        idx = int(np.clip(idx, inr[0], inr[-1]))          # stay in range without octave jumps
        if strong and notes_sc[idx] % 12 not in pcs:
            c = [j for j in inr if notes_sc[j] % 12 in pcs]
            idx = min(c, key=lambda j: (abs(j - idx) + (1.5 if j == prev else 0), j))
        return idx
    def motif(rhythm):
        st = [0]
        for _ in rhythm[1:]:
            s = step()
            if abs(st[-1] + s) > 5 or (len(st) > 1 and abs(st[-1] - st[-2]) >= 3): s = -np.sign(st[-1] - (st[-2] if len(st) > 1 else 0)) or 1
            st.append(st[-1] + s)
        return st
    def place(b0, rhythm, steps, anchor, end_pcs=None):
        out_n, pos, prev = [], 0., None
        for i, (d, s) in enumerate(zip(rhythm, steps)):
            bb = b0 + int(pos // 4); pcs = bars[min(bb, len(bars) - 1)][3][1]
            strong = pos % 4 == 0 or d >= 2
            idx = fit(anchor + s, pcs, strong, prev)
            if i == len(rhythm) - 1 and end_pcs is not None:
                c = [j for j in inr if notes_sc[j] % 12 in end_pcs]
                idx = min(c, key=lambda j: abs(j - idx) + (1.5 if j == prev else 0))
            out_n.append([bb * 4 + pos % 4, d, notes_sc[idx]]); pos += d; prev = idx
        return out_n
    def answer(rhythm, start_idx, target_pcs, b0):
        c = [j for j in inr if notes_sc[j] % 12 in target_pcs]
        goal = min(c, key=lambda j: abs(j - start_idx)); n = len(rhythm)
        path, cur = [], start_idx                       # walk by steps to the goal, never standing still
        for i in range(n):
            left = n - i - 1; dist = goal - cur
            if abs(dist) > left: cur += int(np.sign(dist)) * (2 if abs(dist) > left + 1 else 1)
            elif dist == 0 and left: cur += 1 if (i % 2 == 0) else -1
            elif left: cur += int(np.sign(dist)) if rng.random() < .7 else -int(np.sign(dist))
            else: cur = goal
            path.append(cur - start_idx)
        return place(b0, rhythm, path, start_idx, target_pcs)
    tonic = [key]; dom = [(key + scale[4]) % 12, (key + scale[2]) % 12]
    themes = {}
    def theme(sec, nb):
        if sec in themes: return themes[sec]
        r = RHY[int(rng.integers(len(RHY)))]; r2 = RHY[int(rng.integers(len(RHY)))]
        a1, a2 = rng.choice(len(RESP), 2, replace=False)
        m1, m2 = motif(r), motif(r2)
        base = len(notes_sc) // 2 + (2 if sec == 'B' else 0) + (-2 if sec == 'C' else 0)
        th = []                                    # (bar offset, rhythm, steps, anchor shift, answer rhythm, answer goal)
        for p in range(nb // 4):
            kind = [0, 1, 2, 1][p % 4]
            if kind == 0: th.append((p * 4, r, m1, 0, RESP[a1], dom))
            elif kind == 1: th.append((p * 4, r, m1, 0, RESP[a2], tonic))
            else: th.append((p * 4, r2, m2, 2, RESP[a1], dom))
        themes[sec] = (base, th); return themes[sec]
    lead_notes, harm_notes, bells = [], [], []
    seen = {}
    for b, (sec, bi, n, _) in enumerate(bars):
        if bi != 0: continue
        seen[sec] = seen.get(sec, 0) + 1
        if sec in ('A', 'B'):
            base, th = theme(sec, n)
            for off, r, m, sh, ra, goal in th:
                ph = place(b + off, r, m, base + sh)
                last = near(ph[-1][2])
                ph += answer(ra, last, goal if not (sec == 'A' and off == n - 4) else tonic, b + off + 2)
                ph[-1][1] = max(1, ph[-1][1] - .5)          # breathe at the end of the phrase
                lead_notes += ph
                is_last_A = sec == 'A' and b + n >= len(bars) - 8
                if is_last_A:                                # final return: a third below
                    harm_notes += [[s, d, notes_sc[max(0, near(m_) - 2)]] for s, d, m_ in ph]
        elif sec == 'C':                                     # slow counter-melody: long chord tones
            for bb in range(b, b + n, 2):
                pcs = bars[bb][3][1]; prevm = lead_notes[-1][2] if lead_notes else notes_sc[len(notes_sc) // 2]
                c = [m for m in notes_sc if m % 12 in pcs and mel_lo - 5 <= m <= mel_hi - 5]
                m_ = min(c, key=lambda x: abs(x - prevm + 2 * (rng.random() < .5) - 1))
                lead_notes.append([bb * 4, 7.5, m_])
        elif sec in ('intro', 'break'):                      # bells hint at the A motif
            base, th = theme('A', 16); r, m = th[0][1], th[0][2]
            for rep in range(n // 4):
                ph = place(b + rep * 4, [x * 2 for x in r][:len(r)], m, base)
                bells += [[s, d, mm + 12] for s, d, mm in ph if s < (b + n) * 4]
        elif sec == 'outro':
            base, th = theme('A', 16)
            ph = place(b, [x * 2 for x in th[0][1]], th[0][2], base)
            ph = [p for p in ph if p[0] < (b + n - 2) * 4]
            lead_notes += ph
            lead_notes.append([(b + n - 2) * 4, 8, min([m for m in notes_sc if m % 12 == key], key=lambda x: abs(x - ph[-1][2]))])

    # ---- lead synth
    def lead(notes, kind, gain, pans):
        if not notes: return
        pitch = np.full(T, np.nan); amp = np.zeros(T); nenv = np.zeros(T)
        for s, d, m in notes:
            i0, i1 = int(s * beat * SR), min(T, int((s + d) * beat * SR))
            if i1 <= i0: continue
            pitch[i0:i1] = m; tt = np.arange(i1 - i0) / SR; L = (i1 - i0) / SR
            att = .02 if kind in ('square', 'brass') else .08
            amp[i0:i1] = np.maximum(amp[i0:i1], np.minimum(1, tt / att) * np.clip((L - tt) / .12, 0, 1))
            nenv[i0:i1] = np.exp(-tt / .25)
        v = ~np.isnan(pitch); pitch = np.interp(t, t[v], pitch[v])
        g = int((.09 if kind == 'jarre' else .05) * SR); c = np.cumsum(np.pad(pitch, (g, 0), 'edge')); pitch = (c[g:] - c[:-g])[:T] / g
        held = smooth(amp, int(.3 * SR)); vib = .18 * np.clip(held, 0, 1) ** 2 * np.sin(2 * np.pi * 5.4 * t)
        fq = hz(pitch + vib); ph = 2 * np.pi * np.cumsum(fq) / SR
        if kind == 'jarre':
            x = .6 * np.sin(ph) + .12 * np.sin(2 * ph) + .3 * saw(fq); x = sweep(x, 1000 + 1800 * amp, 1.3)
        elif kind == 'whistle':
            x = np.sin(ph) + .05 * np.sin(3 * ph) + .04 * sweep(np.random.default_rng(1).standard_normal(T), fq * 1.0, 8, 'bp')
        elif kind == 'square':
            x = saw(fq) - saw(fq, .5); x = sweep(x, 700 + 2500 * nenv + 600 * amp, 1.6)
        else:  # brass
            x = saw(fq) + .5 * saw(fq * 1.004); x = sweep(x, 500 + 3200 * nenv ** .5 * amp, 1.1)
        x *= amp
        for gg, dl, pn in ((1, 0, pans), (.5, beat * .75, .15), (.38, beat * 1.5, .85), (.22, beat * 2.25, .3)):
            add(shift(x, dl), pn, gain * gg)
    lead(lead_notes, tr['lead'], .12, .5)
    lead(harm_notes, 'jarre' if tr['lead'] != 'jarre' else 'whistle', .06, .62)

    # ---- bells
    bl = np.zeros(T)
    for s, d, m in bells:
        i0 = int(s * beat * SR); L = int(3 * SR); i1 = min(T, i0 + L); tt = np.arange(i1 - i0) / SR; f0 = hz(m)
        bl[i0:i1] += np.exp(-tt * 1.8) * np.minimum(1, tt * 500) * (np.sin(2 * np.pi * f0 * tt) + .3 * np.sin(2 * np.pi * f0 * 2.76 * tt) * np.exp(-tt * 3))
    add(bl, .35, .05); add(shift(bl, beat * .75), .75, .03)

    # ---- string pads with voice leading
    padL, padR = np.zeros(T), np.zeros(T); prev = [55 + key % 12, 60 + key % 12, 64, 67]
    for b in range(len(bars)):
        if b > 0 and bars[b][3] == bars[b - 1][3] and bars[b][1] != 0: continue
        e = b + 1
        while e < len(bars) and bars[e][3] == bars[b][3] and bars[e][1] != 0: e += 1
        root, pcs = bars[b][3]
        cands = sorted(m for m in range(52, 80) if m % 12 in pcs)
        voicing = []
        for p in prev:
            m = min((c for c in cands if c not in voicing), key=lambda c: abs(c - p)); voicing.append(m)
        if root not in [v % 12 for v in voicing]: voicing[0] = min((c for c in cands if c % 12 == root), key=lambda c: abs(c - voicing[0]))
        prev = voicing; bassn = 36 + (root - 36) % 12
        i0 = int(b * bar * SR); i1 = min(T, int((e * bar + 2) * SR)); tt = np.arange(i1 - i0) / SR; L = (e - b) * bar + 2
        env = np.minimum(1, tt / .7) * np.clip((L - tt) / 2, 0, 1)
        for vi, m in enumerate(sorted(voicing) + [bassn + 12]):
            lv = lvl[0] if m < 58 else (lvl[1] if m < 68 else lvl[2])
            for det, side in ((-.07, 0), (0., None), (.07, 1)):
                s = saw(np.full(len(tt), hz(m + det)), rng.random()) * env * np.clip(lv[i0:i1], .4, 2) ** .5 * .5
                if side in (0, None): padL[i0:i1] += s
                if side in (1, None): padR[i0:i1] += s
    pfc = 500 * 2 ** (2.2 * upd(smooth(feat['band'].sum(1) / feat['band'].sum(1).max(), 30)) ** .3) * 2 ** (.8 * np.sin(2 * np.pi * t / 19)) * (1 + .6 * gust)
    padL, padR = sweep(padL, pfc, 1.3), sweep(padR, pfc * 1.03, 1.3)
    ens = lambda x, ph: sum(delay(x, SR * (.009 + .0025 * np.sin(2 * np.pi * r * t + ph + k))) for k, r in enumerate((.63, .97, 1.41))) / 3
    padL, padR = ens(padL, 0), ens(padR, 1.7)
    fl_d = SR * (.0035 + .0028 * np.sin(2 * np.pi * t / 23))
    padL, padR = .6 * padL + .5 * delay(padL, fl_d), .6 * padR + .5 * delay(padR, fl_d + SR * .0007)
    pg = .11 * (1 - .35 * mask(['A', 'B']))                   # pads step back under the melody
    out[:, 0] += pg * padL; out[:, 1] += pg * padR

    # ---- bass
    bs = np.zeros(T); bactive = mask(['A', 'B', 'C', 'break'] if tr['bass'] == 'held' else ['A', 'B', 'C'])
    for b, (sec, bi, n, (root, pcs)) in enumerate(bars):
        bn = 36 + (root - 36) % 12
        if tr['bass'] == 'held': hits = [(0, 4, bn)]
        elif tr['bass'] == 'pulse': hits = [(i * .5, .45, bn) for i in range(8)]
        else: hits = [(i * .5, .4, bn + 12 * (i % 2)) for i in range(8)]
        for s, d, m in hits:
            i0 = int((b * 4 + s) * beat * SR); i1 = min(T, i0 + int(d * beat * SR)); tt = np.arange(i1 - i0) / SR
            f0 = np.full(len(tt), hz(m)); x = .7 * saw(f0) + .6 * np.sin(2 * np.pi * hz(m - 12) * tt)
            env = np.minimum(1, tt / .005) * np.clip((d * beat - tt) / .03, 0, 1) * (1 if tr['bass'] == 'held' else np.exp(-tt / .25))
            bs[i0:i1] += x * env * (1.15 if s % 2 == 0 else .9)
    bs = sweep(bs, 380 + 500 * gust, 1.0)
    add(bs * bactive, .5, .16)

    # ---- sequencer arpeggio
    arpL, arpR = np.zeros(T), np.zeros(T); aact = mask(['A', 'B', 'C'], 3)
    stp = beat / tr['arp_rate']; k = 0; pat = tr['arp']
    bird = np.interp(t, ft, smooth(frac[:, 0], 40)); bird = (bird - bird.min()) / (np.ptp(bird) + 1e-9)
    while k * stp < nbars * bar - .5:
        s0 = k * stp; i0 = int(s0 * SR)
        if aact[min(i0, T - 1)] < .01: k += 1; continue
        root, pcs = bars[min(int(s0 / bar), len(bars) - 1)][3]
        r0 = 48 + (root - 48) % 12; tones = sorted({r0 + (p - root) % 12 for p in pcs[:3]})
        tones = tones + [x + 12 for x in tones] + [x + 24 for x in tones]
        n = tones[pat[k % len(pat)]]; L = int(stp * 1.7 * SR); i1 = min(T, i0 + L); tt = np.arange(i1 - i0) / SR
        x = .6 * saw(np.full(len(tt), hz(n))) + .4 * np.sign(np.sin(2 * np.pi * hz(n) * tt))
        fc0 = 600 + 2400 * bird[i0] * (.75 + .25 * (k % tr['arp_rate'] == 0))
        x = sweep(x, fc0 * np.exp(-tt / .07) + 250, 3.0, 'lp', 64) * np.exp(-tt / .1) * np.minimum(1, tt * 300)
        x *= aact[i0] * (1 if k % tr['arp_rate'] == 0 else .75)
        (arpL if k % 2 == 0 else arpR)[i0:i1] += x; (arpR if k % 2 == 0 else arpL)[i0:i1] += .5 * x
        k += 1
    for src, dst in ((arpL, 1), (arpR, 0)): out[:, dst] += .1 * shift(src, beat * .75)
    out[:, 0] += .19 * arpL; out[:, 1] += .19 * arpR

    # ---- rhythm box (from the second section with drums on)
    PAT = {'minipops': ({0, 8, 10}, {4, 12}, set(range(0, 16, 2))), 'four': ({0, 4, 8, 12}, {4, 12}, {2, 6, 10, 14}),
           'bossa': ({0, 3, 8, 11}, {6, 14}, set(range(0, 16, 2))), 'half': ({0, 10}, {8}, set(range(0, 16, 2))), 'none': (set(), set(), set())}
    kk, sn, hh = PAT[tr['drums']]; dr = np.zeros(T); hit_rng = np.random.default_rng(7)
    kick = lambda L: np.sin(2 * np.pi * np.cumsum(45 + 70 * np.exp(-np.arange(L) / SR / .03)) / SR) * np.exp(-np.arange(L) / SR / .22)
    for b, (sec, bi, n, _) in enumerate(bars):
        if sec not in ('A', 'B', 'C') or sec_idx[b] < 2: continue
        for p in range(16):
            i0 = int((b * 4 + p / 4) * beat * SR)
            def put(sig, gain):
                j1 = min(T, i0 + len(sig)); dr[i0:j1] += gain * sig[:j1 - i0]
            if p in kk: put(kick(int(.4 * SR)), .9)
            if p in sn: put(sweep(hit_rng.standard_normal(int(.3 * SR)), 1800, .8, 'bp') * np.exp(-np.arange(int(.3 * SR)) / SR / .09), .35)
            if p in hh: put(np.diff(hit_rng.standard_normal(int(.08 * SR) + 1)) * np.exp(-np.arange(int(.08 * SR)) / SR / (.05 if tr['drums'] == 'four' else .025)), .15 if p % 4 else .2)
    add(dr, .5, .2)

    # ---- wind and surf, louder in intro / break / outro and when the slices flicker
    calm = mask(['intro', 'break', 'outro'], 4)
    for kq, (per, ph) in enumerate(((13., 0.), (9.5, 2.))):
        nz = rng.standard_normal(T); wfc = 350 * 2 ** (3 * (.5 + .5 * np.sin(2 * np.pi * t / per + ph)) + 1.2 * gust)
        w = sweep(nz, wfc, 3.5, 'bp') * (.35 + .65 * calm + .4 * gust) * (.6 + .4 * np.sin(2 * np.pi * t / per * 1.3 + ph))
        add(w, .5 + .45 * np.sin(2 * np.pi * t / (per * 1.7) + ph * 2), .07)
    # risers into the themes after intro and break
    for b, (sec, bi, n, _) in enumerate(bars):
        if bi == 0 and b >= 2 and bars[b - 1][0] in ('intro', 'break'):
            i1 = int(b * bar * SR); i0 = max(0, i1 - int(2 * bar * SR)); tt = np.linspace(0, 1, i1 - i0)
            rs = sweep(rng.standard_normal(i1 - i0), 300 * 2 ** (5 * tt), 4, 'bp') * tt ** 2
            out[i0:i1, 0] += .08 * .7 * rs; out[i0:i1, 1] += .08 * .7 * rs

    # ---- hall, master
    L = int(SR * 4.5); ir_t = np.arange(L) / SR
    for c in range(2):
        ir = lfilter(*biquad(3500, .7, 'lp'), rng.standard_normal(L)) * np.exp(-ir_t * 1.5); ir[:int(.02 * SR)] = 0; ir /= np.sqrt((ir ** 2).sum())
        out[:, c] = .8 * out[:, c] + .36 * fftconvolve(out[:, c], ir)[:T]
    out *= np.minimum(1, np.minimum(t / 2.5, (t[-1] - t) / 7))[:, None]
    out = np.tanh(1.2 * out / np.percentile(np.abs(out), 99.95)) * .9
    name = f'{num + 1:02d} {tr["name"]}'
    path = os.path.join(OUT, name + '.wav')
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((out * 32767).astype('<i2').tobytes())
    np.save(os.path.join(OUT, name + '.notes.npy'), np.array(lead_notes, float))
    print(f'{name}: {tr["key"]} {tr["mode"]}, {tr["bpm"]} bpm, {T / SR / 60:.2f} min, form',
          ' '.join(f'{s}{n}' for s, n in form), f'| {len(lead_notes)} lead notes, {len(bells)} bells', flush=True)
    return path


nums = [int(x) - 1 for x in sys.argv[3:]] or range(len(TRACKS))
for n in nums: render(n, TRACKS[n])

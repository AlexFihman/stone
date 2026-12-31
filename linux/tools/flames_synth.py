# flames_synth.py RAW PIXELS WINDOW video.mp4 out.mp4 [out.wav]: late-70s analog-synth
# soundtrack (string-machine pads, wind, sequencer arpeggio, gliding lead, rhythm box)
# made from the stone_zoom data and added to the flames video. Original music: own
# chords and melodies, driven by the picture:
#  - pad voices follow the points in Spears (low), Moths/Crown (middle), Bird ring (high);
#    the pad filter opens as the slices fill in
#  - wind gusts follow the flicker
#  - lead notes start on strong flicker; pitch from where on the star the change is
#  - the arpeggio enters when the slices fill in; its brightness follows the Bird ring
import sys, os, subprocess, wave, numpy as np
from scipy.signal import fftconvolve, lfilter

SR, FR = 44100, 30
raw, P, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(1976)

# ---------------------------------------------------------------- features
def features():
    cache = f'{raw}.feat{W}.npz'
    if os.path.exists(cache): return dict(np.load(cache))
    HW = P // 2; F = os.path.getsize(raw) // (4 * P * HW)
    a = np.memmap(raw, np.float32, 'r', shape=(F, P, HW)); N = F - W + 1
    sc = .95 * P / .874; cy0 = P / 2 + sc * -.03
    yy, xx = np.mgrid[0:P, 0:HW]; r = np.hypot(xx, yy - cy0) / (P / 2)
    bands = [r < .32, (r >= .32) & (r < .62), r >= .62]   # Bird ring, Moths/Crown, Spears
    band = np.zeros((F, 3)); small = np.zeros((F, P // 4, HW // 4), np.float32)
    for b in range(F):
        x = np.asarray(a[b]); band[b] = [x[m].sum() for m in bands]
        small[b] = x.reshape(P // 4, 4, HW // 4, 4).sum((1, 3))
    cs = lambda v: np.cumsum(np.concatenate([np.zeros((1,) + v.shape[1:]), v]), 0)
    bw = (cs(band)[W:] - cs(band)[:-W])[:N]; sw = cs(small)
    sy, sx = np.mgrid[0:P // 4, 0:HW // 4]; sy = sy * 4 + 2 - cy0; sx = sx * 4 + 2
    flick, ang, hgt = np.zeros(N), np.zeros(N), np.zeros(N)
    for q in range(N - W):
        A, B = sw[q + W] - sw[q], sw[q + 2 * W] - sw[q + W]; A /= A.sum() + 1e-9; B /= B.sum() + 1e-9
        d = np.abs(B - A); flick[q] = d.sum() / 2; w = d.sum() + 1e-12
        ang[q] = np.arctan2((d * sx).sum() / w, -(d * sy).sum() / w); hgt[q] = -(d * sy).sum() / w / (P / 2)
    for v in (flick, ang, hgt): v[N - W:] = v[N - W - 1]
    f = dict(band=bw, flick=flick, ang=ang, hgt=hgt); np.savez(cache, **f); return f

f = features()
N = len(f['flick']); spf = SR // FR; T = N * spf; t = np.arange(T) / SR; fr_t = np.arange(N) / FR
tot = f['band'].sum(1) + 1e-9; frac = f['band'] / tot[:, None]
up = lambda v: np.interp(t, fr_t, v)
smooth = lambda v, k: np.convolve(np.pad(v, (k, k), 'edge'), np.ones(2 * k + 1) / (2 * k + 1), 'valid')
hz = lambda m: 440 * 2 ** ((np.asarray(m, float) - 69) / 12)
fill = np.clip((np.log10(tot) - 3) / 4, 0, 1)            # 0 = a few dots .. 1 = full slices
fill_t = up(smooth(fill, 30))

# ---------------------------------------------------------------- building blocks
def saw(freq, ph0=0.):                                     # band-limited (polyBLEP) sawtooth
    dt = freq / SR; ph = (ph0 + np.cumsum(dt)) % 1; y = 2 * ph - 1
    m = ph < dt; x = ph[m] / dt[m]; y[m] -= x + x - x * x - 1
    m = ph > 1 - dt; x = (ph[m] - 1) / dt[m]; y[m] -= x * x + x + x + 1
    return y

def biquad(fc, Q, kind):
    w0 = 2 * np.pi * np.clip(fc, 20, SR * .45) / SR; al = np.sin(w0) / (2 * Q); c = np.cos(w0)
    if kind == 'lp': b = [(1 - c) / 2, 1 - c, (1 - c) / 2]
    elif kind == 'hp': b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]
    else: b = [al, 0, -al]
    return np.array(b) / (1 + al), np.array([1, -2 * c / (1 + al), (1 - al) / (1 + al)])

def sweep(x, fc, Q, kind='lp', blk=128):                   # filter with a moving cutoff
    y = np.empty_like(x); zi = np.zeros(2); fc = np.broadcast_to(fc, x.shape)
    for i in range(0, len(x), blk):
        b, a = biquad(fc[i:i + blk].mean(), Q, kind); y[i:i + blk], zi = lfilter(b, a, x[i:i + blk], zi=zi)
    return y

def delay(x, d):                                           # modulated delay line, d in samples
    idx = np.arange(len(x)) - d; i0 = np.floor(idx).astype(int); fr = idx - i0
    i0 = np.clip(i0, 0, len(x) - 2); return x[i0] * (1 - fr) + x[i0 + 1] * fr

def ensemble(x, phase):                                    # string-machine chorus, 3 delay lines
    return sum(delay(x, SR * (.009 + .0025 * np.sin(2 * np.pi * r * t + phase + k)))
               for k, r in enumerate((.63, .97, 1.41))) / 3

out = np.zeros((T, 2)); _snap = out.copy()
def report(name):
    global _snap
    d = out - _snap; print(f'{name:9s} rms {np.sqrt((d ** 2).mean()):.4f}'); _snap = out.copy()
def add(sig, pan, gain=1.):
    out[:, 0] += gain * sig * np.cos(pan * np.pi / 2); out[:, 1] += gain * sig * np.sin(pan * np.pi / 2)

# ---------------------------------------------------------------- tempo, chords
bpm = 108; beat = 60 / bpm; bar = 4 * beat
seq = [('D', 'm'), ('Bb', 'M'), ('F', 'M'), ('C', 'M'), ('D', 'm'), ('G', 'm'), ('Bb', 'M'), ('A', 'M'), ('D', 'm'), ('D', 'm')]
root = {'D': 38, 'Bb': 34, 'F': 41, 'C': 36, 'G': 43, 'A': 45}
clen = 4 * bar; nch = int(np.ceil(t[-1] / clen)) + 1
chord_at = lambda s: seq[min(int(s / clen), len(seq) - 1)]

# ---------------------------------------------------------------- string pads
lvl = [up(smooth(frac[:, 2], 20)), up(smooth(frac[:, 1], 20)), up(smooth(frac[:, 0], 20))]
padL, padR = np.zeros(T), np.zeros(T)
for c in range(nch):
    r0, q = root[chord_at(c * clen)[0]], chord_at(c * clen)[1]; third = 3 if q == 'm' else 4
    notes = [r0, r0 + 12, r0 + 19, r0 + 24, r0 + 24 + third, r0 + 31]
    voice = [0, 0, 1, 1, 2, 2]
    i0 = int(c * clen * SR); i1 = min(T, int(((c + 1) * clen + 2.5) * SR))
    if i0 >= T: break
    tt = np.arange(i1 - i0) / SR; env = np.minimum(1, tt / .9) * np.clip(((c + 1) * clen + 2.5 - c * clen - tt) / 2.5, 0, 1)
    for n, v in zip(notes, voice):
        for det, side in ((-.08, 0), (.0, None), (.08, 1)):
            s = saw(np.full(len(tt), hz(n + det)), rng.random()) * env * lvl[v][i0:i1] ** .6 * (.9 if n < 50 else .55)
            if side in (0, None): padL[i0:i1] += s
            if side in (1, None): padR[i0:i1] += s
pfc = 300 * 2 ** (3.6 * fill_t) * 2 ** (.7 * np.sin(2 * np.pi * t / 17))   # opens as the slices fill, slow sweep
padL, padR = sweep(padL, pfc, 1.4), sweep(padR, pfc * 1.03, 1.4)
padL, padR = ensemble(padL, 0), ensemble(padR, 1.7)
fl_d = SR * (.0035 + .0028 * np.sin(2 * np.pi * t / 23))                    # slow jet-plane flanger
padL, padR = .6 * padL + .5 * delay(padL, fl_d), .6 * padR + .5 * delay(padR, fl_d + SR * .0007)
pad_gain = .13 * np.minimum(1, t / 6)
out[:, 0] += pad_gain * padL; out[:, 1] += pad_gain * padR

report('pads')
# ---------------------------------------------------------------- wind and surf
gust = up(smooth(f['flick'], 25)); gust = (gust - gust.min()) / (np.ptp(gust) + 1e-9)
for k, (per, ph) in enumerate(((13., 0.), (9.5, 2.))):
    nz = rng.standard_normal(T)
    wfc = 350 * 2 ** (3 * (.5 + .5 * np.sin(2 * np.pi * t / per + ph)) + 1.2 * gust)
    w = sweep(nz, wfc, 3.5, 'bp')
    amp = (.55 * (1 - fill_t) + .25 + .5 * gust) * (.6 + .4 * np.sin(2 * np.pi * t / per * 1.3 + ph))
    add(w * amp, .5 + .45 * np.sin(2 * np.pi * t / (per * 1.7) + ph * 2), .08)

report('wind')
# ---------------------------------------------------------------- sequencer arpeggio (16ths)
step = beat / 4; arp_in = t[np.argmax(fill_t > .55)] if (fill_t > .55).any() else 20.
arp_in = np.ceil(arp_in / bar) * bar
arpL, arpR = np.zeros(T), np.zeros(T)
bird = up(smooth(frac[:, 0], 30)); bird = (bird - bird.min()) / (np.ptp(bird) + 1e-9)
k = 0
while True:
    s0 = arp_in + k * step
    if s0 > t[-1] - 2.5: break
    r0, q = root[chord_at(s0)[0]], chord_at(s0)[1]; third = 3 if q == 'm' else 4
    pat = [0, 12, 7, 12, third, 12, 7, 19][k % 8] + (12 if r0 < 40 else 0)
    n = r0 + 12 + pat; L = int(step * 1.6 * SR); i0 = int(s0 * SR); i1 = min(T, i0 + L)
    tt = np.arange(i1 - i0) / SR; fq = np.full(len(tt), hz(n))
    x = .6 * saw(fq) + .4 * np.sign(np.sin(2 * np.pi * hz(n) * tt))
    env = np.exp(-tt / .09) * np.minimum(1, tt * 300)
    fc0 = 500 + 2600 * bird[i0] * (.7 + .3 * (k % 4 == 0))
    x = sweep(x, fc0 * np.exp(-tt / .07) + 250, 3.2, 'lp', 64) * env
    acc = 1.0 if k % 4 == 0 else .75
    ramp = min(1, (s0 - arp_in) / (2 * bar))
    (arpL if k % 2 == 0 else arpR)[i0:i1] += x * acc * ramp
    (arpR if k % 2 == 0 else arpL)[i0:i1] += x * acc * ramp * .55
    k += 1
end_fade = np.clip((t[-1] - t) / 4, 0, 1)
echo = int(beat * .75 * SR)
for src, dst in ((arpL, 1), (arpR, 0)):
    out[:, dst] += .13 * np.concatenate([np.zeros(echo), src[:-echo]]) * end_fade
out[:, 0] += .24 * arpL * end_fade; out[:, 1] += .24 * arpR * end_fade

report('arpeggio')
# ---------------------------------------------------------------- lead synth
fl = f['flick'] - smooth(f['flick'], 45); thr = np.percentile(fl, 90)
cands = [q / FR for q in range(N) if fl[q] > thr and q / FR > 8 and q / FR < t[-1] - 5]
starts = []
for s in cands:
    s = np.ceil(s / beat) * beat
    if not starts or s - starts[-1] >= 4 * beat: starts.append(s)
pitch = np.full(T, np.nan); amp = np.zeros(T)
for a_, s in enumerate(starts):
    q = min(N - 1, int(s * FR)); r0, qq = root[chord_at(s)[0]], chord_at(s)[1]; third = 3 if qq == 'm' else 4
    tones = sorted({(r0 + o) % 12 for o in (0, third, 7)})
    cand = [m for m in range(67, 88) if m % 12 in tones]
    m = cand[int(np.clip(abs(f['ang'][q]) / np.pi, 0, .999) * len(cand))]
    e = starts[a_ + 1] if a_ + 1 < len(starts) else s + 6 * beat
    e = min(e, s + 8 * beat, t[-1] - 1); i0, i1 = int(s * SR), int(e * SR)
    pitch[i0:i1] = m
    tt = np.arange(i1 - i0) / SR; rel = (e - s) - tt
    amp[i0:i1] = np.maximum(amp[i0:i1], np.minimum(1, tt / .25) * np.clip(rel / .8, 0, 1) ** .7)
valid = ~np.isnan(pitch)
if valid.any():
    pitch = np.interp(t, t[valid], pitch[valid])               # hold the last note between notes
    glide = int(.12 * SR); c_ = np.cumsum(np.pad(pitch, (glide, 0), 'edge')); pitch = (c_[glide:] - c_[:-glide])[:T] / glide
    vib = .15 * np.clip(amp, 0, 1) * np.sin(2 * np.pi * 5.3 * t)
    fq = hz(pitch + vib)
    ph = 2 * np.pi * np.cumsum(fq) / SR
    x = .55 * np.sin(ph) + .25 * np.sin(2 * ph) * .5 + .3 * saw(fq)
    x = sweep(x, 900 + 2200 * amp, 1.2) * amp
    for gain, d, pan in ((.11, 0, .5), (.06, beat * .75, .15), (.045, beat * 1.5, .85), (.03, beat * 2.25, .3)):
        add(np.concatenate([np.zeros(int(d * SR)), x[:T - int(d * SR)]]), pan, gain)
lead_dry = x if valid.any() else np.zeros(T)

report('lead')
# ---------------------------------------------------------------- rhythm box
drum_in = arp_in + 4 * bar
dr = np.zeros(T)
kick = lambda L: np.sin(2 * np.pi * np.cumsum(45 + 70 * np.exp(-np.arange(L) / SR / .03)) / SR) * np.exp(-np.arange(L) / SR / .22)
hat = lambda L: np.diff(rng.standard_normal(L + 1)) * np.exp(-np.arange(L) / SR / .025)
snr = lambda L: sweep(rng.standard_normal(L), 1800, .8, 'bp') * np.exp(-np.arange(L) / SR / .09)
i = 0
while drum_in + i * step < t[-1] - 2 * bar:
    s0 = drum_in + i * step; i0 = int(s0 * SR); g = min(1, (s0 - drum_in) / (2 * bar))
    pos = i % 16
    def put(sig, gain):
        j1 = min(T, i0 + len(sig)); dr[i0:j1] += gain * g * sig[:j1 - i0]
    if pos in (0, 8, 10): put(kick(int(.4 * SR)), .9)
    if pos in (4, 12): put(snr(int(.3 * SR)), .35)
    put(hat(int(.08 * SR)), .12 if pos % 2 else .2)
    i += 1
add(dr * np.clip((t[-1] - 2 * bar - t) / bar, 0, 1), .5, .2)

report('drums')
# ---------------------------------------------------------------- hall reverb, master
L = int(SR * 4.5); ir_t = np.arange(L) / SR
for c in range(2):
    ir = lfilter(*biquad(3500, .7, 'lp'), rng.standard_normal(L)) * np.exp(-ir_t * 1.5)
    ir[:int(.02 * SR)] = 0; ir /= np.sqrt((ir ** 2).sum())
    out[:, c] = .8 * out[:, c] + .38 * fftconvolve(out[:, c], ir)[:T]
out *= np.minimum(1, np.minimum(t / 3, (t[-1] - t) / 4))[:, None]
out = np.tanh(1.2 * out / np.percentile(np.abs(out), 99.95)) * .9
pcm = (out * 32767).astype('<i2')
wav = sys.argv[6] if len(sys.argv) > 6 else sys.argv[5] + '.wav'
with wave.open(wav, 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
print(f'audio {T / SR:.1f} s, arpeggio from {arp_in:.1f} s, drums from {drum_in:.1f} s, lead notes {len(starts)} -> {wav}')
cmd = ['gst-launch-1.0', '-q', 'mp4mux', 'name=m', 'faststart=true', '!', 'filesink', 'location=' + sys.argv[5],
       'filesrc', 'location=' + sys.argv[4], '!', 'qtdemux', '!', 'h264parse', '!', 'queue', '!', 'm.',
       'filesrc', 'location=' + wav, '!', 'wavparse', '!', 'audioconvert', '!', 'voaacenc', 'bitrate=192000', '!', 'aacparse', '!', 'queue', '!', 'm.']
sys.exit(subprocess.call(cmd))

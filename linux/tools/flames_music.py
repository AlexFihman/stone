# flames_music.py RAW PIXELS WINDOW video.mp4 out.mp4 [out.wav]: music made from the
# stone_zoom data and added to the flames video (zoom_video.py output).
#  - pads in D minor (Dm Bb F C ...) whose voices follow where the points are:
#    low voice = outer part (Spears), middle = Moths/Crown, high = Bird ring
#  - bells when the picture flickers; pitch from the angle where it changes most,
#    pan from its height, loudness from how much changes
#  - crackle while the slices are only a few scattered points
import sys, subprocess, numpy as np
from scipy.signal import fftconvolve

P, W = int(sys.argv[2]), int(sys.argv[3]); HW = P // 2
F = __import__('os').path.getsize(sys.argv[1]) // (4 * P * HW)
a = np.memmap(sys.argv[1], np.float32, 'r', shape=(F, P, HW))
FR, SR = 30, 44100
N = F - W + 1                                   # video frames
spf = SR // FR

# --- features per bin: points in 3 radial bands, and a 4x downsampled image
sc = .95 * P / .874; cy0 = P / 2 + sc * -.03     # star centre row
yy, xx = np.mgrid[0:P, 0:HW]
r = np.hypot(xx, yy - cy0) / (P / 2)
bands = [r < .32, (r >= .32) & (r < .62), r >= .62]   # Bird ring, Moths/Crown, Spears
band = np.zeros((F, 3)); small = np.zeros((F, P // 4, HW // 4), np.float32)
for b in range(F):
    x = np.asarray(a[b])
    band[b] = [x[m].sum() for m in bands]
    small[b] = x.reshape(P // 4, 4, HW // 4, 4).sum((1, 3))
cs = lambda v: np.cumsum(np.concatenate([np.zeros((1,) + v.shape[1:]), v]), 0)
bw = (cs(band)[W:] - cs(band)[:-W])[:N]          # window sums per frame
tot = bw.sum(1) + 1e-9; frac = bw / tot[:, None]
sw = cs(small); img = lambda q: (sw[q + W] - sw[q])
sy, sx = np.mgrid[0:P // 4, 0:HW // 4]; sy = sy * 4 + 2 - cy0; sx = sx * 4 + 2
flick = np.zeros(N); ang = np.zeros(N); hgt = np.zeros(N)
for q in range(N - W):
    A, B = img(q), img(q + W); A /= A.sum() + 1e-9; B /= B.sum() + 1e-9
    d = np.abs(B - A); flick[q] = d.sum() / 2      # 0 = same, 1 = nothing shared
    w = d.sum() + 1e-12
    ang[q] = np.arctan2((d * sx).sum() / w, -(d * sy).sum() / w)   # 0 = up, pi = down
    hgt[q] = -(d * sy).sum() / w / (P / 2)
flick[N - W:] = flick[N - W - 1]; ang[N - W:] = ang[N - W - 1]; hgt[N - W:] = hgt[N - W - 1]
smooth = lambda v, k: np.convolve(np.pad(v, (k, k), 'edge'), np.ones(2 * k + 1) / (2 * k + 1), 'valid')
print('points per frame', np.percentile(tot, [0, 50, 100]).astype(int), 'flicker', np.percentile(flick, [5, 50, 95]).round(3))

# --- synthesis
T = N * spf; t = np.arange(T) / SR
fr_t = np.arange(N) / FR
up = lambda v: np.interp(t, fr_t, v)
hz = lambda m: 440 * 2 ** ((m - 69) / 12)
out = np.zeros((T, 2))

# chords: i - VI - III - VII in D minor, one chord per ~10 s, glide between
chords = [[50, 57, 62, 65, 69], [46, 53, 58, 62, 65], [41, 53, 57, 60, 65], [48, 55, 60, 64, 67]]
nch = int(np.ceil(T / SR / 10.3)); seq = np.array([chords[i % 4] for i in range(nch + 1)], float)
pos = t / (T / SR / nch)
k = np.minimum(np.floor(pos).astype(int), nch); fpos = pos - np.floor(pos)
g = np.clip((fpos - .85) / .15, 0, 1); g = g * g * (3 - 2 * g)
notes = seq[k] * (1 - g[:, None]) + seq[np.minimum(k + 1, nch)] * g[:, None]   # T x 5 midi
lvl = [smooth(frac[:, 2], 15), smooth(frac[:, 1], 15), smooth(frac[:, 0], 15)]  # low, mid, high voices
voice_of = [0, 0, 1, 1, 2]
rng = np.random.default_rng(260)
for v in range(5):
    f = hz(notes[:, v] - (12 if v < 2 else 0))
    amp = up(lvl[voice_of[v]]) ** .7 * (.22 if v < 2 else .14)
    for det, pan in ((-.06, .25), (.06, .75)):       # two detuned copies, left/right
        ph = 2 * np.pi * np.cumsum(f * 2 ** (det / 12)) / SR + rng.uniform(0, 6.3)
        s = np.sin(ph) + .35 * np.sin(2 * ph) + .12 * np.sin(3 * ph)
        s *= amp * (1 + .15 * np.sin(2 * np.pi * (.07 + .03 * v) * t + v))   # slow breathing
        out[:, 0] += s * (1 - pan); out[:, 1] += s * pan

# bells: D minor pentatonic over 2.5 octaves, angle around the star -> pitch
scale = np.array([62, 65, 67, 69, 72, 74, 77, 79, 81, 84, 86, 89, 91])
fl = flick - smooth(flick, 45)                    # flicker above its local level
thr = np.percentile(fl, 93)
last = -99; nb = 0
for q in range(N):
    if fl[q] > thr and q - last >= 14:
        last = q
        m = scale[int(np.clip(abs(ang[q]) / np.pi, 0, .999) * len(scale))]
        f0 = hz(m); L = int(SR * 2.5); tt = np.arange(L) / SR
        env = np.exp(-tt * 2.2) * np.minimum(1, tt * 400)
        s = env * (np.sin(2 * np.pi * f0 * tt) + .4 * np.sin(2 * np.pi * f0 * 2.76 * tt) * np.exp(-tt * 3)
                   + .08 * np.sin(2 * np.pi * f0 * 5.4 * tt) * np.exp(-tt * 8))
        loud = .07 * min(1.3, (fl[q] - thr) / (abs(thr) + 1e-9) + .5); nb += 1
        pan = np.clip(.5 + .8 * hgt[q], .1, .9)
        i0 = q * spf; i1 = min(T, i0 + L)
        out[i0:i1, 0] += loud * (1 - pan) * s[:i1 - i0]; out[i0:i1, 1] += loud * pan * s[:i1 - i0]

print('bells', nb)
# crackle while the slices are sparse (few points per frame)
dens = up(np.clip((4.3 - np.log10(tot + 1)) / 3, 0, 1)) ** 1.5   # gone at ~20,000 points
clicks = (rng.random(T) < dens * 0.004) * rng.choice([-1, 1], T)
crack = fftconvolve(clicks, np.exp(-np.arange(200) / 30) * np.sin(np.arange(200) * 1.3), 'full')[:T]
out += .07 * crack[:, None] * np.array([.6, .4]) + .07 * np.roll(crack, 331)[:, None] * np.array([.4, .6])

# reverb: decaying noise, separate for each ear
L = int(SR * 3.2); ir_t = np.arange(L) / SR
for c in range(2):
    ir = rng.standard_normal(L) * np.exp(-ir_t * 2.3); ir[0] = 0; ir /= np.sqrt((ir ** 2).sum())
    out[:, c] = .75 * out[:, c] + .45 * fftconvolve(out[:, c], ir)[:T]

# fades, gentle limiter, normalise
fade = np.minimum(1, np.minimum(t / 2.5, (t[-1] - t) / 3.5))
out *= fade[:, None]
out = np.tanh(1.4 * out / np.percentile(np.abs(out), 99.9)) * .89
pcm = (out * 32767).astype('<i2')

wav = sys.argv[6] if len(sys.argv) > 6 else sys.argv[5] + '.wav'
import wave
with wave.open(wav, 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
print('audio', T / SR, 's ->', wav)
cmd = ['gst-launch-1.0', '-q', 'mp4mux', 'name=m', 'faststart=true', '!', 'filesink', 'location=' + sys.argv[5],
       'filesrc', 'location=' + sys.argv[4], '!', 'qtdemux', '!', 'h264parse', '!', 'queue', '!', 'm.',
       'filesrc', 'location=' + wav, '!', 'wavparse', '!', 'audioconvert', '!', 'voaacenc', 'bitrate=192000', '!', 'aacparse', '!', 'queue', '!', 'm.']
sys.exit(subprocess.call(cmd))

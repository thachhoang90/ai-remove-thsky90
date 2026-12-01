"""Video pipeline: detect the static sparkle over many frames, then remove it
frame by frame directly on the decoded Y/U/V planes (the rest of the picture is
passed through untouched apart from the final re-encode)."""
from __future__ import annotations

import os
import tempfile
import threading

import cv2
import numpy as np

from . import engine as E
from .ffmpeg_tools import ffmpeg_path, popen, probe, run, encoders, VideoInfo

VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".avi", ".webm", ".wmv", ".mkv")


class Cancelled(Exception):
    pass


# --------------------------------------------------------------------------
# Frame access
# --------------------------------------------------------------------------

def _dims(info: VideoInfo):
    w, h = info.width, info.height
    if abs(info.rotation) % 180 == 90:
        w, h = h, w
    return w, h


def _split_yuv(buf: bytes, w: int, h: int):
    cw, ch = (w + 1) // 2, (h + 1) // 2
    a = np.frombuffer(buf, np.uint8)
    y = a[:w * h].reshape(h, w)
    u = a[w * h:w * h + cw * ch].reshape(ch, cw)
    v = a[w * h + cw * ch:w * h + 2 * cw * ch].reshape(ch, cw)
    return y, u, v


def _frame_bytes(w, h):
    return w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2)


def grab_yuv(path: str, t: float, info: VideoInfo | None = None):
    info = info or probe(path)
    w, h = _dims(info)
    p = run([ffmpeg_path(), "-v", "error", "-ss", "%.3f" % max(0.0, t), "-i", path,
             "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
            capture_output=True)
    n = _frame_bytes(w, h)
    if len(p.stdout) < n:
        p = run([ffmpeg_path(), "-v", "error", "-i", path, "-frames:v", "1",
                 "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True)
        if len(p.stdout) < n:
            raise RuntimeError("Không đọc được khung hình video")
    y, u, v = _split_yuv(p.stdout[:n], w, h)
    return y.copy(), u.copy(), v.copy()


def yuv_to_rgb(y, u, v, full_range=False):
    h, w = y.shape
    uu = cv2.resize(u, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) - 128
    vv = cv2.resize(v, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) - 128
    yy = y.astype(np.float32)
    if not full_range:
        yy = (yy - 16) * (255 / 219)
        uu *= 255 / 224
        vv *= 255 / 224
    r = yy + 1.402 * vv
    g = yy - 0.344136 * uu - 0.714136 * vv
    b = yy + 1.772 * uu
    return np.clip(np.stack([r, g, b], -1), 0, 255).astype(np.uint8)


def rgb_to_yuv(rgb: np.ndarray, full_range=False):
    """Exact inverse of ``yuv_to_rgb`` (float planes at full resolution)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    yy = 0.299 * r + 0.587 * g + 0.114 * b
    uu = (b - yy) / 1.772
    vv = (r - yy) / 1.402
    if not full_range:
        return 16 + yy * (219 / 255), 128 + uu * (224 / 255), 128 + vv * (224 / 255)
    return yy, 128 + uu, 128 + vv


def _snap_native(geo: E.Geometry, W: int, H: int) -> bool:
    """Clips straight from Veo/Gemini carry the logo on whole pixels at one of
    the known placements; use that exact geometry when the fit lands on it."""
    for sz, mg in ((48.0, 96.0), (48.0, 72.0), (48.0, 32.0), (96.0, 64.0)):
        nx, ny = W - mg - sz, H - mg - sz
        if abs(geo.x - nx) <= 1.5 and abs(geo.y - ny) <= 1.5 and abs(geo.size - sz) <= 0.04 * sz:
            geo.x, geo.y, geo.size, geo.sharp = float(nx), float(ny), float(sz), 0.0
            return True
    return False


def grab_rgb(path: str, t: float, info: VideoInfo | None = None):
    info = info or probe(path)
    y, u, v = grab_yuv(path, t, info)
    return yuv_to_rgb(y, u, v, info.color_range == "pc")


def sample_frames(path: str, info: VideoInfo, n: int = 16, cancel=None):
    """Return ``n`` frames (Y, U, V) spread over the clip."""
    w, h = _dims(info)
    dur = max(info.duration, 0.04)
    out = []
    if dur <= 75:
        # one sequential decode, keep evenly spaced frames
        total = max(1, info.frames)
        step = max(1, total // n)
        fb = _frame_bytes(w, h)
        proc = popen([ffmpeg_path(), "-v", "error", "-i", path, "-an",
                      "-vf", "select='not(mod(n\\,%d))'" % step, "-fps_mode", "passthrough",
                      "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                     stdout=__import__("subprocess").PIPE,
                     stderr=__import__("subprocess").DEVNULL)
        try:
            while len(out) < n * 2:
                if cancel and cancel():
                    raise Cancelled()
                buf = proc.stdout.read(fb)
                if not buf or len(buf) < fb:
                    break
                y, u, v = _split_yuv(buf, w, h)
                out.append((y.copy(), u.copy(), v.copy()))
        finally:
            proc.stdout.close()
            proc.kill()
            proc.wait()
        if len(out) > n:
            idx = np.linspace(0, len(out) - 1, n).round().astype(int)
            out = [out[i] for i in idx]
    if not out:
        for t in np.linspace(dur * 0.04, dur * 0.96, n):
            if cancel and cancel():
                raise Cancelled()
            try:
                out.append(grab_yuv(path, float(t), info))
            except Exception:
                pass
    if not out:
        raise RuntimeError("Không đọc được khung hình video")
    return out


# --------------------------------------------------------------------------
# Detection over many frames
# --------------------------------------------------------------------------

def _white_y(info: VideoInfo) -> float:
    return 255.0 if info.color_range == "pc" else 235.0


def detect_video(frames, info: VideoInfo, opts: E.Options | None = None) -> E.Geometry:
    opts = opts or E.Options()
    Ys = [f[0].astype(np.float32) for f in frames]
    H, W = Ys[0].shape
    prior = None
    if opts.mode == "manual" and opts.manual_box:
        bx, by, bw, bh = opts.manual_box
        s = float(min(bw, bh))
        prior = (bx + (bw - s) / 2, by + (bh - s) / 2, s)
    # accumulate NCC maps: a static logo adds up, moving content averages out
    if prior is not None:
        px, py, ps = prior
        m = max(6, int(ps * 0.35))
        roi = (max(0, int(px - m)), max(0, int(py - m)),
               min(W, int(px + ps + m)) - max(0, int(px - m)),
               min(H, int(py + ps + m)) - max(0, int(py - m)))
        sizes = range(max(8, int(ps * 0.7)), int(ps * 1.3) + 2)
    else:
        roi = E.corner_roi(W, H)
        smax = min(int(min(roi[2], roi[3]) * 0.8), max(140, int(min(W, H) * 0.12)))
        sizes = range(16, smax + 1, 2)
    Yd = Ys if len(Ys) <= 16 else [Ys[i] for i in np.linspace(0, len(Ys) - 1, 16).round().astype(int)]
    acc = {}
    for y in Yd:
        for s, r in E.ncc_maps(y, sizes, roi).items():
            r = np.nan_to_num(r, nan=0.0)
            acc[s] = r if s not in acc else acc[s] + r
    best = (-1.0, 0, 0, 0)
    for s, r in acc.items():
        _, mx, _, loc = cv2.minMaxLoc(r)
        mx /= len(Yd)
        if mx > best[0]:
            best = (float(mx), s, roi[0] + loc[0], roi[1] + loc[1])
    if prior is None and best[1]:
        s0 = best[1]
        acc2 = {}
        for y in Yd:
            for s, r in E.ncc_maps(y, range(max(16, s0 - 2), s0 + 3), roi).items():
                r = np.nan_to_num(r, nan=0.0)
                acc2[s] = r if s not in acc2 else acc2[s] + r
        for s, r in acc2.items():
            _, mx, _, loc = cv2.minMaxLoc(r)
            mx /= len(Yd)
            if mx > best[0]:
                best = (float(mx), s, roi[0] + loc[0], roi[1] + loc[1])
    score, s, x, y = best
    if s == 0:
        if prior:
            return E.Geometry(*prior, found=False, note="manual-no-match")
        return E.Geometry(0, 0, 0, note="not-found")
    if prior is None and score < 0.25:
        return E.Geometry(x, y, s, score=score, found=False, note="low-score")
    # refine on the frames where the logo is most visible: dark and flat
    # surroundings (texture behind the logo only adds noise to the fit)
    wy = _white_y(info)
    m = max(6, int(s * 0.25))
    bx0, by0 = max(0, int(x) - m), max(0, int(y) - m)
    A0 = E.render_alpha(E.Templates.get().template("v1"), x, y, s, bx0, by0,
                        min(W, int(x + s) + m) - bx0, min(H, int(y + s) + m) - by0)
    rank = []
    for i, yy in enumerate(Ys):
        sub = yy[by0:by0 + A0.shape[0], bx0:bx0 + A0.shape[1]]
        rough = E.ring_roughness(sub, A0 > 0.01)
        contrast = wy - float(np.median(sub))
        rank.append((contrast / (1.0 + rough) ** 2, i))
    rank.sort(reverse=True)
    pick = [Ys[i] for q, i in rank[:8] if q > 0] or [Ys[rank[0][1]]]
    geo = E.fit_geometry(pick, (x, y, s), wy, W, H, score)
    geo.extra_frames = len(pick)
    if geo.found:
        _snap_native(geo, W, H)
    # v3.2: frames are restored in RGB with the still-image method (see
    # FrameRemover); the Y-plane alpha calibration is only used on request
    if geo.found and opts.extra.get("calibrate", False):
        cal = calibrate_alpha(Ys, geo, wy, W, H)
        if cal is not None:
            geo.calib = cal
            geo.note = "ok+calib"
            geo.chroma_blur = 0.0  # the measured map already holds the codec blur
    if prior is not None and not geo.found:
        geo.x, geo.y, geo.size = prior
        geo.note = "manual-inpaint"
    if geo.found and getattr(geo, "calib", None) is None:
        geo.chroma_blur = _fit_chroma(frames, geo)
    return geo


def _boxes(geo: E.Geometry, W: int, H: int):
    margin = max(4, int(geo.size * 0.25))
    bx, by, bw, bh = E._box_with_margin(geo.x, geo.y, geo.size, W, H, margin)
    # align to even coordinates so chroma maps 2:1
    ex, ey = bx + bw, by + bh
    bx -= bx % 2
    by -= by % 2
    ex = min(W, ex + (ex % 2))
    ey = min(H, ey + (ey % 2))
    return bx, by, ex - bx, ey - by


def _chroma_alpha(a, blur):
    h, w = a.shape
    ac = cv2.resize(a, ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
    if blur > 0:
        ac = cv2.GaussianBlur(ac, (0, 0), blur)
    return ac


def _fit_chroma(frames, geo):
    H, W = frames[0][0].shape
    bx, by, bw, bh = _boxes(geo, W, H)
    a = E.alpha_for(geo, bx, by, bw, bh)
    best = None
    for blur in (0.0, 0.4, 0.7, 1.0):
        ac = np.clip(_chroma_alpha(a, blur), 0, 0.95)
        wmask = (cv2.dilate((ac > 0.005).astype(np.uint8), np.ones((3, 3), np.uint8))).astype(np.float32)
        e = 0.0
        for _, u, v in frames[:10]:
            for c in (u, v):
                p = c[by // 2:by // 2 + ac.shape[0], bx // 2:bx // 2 + ac.shape[1]].astype(np.float32)
                if p.shape != ac.shape:
                    continue
                e += E._grad_energy((p - ac * 128.0) / (1 - ac), wmask)
        if best is None or e < best[0]:
            best = (e, blur)
    return float(best[1])


# --------------------------------------------------------------------------
# Per-frame removal
# --------------------------------------------------------------------------

def _wmedian(stack: np.ndarray, wts: np.ndarray) -> np.ndarray:
    idx = np.argsort(stack, axis=0)
    sv = np.take_along_axis(stack, idx, 0)
    sw = np.take_along_axis(wts, idx, 0)
    cw = np.cumsum(sw, 0)
    half = cw[-1] / 2.0
    pos = (cw >= half[None]).argmax(0)
    return np.take_along_axis(sv, pos[None], 0)[0]


def calibrate_alpha(Ys, geo: E.Geometry, white: float, W: int, H: int):
    """Measure the real alpha map of the logo from the clip itself.

    For every frame the background under the logo is predicted by a smooth
    (harmonic) continuation of its surroundings; ``(I - B) / (white - B)``
    is then a per-pixel alpha sample.  A weighted median over many frames
    (weights favour flat, dark surroundings) gives a map that already
    contains the codec's blur and the exact opacity of this video."""
    box = _boxes(geo, W, H)
    bx, by, bw, bh = box
    model = E.alpha_for(geo, bx, by, bw, bh)
    sup = model > 0.004
    if sup.sum() < 20:
        return None
    mask = cv2.dilate(sup.astype(np.uint8), np.ones((5, 5), np.uint8))
    inner = cv2.erode((model > model.max() * 0.6).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    prep = []
    for Y in Ys:
        P = Y[by:by + bh, bx:bx + bw].astype(np.float32)
        if P.shape != model.shape:
            continue
        rough = E.ring_roughness(P, sup)
        tr = 1.0 / (1.0 + (rough / 2.5) ** 2)
        if tr < 0.15:
            continue
        B = E.harmonic_fill(P, mask, 300)
        prep.append((P, B, tr, rough))
    level = white
    stack, wts, trs = [], [], []
    for P, B, tr, _ in prep:
        con = np.maximum(level - B, 1.0)
        stack.append((P - B) / con)
        wts.append(tr * np.clip(con / 110.0, 0, 1) ** 2 + 1e-6)
        trs.append(tr * float(np.clip(np.median(con[sup]) / 110.0, 0, 1)))
    if len(stack) < 3 or sum(trs) < 1.5:
        return None
    a = _wmedian(np.array(stack), np.array(wts))
    a = np.clip(a, 0, 0.9)
    a[mask == 0] = 0
    inner = model > model.max() * 0.6
    if inner.sum() < 10:
        return None
    ratio = float(np.median(a[inner] / np.maximum(model[inner], 1e-4)))
    if not (0.5 < ratio < 2.0):
        return None
    scaled = model * ratio
    corr = np.corrcoef(a[mask > 0], scaled[mask > 0])[0, 1]
    if not np.isfinite(corr) or corr < 0.85:
        return None
    # trust the measurement where it is well supported, the model elsewhere
    support_w = np.clip(np.sum(np.array(wts), 0) / 2.0, 0, 1)
    out = support_w * a + (1 - support_w) * scaled
    out[mask == 0] = 0
    geo.strength *= ratio  # keep the reported strength meaningful
    return (box, out.astype(np.float32))


class FrameRemover:
    """Removes the logo from one decoded frame (planes Y, U, V are edited in place).

    v3.2: the patch around the logo is converted to RGB and restored with the
    still-image method (``restore.remove``: exact reverse blend with the
    calibrated sparkle shape, interior aligned with its surroundings, guarded
    outline clean-up), then written back to Y/U/V - only inside the logo.
    On the sample clips this leaves no faint star / cross / edge marks, which
    the former Y-plane method (alpha map averaged over the clip) did."""

    def __init__(self, geo: E.Geometry, W: int, H: int, white_y: float,
                 method: str = "alpha", seam: float = 1.0, full_range: bool = False):
        from . import detect as D
        self.geo = geo
        self.box = _boxes(geo, W, H)
        bx, by, bw, bh = self.box
        self.white_y = white_y
        self.full = full_range
        self.method = "inpaint" if (method == "inpaint" or not geo.found) else "alpha"
        self.seam = seam
        if self.method == "alpha":
            m = max(16, int(geo.size * 0.5))
            x0, y0 = max(0, int(geo.x) - m), max(0, int(geo.y) - m)
            x0, y0 = x0 - x0 % 2, y0 - y0 % 2
            x1, y1 = min(W, int(geo.x + geo.size) + m + 1), min(H, int(geo.y + geo.size) + m + 1)
            x1, y1 = x1 - (x1 - x0) % 2, y1 - (y1 - y0) % 2
            self.rbox = (x0, y0, x1 - x0, y1 - y0)
            self.local = (geo.x - x0, geo.y - y0, geo.size)
            # strength Gemini uses on this placement (frames are kept close to it)
            k0 = D.NOMINAL_K.get(D.prior_ratio(geo.x, geo.y, geo.size, W, H))
            self.k0 = float(k0 if k0 is not None else np.clip(geo.strength, 0.3, 1.3))
            T = E.render_alpha(E.Templates.get().variants["v1"], geo.x, geo.y, geo.size, *self.rbox)
            self.A_tpl = T
            self.A_vote = T
            self.pl = D.plateau_of("v1")
            self.eblur = 0.0                       # extra softness of the logo edge (measured, v3.5)
            self.d_vote = D.stride_for(geo.size)
            self.beta = 0.0                        # edge sharpness (measured, v3.5)
            self.white = 255.0                     # RGB level the logo blends to (measured, v3.5)
            self.white_rgb = (255.0, 255.0, 255.0)
            self.mask = cv2.dilate((T > 0.002).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            self.mask_c = cv2.resize(self.mask.astype(np.uint8), (self.rbox[2] // 2, self.rbox[3] // 2),
                                     interpolation=cv2.INTER_AREA) > 0
        else:
            T = E.Templates.get().variants["v1"]
            a = E.render_alpha(T, geo.x, geo.y, geo.size, bx, by, bw, bh)
            k = max(1, int(round(geo.size * 0.06)))
            m = cv2.dilate((a > 0.02).astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8))
            self.mask = m
            self.mask_c = (cv2.resize(m, ((bw + 1) // 2, (bh + 1) // 2),
                                      interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
            self.rad = max(3, int(geo.size * 0.12))

    def patch_rgb(self, y, u, v) -> np.ndarray:
        x0, y0, w, h = self.rbox
        return yuv_to_rgb(y[y0:y0 + h, x0:x0 + w], u[y0 // 2:(y0 + h) // 2, x0 // 2:(x0 + w) // 2],
                          v[y0 // 2:(y0 + h) // 2, x0 // 2:(x0 + w) // 2], self.full)

    def strength(self, rgb: np.ndarray):
        """Logo strength on one frame (outline vote on the RGB patch, with the
        measured white level) and how much the frame can be trusted."""
        from . import detect as D
        lx, ly, s = self.local
        v = D.vote(D.planes_of(rgb), self.A_vote, self.d_vote, white=self.white,
                   center=(lx + s / 2.0, ly + s / 2.0))
        return (float(v.k), float(v.inlier)) if v.n >= 60 else (float("nan"), 0.0)

    def _deep_index(self):
        """Index pairs (p deep inside the flat part of the logo, q clearly
        outside it, d = 6-12 px apart along 8 directions), plus one more pixel
        on each side to check that the picture is calm there.  Computed once."""
        if getattr(self, "_didx", None) is not None:
            return self._didx
        from . import detect as D
        T = self.A_tpl
        h, w = T.shape
        am = float(T.max())
        deep = cv2.erode((T >= 0.9 * am).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        far = cv2.dilate((T > 0.002).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
        Y, X = np.nonzero(deep)
        P, Q, P2, Q2 = [], [], [], []
        for uy, ux in D.DIRS:
            for sg in (1, -1):
                ey, ex = uy * sg, ux * sg
                for d in (6, 8, 10, 12):
                    yq, xq, yq2, xq2 = Y + d * ey, X + d * ex, Y + (d + 2) * ey, X + (d + 2) * ex
                    yp2, xp2 = Y - 2 * ey, X - 2 * ex
                    ok = ((yq2 >= 0) & (yq2 < h) & (xq2 >= 0) & (xq2 < w) & (yp2 >= 0) & (yp2 < h)
                          & (xp2 >= 0) & (xp2 < w))
                    ok[ok] &= far[yq[ok], xq[ok]] & far[yq2[ok], xq2[ok]]
                    P.append(Y[ok] * w + X[ok]); Q.append(yq[ok] * w + xq[ok])
                    P2.append(yp2[ok] * w + xp2[ok]); Q2.append(yq2[ok] * w + xq2[ok])
        cat = np.concatenate
        self._didx = (cat(P), cat(Q), cat(P2), cat(Q2), T.ravel()[cat(P)])
        return self._didx

    def _plateau_pairs(self, P):
        """Calm (inside, outside) pixel pairs from the flat interior of the logo:
        (luma outside, (luma inside - outside) / A, the same per RGB channel,
        RGB outside).  They obey  (I_in - I_out) / A = k * (white - I_out)
        and - unlike the outline vote - do not depend on how soft the logo
        edge is in the video (codec), so they give the true strength."""
        ip_, iq_, ip2_, iq2_, ap = self._deep_index()
        F = P.reshape(-1, 3).astype(np.float32)
        L = 0.299 * F[:, 0] + 0.587 * F[:, 1] + 0.114 * F[:, 2]
        lp, lq = L[ip_], L[iq_]
        ok = (np.abs(lq - L[iq2_]) < 6) & (np.abs(lp - L[ip2_]) < 6)
        a = ap[ok]
        return (lq[ok], (lp[ok] - lq[ok]) / a,
                (F[ip_[ok]] - F[iq_[ok]]) / a[:, None], F[iq_[ok]])

    def set_white(self, crops) -> None:
        """Measure the level the logo blends towards from patches of the clip.

        The plateau pairs follow a straight line over the different
        backgrounds of the clip whose zero crossing is the white level.  Veo /
        Gemini clips blend to ~248-253 rather than 255; assuming 255 leaves a
        faint mark whose strength depends on how bright the background is
        (edges of buttons, text...).  250 is used without enough evidence."""
        parts = [self._plateau_pairs(P) for P in crops]
        x = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0)
        y = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0)
        self.white, self.white_rgb = 250.0, (250.0, 250.0, 250.0)
        if len(x) < 150 or np.percentile(x, 95) - np.percentile(x, 5) < 60 or np.percentile(x, 95) < 120:
            return
        A = np.vstack([x, np.ones_like(x)]).T
        wts = np.ones_like(x)
        for _ in range(15):                        # robust (IRLS) straight-line fit
            c = np.linalg.lstsq(A * wts[:, None], y * wts, rcond=None)[0]
            r = y - A @ c
            sd = 1.4826 * float(np.median(np.abs(r))) + 1e-3
            wts = 1.0 / np.maximum(np.abs(r) / (2 * sd), 1.0)
        k = -float(c[0])
        if not (0.15 < k < 1.6):
            return
        wl = float(c[1]) / k
        if not (238.0 <= wl <= 262.0):
            return
        dif = np.concatenate([p[2] for p in parts])
        out = np.concatenate([p[3] for p in parts])
        good = wts > 0.5
        wc = [float(np.median(dif[good, i] / k + out[good, i])) for i in range(3)]
        self.white = wl
        self.white_rgb = tuple(float(np.clip(v, wl - 4, wl + 4)) for v in wc)

    def _edge_alpha(self, beta: float, blur: float):
        A = self.A_tpl
        if beta:
            A = np.maximum(A + beta * (A - cv2.GaussianBlur(A, (0, 0), E.SHARP_SIGMA)), 0.0)
        if blur > 0:
            A = cv2.GaussianBlur(A, (0, 0), blur)
        return A

    def fit_edge(self, crops) -> None:
        """Edge softness of the logo in this clip (v3.5).

        The outline vote measures the strength from the step across the logo
        edge, the plateau pairs from the flat interior.  With the right edge
        model both agree; with a template edge that is sharper than the logo
        in the video, the vote reads ~10 % low and a dull star stays behind
        (too soft: the opposite).  The model whose vote matches the plateau
        strength best, frame by frame, is used for this clip."""
        from . import detect as D
        lx, ly, s = self.local
        c = (lx + s / 2.0, ly + s / 2.0)
        # neighbouring frames share the opacity: pool their plateau pairs
        chunks = []
        for i in range(0, len(crops), 8):
            part = crops[i:i + 8]
            pp = [self._plateau_pairs(P) for P in part]
            x = np.concatenate([q[0] for q in pp])
            y = np.concatenate([q[1] for q in pp])
            if len(x) < 25:
                continue
            kp = float(np.median(y / np.maximum(self.white - x, 8.0)))
            if 0.15 < kp < 1.8:
                chunks.append(([D.planes_of(P) for P in part[::2]], kp))
        if len(chunks) < 4:
            return
        chunks = chunks[::max(1, len(chunks) // 24)]
        best = None
        for beta, blur in ((0.6, 0.0), (0.3, 0.0), (0.0, 0.0), (0.0, 0.35), (0.0, 0.6), (0.0, 0.85), (0.0, 1.1)):
            A = self._edge_alpha(beta, blur)
            ratios = []
            for plist, kp in chunks:
                ks = []
                for pls in plist:
                    v = D.vote(pls, A, self.d_vote, white=self.white, center=c)
                    if v.n >= 60 and v.inlier >= 0.3 and np.isfinite(v.k) and v.k > 0.05:
                        ks.append(v.k)
                if ks:
                    ratios.append(float(np.median(ks)) / kp)
            if len(ratios) >= 4:
                err = abs(np.log(float(np.median(ratios))))
                if best is None or err < best[0] - 0.005:
                    best = (err, beta, blur, A)
        if best is not None:
            _, self.beta, self.eblur, self.A_vote = best

    def restore_patch(self, rgb: np.ndarray, k: float) -> np.ndarray:
        """RGB patch around the logo -> restored patch (uint8)."""
        from . import restore as R
        lx, ly, s = self.local
        g = E.Geometry(lx, ly, s, strength=float(k), variant="v1", sharp=float(self.beta), found=True)
        A, eb = self.alpha_for(k)
        out = R.remove(rgb, g, self.seam, white=self.white_rgb, edge_blur=eb, alpha=A)
        out = self._match_grain(out, k)
        return self._smooth_band(out)

    def _band_masks(self):
        if getattr(self, "_bands", None) is None:
            from . import restore as R
            _, seam, _, _ = R.seam_regions(self.A_tpl, self.pl)
            band = cv2.GaussianBlur(cv2.dilate(seam, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 0.8)
            ring = ((cv2.dilate(seam, np.ones((13, 13), np.uint8)) > 0) & ~(cv2.dilate(seam, np.ones((5, 5), np.uint8)) > 0)
                    & (self.A_tpl < 0.002))
            self._bands = (np.clip(band, 0, 1), seam > 0, ring)
        return self._bands

    def _smooth_band(self, out: np.ndarray) -> np.ndarray:
        """v3.6: the encoder of the original clip leaves ringing around the sharp
        logo edge; the reverse blend amplifies it and a faint, "busy" outline
        can stay visible in some scenes.  Where the clip shows that (see
        tune_band) the thin outline band gets an edge-preserving smoothing."""
        w = getattr(self, "band_w", 0.0)
        if w <= 0:
            return out
        band = self._band_masks()[0]
        if band.shape != out.shape[:2]:
            return out
        sm = cv2.bilateralFilter(out, 5, 14.0, 1.5).astype(np.float32)
        wt = (band * w)[..., None]
        return np.clip(out.astype(np.float32) * (1 - wt) + sm * wt + 0.5, 0, 255).astype(np.uint8)

    def tune_band(self, crops, ks) -> None:
        """How much busier is the outline band than its surroundings after the
        restoration?  Clean results (ratio ~1) are left exactly as they are;
        the smoothing is blended in only as far as the excess requires."""
        _, bmask, ring = self._band_masks()
        self.band_w = 0.0
        num = den = 0.0
        n = 0
        for P, k in zip(crops, ks):
            if not (np.isfinite(k) and k > 0.2):
                continue
            o = self.restore_patch(P, k).astype(np.float32)
            L = 0.299 * o[..., 0] + 0.587 * o[..., 1] + 0.114 * o[..., 2]
            hp = np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.0))
            num += float(hp[bmask].mean())
            den += float(hp[ring].mean())
            n += 1
        if n < 8 or den <= 0:
            return
        r = num / den
        self.band_ratio = r
        self.band_w = float(np.clip((r - 1.06) / 0.22, 0.0, 0.85))

    def _match_grain(self, out: np.ndarray, k: float) -> np.ndarray:
        """The reverse blend divides by (1 - a): codec noise inside the logo is
        amplified ~1.4-2x and the star area "boils" during playback.  An
        edge-preserving filter, blended in by exactly the share of extra noise
        (= a), brings the grain back to the level of the surroundings;
        textures and edges above the noise level stay untouched."""
        if not getattr(self, "grain", True):
            return out
        a = np.clip(self.A_vote * k, 0.0, 0.92)
        h, w = a.shape
        if out.shape[:2] != (h, w):
            return out
        sm = cv2.bilateralFilter(out, 5, 9.0, 1.5)
        wgt = np.clip(1.2 * a, 0.0, 0.7)[..., None]
        return np.clip(out.astype(np.float32) * (1 - wgt) + sm.astype(np.float32) * wgt + 0.5, 0, 255).astype(np.uint8)

    def alpha_for(self, k: float):
        """(alpha map or None, extra edge blur) for a frame of strength k: the
        calibrated map of the logo group whose strength is nearest (clips
        joined from generations with different logos), else the clip's map."""
        groups = getattr(self, "groups", None)
        if groups:
            c, A, bw = min(groups, key=lambda gr: abs(np.log(max(k, 1e-3) / gr[0])))
            self.band_w = bw
            return A, 0.0
        if getattr(self, "outline_corr", 0.0) > 0:
            return self.A_vote, 0.0
        return None, self.eblur

    def calibrate_outline(self, crops, ks, final: bool = False) -> None:
        """Fine-tune the logo outline from the clip itself (v3.5).

        The logo stands still while the picture moves: after the reverse blend
        every frame shows the same small error along the outline (where the
        encoder rendered the edge differently from the template), on top of
        changing picture content.  For each outline pixel the alpha error that
        would make it continue its surroundings is measured on many frames;
        the per-pixel median over time is that fixed error - edges of the
        picture passing by do not survive the median.  The alpha map is
        corrected by it (relative to the strength, so it holds in every scene)."""
        from . import restore as R
        T, A = self.A_tpl, self.A_vote
        u, seam, outside, inside = R.seam_regions(T, self.pl)
        band = seam > 0
        if band.sum() < 16:
            return
        wv = np.asarray(self.white_rgb, np.float32)
        rel, wts = [], []
        for P, k in zip(crops, ks):
            if not (np.isfinite(k) and k > 0.2):
                continue
            a = np.clip(A * k, 0.0, 0.92)[..., None]
            if final:
                # measured on the finished frame (all clean-up steps included):
                # only what the full pipeline still leaves behind is corrected
                lx, ly, s = self.local
                g = E.Geometry(lx, ly, s, strength=float(k), variant="v1", sharp=float(self.beta), found=True)
                res = R.remove(P, g, self.seam, white=self.white_rgb, alpha=A).astype(np.float32)
            else:
                res = (P.astype(np.float32) - a * wv) / (1.0 - a)
            vo, vi, wo = R.cross_seam(res, u, outside, inside)
            pred = vo * wo + vi * (1.0 - wo)
            hr = wv - pred
            da = -((res - pred) * hr).sum(2) / np.maximum((hr * hr).sum(2), 300.0) * (1.0 - a[..., 0])
            calm = np.abs(vo - vi).max(2) < 18.0              # both sides of the outline agree
            rel.append(np.where(calm & band, np.clip(da / k, -0.3, 0.3), np.nan))
        if len(rel) < 12:
            return
        rel = np.array(rel)
        cnt = np.isfinite(rel).sum(0)
        with np.errstate(all="ignore"):
            med = np.nanmedian(rel, axis=0)
            mad = np.nanmedian(np.abs(rel - med[None]), axis=0)
        ok = band & (cnt >= 8)
        # keep only corrections that are clearly consistent over time
        sure = np.clip((np.abs(np.nan_to_num(med)) / (1.4826 * np.nan_to_num(mad, nan=1.0) / np.sqrt(np.maximum(cnt, 1)) + 0.004) - 2.0) / 2.0, 0.0, 1.0)
        corr = np.where(ok, np.clip(np.nan_to_num(med), -0.15, 0.15) * sure, 0.0).astype(np.float32)
        corr = cv2.GaussianBlur(corr, (0, 0), 0.6) * band
        self.outline_corr = float(np.abs(corr).max())
        self.A_vote = np.maximum(A + corr, 0.0).astype(np.float32)
        if self.outline_corr <= 0:
            self.outline_corr = 1e-6                     # A_vote holds the edge model: use it as is

    def calibrate(self, frames, cs_raw, ts, fps: float):
        """Edge model, strength factor and outline correction for a set of
        frames that share one logo (indices into ``frames``).  Returns the
        frame strengths measured with the calibrated model."""
        idx = sorted(frames)
        sample = [frames[i] for i in idx[::max(1, len(idx) // 360)]]
        self.fit_edge(sample)
        win = max(8, int(round(fps)))
        kv_all = {i: self.strength(frames[i]) for i in idx}
        ratios = []
        for a0 in range(0, len(idx), win):
            part = idx[a0:a0 + win]
            kp = self.plateau_k([frames[i] for i in part])
            kv = [kv_all[i][0] for i in part if np.isfinite(kv_all[i][0]) and kv_all[i][1] >= 0.3]
            if np.isfinite(kp) and len(kv) >= 3 and np.median(kv) > 0.05:
                ratios.append(kp / float(np.median(kv)))
        fac = float(np.clip(np.median(ratios), 0.9, 1.3)) if len(ratios) >= 3 else 1.0
        self.k_factor = fac
        ks = {i: kv_all[i][0] * fac for i in idx}
        sel = [i for i in idx[::max(1, len(idx) // 240)] if np.isfinite(ks[i]) and kv_all[i][1] >= 0.3]
        try:
            self.calibrate_outline([frames[i] for i in sel], [ks[i] for i in sel])
        except Exception:  # noqa: BLE001
            pass
        try:
            sub = sel[::max(1, len(sel) // 60)]
            self.tune_band([frames[i] for i in sub], [ks[i] for i in sub])
        except Exception:  # noqa: BLE001
            self.band_w = 0.0
        return {i: (ks[i], kv_all[i][1]) for i in idx}

    def plateau_k(self, crops) -> float:
        """Strength from the flat interior, pooled over a few frames (nan if too little evidence)."""
        pp = [self._plateau_pairs(P) for P in crops]
        x = np.concatenate([q[0] for q in pp]) if pp else np.zeros(0)
        if len(x) < 40:
            return float("nan")
        y = np.concatenate([q[1] for q in pp])
        return float(np.median(y / np.maximum(self.white - x, 8.0)))

    def __call__(self, y: np.ndarray, u: np.ndarray, v: np.ndarray, k: float | None = None):
        bx, by, bw, bh = self.box
        cx, cy = bx // 2, by // 2
        if self.method == "inpaint":
            ys = y[by:by + bh, bx:bx + bw]
            y[by:by + bh, bx:bx + bw] = cv2.inpaint(np.ascontiguousarray(ys), self.mask,
                                                    self.rad, cv2.INPAINT_TELEA)
            for c in (u, v):
                cs = c[cy:cy + self.mask_c.shape[0], cx:cx + self.mask_c.shape[1]]
                m = self.mask_c[:cs.shape[0], :cs.shape[1]]
                c[cy:cy + cs.shape[0], cx:cx + cs.shape[1]] = cv2.inpaint(
                    np.ascontiguousarray(cs), m, max(2, self.rad // 2), cv2.INPAINT_TELEA)
            return
        from . import restore as R
        rgb = self.patch_rgb(y, u, v)
        if k is None:                                    # single frame (preview): measure it here
            kk, tr = self.strength(rgb)
            k = float(np.clip(kk * getattr(self, "k_factor", 1.0), 0.3, 1.5)) if (tr >= 0.3 and np.isfinite(kk)) else self.k0
        if k <= 0:
            return                                       # no logo on this frame
        out = self.restore_patch(rgb, k).astype(np.float32)
        Y2, U2, V2 = rgb_to_yuv(out, self.full)
        x0, y0, w, h = self.rbox
        ys = y[y0:y0 + h, x0:x0 + w]
        ys[self.mask] = np.clip(np.rint(Y2[self.mask]), 0, 255).astype(np.uint8)
        for c, P in ((u, U2), (v, V2)):
            cs = c[y0 // 2:(y0 + h) // 2, x0 // 2:(x0 + w) // 2]
            small = cv2.resize(P, (cs.shape[1], cs.shape[0]), interpolation=cv2.INTER_AREA)
            cs[self.mask_c] = np.clip(np.rint(small[self.mask_c]), 0, 255).astype(np.uint8)


def scene_scales(src: str, info: VideoInfo, remover: "FrameRemover", cancel=None,
                 progress=None, window_s: float = 0.5) -> np.ndarray | None:
    """Logo strength for every frame (v3.5); 0 = no logo on that frame.

    1. the patch around the logo is read for the whole clip; scene cuts are
       found on the way (abrupt change of the patch);
    2. the white level the logo blends to is measured (FrameRemover.set_white);
    3. the strength is measured on each frame by outline voting;
    4. each scene gets its own robust strength - clips joined from several
       generations can carry logos of different opacity (e.g. ~0.6 and ~1.0),
       so there is no clamp to a nominal value any more;
    5. per frame: a short trust-weighted median inside the scene, kept within
       12 % of the scene value (no flicker); frames / scenes where the logo
       is covered (strength ~0) are left untouched."""
    if remover.method != "alpha":
        return None
    x0, y0, bw, bh = remover.rbox
    total = max(1, info.frames)
    keep = max(1, int(np.ceil(total / 1500)))      # frames measured (long clips: a subset)
    proc = popen([ffmpeg_path(), "-v", "error", "-i", src, "-an", "-sn", "-dn",
                  "-fps_mode", "cfr", "-r", info.fps_str,
                  "-vf", f"crop={bw}:{bh}:{x0}:{y0}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                 stdout=__import__("subprocess").PIPE, stderr=__import__("subprocess").DEVNULL)
    fbb = bw * bh * 3
    store, seg = {}, []
    n, cur, prev = 0, 0, None
    try:
        while True:
            if cancel and cancel():
                raise Cancelled()
            buf = proc.stdout.read(fbb)
            if not buf or len(buf) < fbb:
                break
            P = np.frombuffer(buf, np.uint8).reshape(bh, bw, 3)
            # v3.5: no scene segmentation on the small patch - fast motion made
            # every frame look like a cut, which threw away the per-frame
            # strength.  Robust windows follow real changes of opacity anyway.
            seg.append(cur)
            if n % keep == 0:
                store[n] = P.copy()
            n += 1
            if progress and n % 50 == 0:
                progress(min(0.08, 0.08 * n / total), "Đang đọc vùng logo…")
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
    if not store:
        return None
    idx = sorted(store)
    sample = [store[i] for i in idx[::max(1, len(idx) // 360)]]
    remover.set_white(sample)
    remover.fit_edge(sample)
    N = len(seg)
    cs, ts = np.full(N, np.nan), np.zeros(N)
    for j, i in enumerate(idx):
        if cancel and cancel():
            raise Cancelled()
        cs[i], ts[i] = remover.strength(store[i])
        if progress and j % 25 == 0:
            progress(0.08 + 0.07 * j / len(idx), "Đang đo độ mờ logo theo cảnh…")
    seg = np.array(seg)
    # Calibration (v3.5): edge softness, true strength level (flat interior vs
    # outline vote) and the outline itself, measured on the clip.  Clips joined
    # from different generations can carry two different logos (e.g. strength
    # ~0.6 and ~1.0): such groups are detected and calibrated separately.
    base = (remover.A_vote.copy(), remover.beta, remover.eblur)
    ok0 = np.isfinite(cs) & (ts >= 0.3) & (cs > 0.1)
    group = np.zeros(N, np.int32)
    ngroups = 1
    if ok0.sum() >= 40:
        lk = np.log(cs[ok0])
        c1, c2 = np.percentile(lk, 20), np.percentile(lk, 80)
        for _ in range(12):
            lab = np.abs(lk - c2) < np.abs(lk - c1)
            if lab.all() or not lab.any():
                break
            c1, c2 = lk[~lab].mean(), lk[lab].mean()
        frac = lab.mean() if lab.size else 0.0
        if np.exp(c2 - c1) > 1.35 and 0.12 < frac < 0.88 and min(lab.sum(), (~lab).sum()) >= 20:
            ngroups = 2
            meas = np.where(ok0)[0]
            hi = meas[lab]
            # every frame takes the group of the nearest reliably measured frame
            near = np.searchsorted(meas, np.arange(N)).clip(0, len(meas) - 1)
            prv = (near - 1).clip(0, len(meas) - 1)
            pick = np.where(np.abs(meas[prv] - np.arange(N)) < np.abs(meas[near] - np.arange(N)), prv, near)
            group = np.isin(meas[pick], hi).astype(np.int32)
    groups = []
    for gi in range(ngroups):
        remover.A_vote, remover.beta, remover.eblur = base[0].copy(), base[1], base[2]
        remover.outline_corr = 0.0
        fr = {i: store[i] for i in idx if group[i] == gi}
        if len(fr) < 6:
            continue
        res = remover.calibrate(fr, cs, ts, info.fps)
        for i, (k, tr) in res.items():
            cs[i], ts[i] = k, tr
        good_g = [res[i][0] for i in res if np.isfinite(res[i][0]) and res[i][1] >= 0.3]
        groups.append((float(np.median(good_g)) if good_g else remover.k0, remover.A_vote.copy(),
                       getattr(remover, "band_w", 0.0)))
    remover.groups = groups if len(groups) == 2 else None
    remover.n_groups = len(groups)

    def wmed(c, w):
        o = np.argsort(c)
        cw = np.cumsum(w[o])
        return float(c[o][np.searchsorted(cw, cw[-1] / 2)])

    good = np.isfinite(cs) & (ts >= 0.3) & (cs > -0.5) & (cs < 2.0)
    glob = wmed(cs[good], ts[good] ** 2) if good.sum() >= 3 else remover.k0
    if not (0.3 <= glob <= 1.5):
        glob = remover.k0
    seg_val = {}
    for sgn in np.unique(seg):
        m = good & (seg == sgn)
        v = wmed(cs[m], ts[m] ** 2) if m.sum() >= 3 else glob
        if v < 0.35 * glob:
            v = 0.0                                  # the logo is covered in this scene
        seg_val[int(sgn)] = float(np.clip(v, 0.0, 1.5))
    half = max(3, int(round(info.fps * window_s)))
    wide = max(half, int(round(info.fps * 2.0)))
    out = np.zeros(N, np.float32)
    for i in range(N):
        sv = seg_val[int(seg[i])]
        if sv <= 0:
            continue
        # the local value (+-2 s inside the scene) follows changes of the logo
        # opacity that come without a visible cut (joined generations)
        lo, hi = max(0, i - wide), min(N, i + wide + 1)
        m = good[lo:hi] & (seg[lo:hi] == seg[i])
        ref = wmed(cs[lo:hi][m], ts[lo:hi][m] ** 2) if m.sum() >= 4 else sv
        if ref < 0.35 * glob:
            continue                                  # logo covered here
        lo, hi = max(0, i - half), min(N, i + half + 1)
        m = good[lo:hi] & (seg[lo:hi] == seg[i])
        k = wmed(cs[lo:hi][m], ts[lo:hi][m] ** 2) if m.sum() >= 2 else ref
        if good[i] and ts[i] >= 0.5 and cs[i] < 0.35 * ref:
            continue                                  # logo covered on this very frame
        out[i] = float(np.clip(k, 0.88 * ref, 1.12 * ref))
    # gentle temporal smoothing inside scenes (no pumping of the restoration)
    sm = out.copy()
    for i in range(1, N - 1):
        if out[i] > 0 and seg[i - 1] == seg[i] == seg[i + 1] and out[i - 1] > 0 and out[i + 1] > 0:
            sm[i] = 0.25 * out[i - 1] + 0.5 * out[i] + 0.25 * out[i + 1]
    return sm


def preview_pair(path: str, t: float, geo: E.Geometry, info: VideoInfo | None = None,
                 method="alpha"):
    """(before_rgb, after_rgb) of the frame at time t, for the GUI preview."""
    info = info or probe(path)
    y, u, v = grab_yuv(path, t, info)
    full = info.color_range == "pc"
    before = yuv_to_rgb(y, u, v, full)
    if geo is not None and geo.size > 0:
        H, W = y.shape
        rem = FrameRemover(geo, W, H, _white_y(info), method, full_range=full)
        if rem.method == "alpha":                     # same white level as the final render
            try:
                crops = []
                for tt in np.linspace(0, max(0.0, info.duration - 0.2), 8):
                    yy, uu, vv = grab_yuv(path, float(tt), info)
                    crops.append(rem.patch_rgb(yy, uu, vv))
                rem.set_white(crops)
                rem.fit_edge(crops)
                kv = [rem.strength(c)[0] for c in crops]
                kv = [k for k in kv if np.isfinite(k) and k > 0.05]
                kp = rem.plateau_k(crops)
                if kv and np.isfinite(kp):
                    rem.k_factor = float(np.clip(kp / float(np.median(kv)), 0.9, 1.3))
            except Exception:  # noqa: BLE001
                pass
        rem(y, u, v)
    after = yuv_to_rgb(y, u, v, full)
    return before, after


# --------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------

_ENC_CACHE = None


def _available_encoders():
    global _ENC_CACHE
    if _ENC_CACHE is None:
        try:
            _ENC_CACHE = encoders()
        except Exception:
            _ENC_CACHE = set()
    return _ENC_CACHE


def codec_args(ext: str, info: VideoInfo, quality: str = "high"):
    enc = _available_encoders()
    ext = ext.lower()
    crf = {"high": 16, "normal": 20}.get(quality, 16)
    v, a = [], []
    ac = (info.acodec or "").lower()
    if ext in (".webm",):
        if "libvpx-vp9" in enc:
            v = ["-c:v", "libvpx-vp9", "-crf", str(crf + 12), "-b:v", "0", "-row-mt", "1",
                 "-deadline", "good", "-cpu-used", "2"]
        else:
            v = ["-c:v", "libvpx", "-crf", "10", "-b:v", "8M"]
        a = ["-c:a", "copy"] if ac in ("opus", "vorbis") else ["-c:a", "libopus" if "libopus" in enc else "libvorbis", "-b:a", "160k"]
    elif ext == ".avi":
        v = ["-c:v", "mpeg4", "-q:v", "2", "-vtag", "xvid"]
        a = ["-c:a", "copy"] if ac in ("mp3", "pcm_s16le", "ac3", "mp2") else ["-c:a", "libmp3lame" if "libmp3lame" in enc else "mp2", "-b:a", "192k"]
    elif ext == ".wmv":
        br = max(4000, int(info.bitrate_kbps * 1.6) if info.bitrate_kbps else 6000)
        v = ["-c:v", "wmv2", "-b:v", "%dk" % br]
        a = ["-c:a", "copy"] if ac in ("wmav2", "wmav1") else ["-c:a", "wmav2", "-b:a", "192k"]
    else:  # mp4 / mov / m4v / mkv
        if "libx264" in enc:
            v = ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-profile:v", "high"]
        elif "libopenh264" in enc:
            v = ["-c:v", "libopenh264", "-b:v", "%dk" % max(6000, info.bitrate_kbps * 2)]
        else:
            v = ["-c:v", "mpeg4", "-q:v", "2"]
        okcopy = ("aac", "mp3", "ac3", "eac3", "alac") if ext != ".mkv" else ("aac", "mp3", "ac3", "eac3", "opus", "vorbis", "flac", "alac")
        a = ["-c:a", "copy"] if ac in okcopy else ["-c:a", "aac", "-b:a", "192k"]
        if ext in (".mp4", ".m4v", ".mov"):
            v += ["-movflags", "+faststart"]
    v += ["-pix_fmt", "yuv420p"]
    return v, a


def _color_args(info: VideoInfo):
    out = ["-color_range", "pc" if info.color_range == "pc" else "tv"]
    valid_cs = {"bt709", "smpte170m", "bt470bg", "bt2020nc", "smpte240m", "fcc"}
    valid_pr = {"bt709", "smpte170m", "bt470bg", "bt2020", "smpte240m", "bt470m", "film"}
    valid_tr = {"bt709", "smpte170m", "iec61966-2-1", "gamma22", "gamma28", "bt2020-10",
                "linear", "smpte240m"}
    if info.colorspace in valid_cs:
        out += ["-colorspace", info.colorspace]
    if info.color_primaries in valid_pr:
        out += ["-color_primaries", info.color_primaries]
    if info.color_trc in valid_tr:
        out += ["-color_trc", info.color_trc]
    return out


def metadata_args(strip: bool):
    if strip:
        return ["-map_metadata", "-1", "-map_metadata:s:v", "-1", "-map_metadata:s:a", "-1",
                "-map_chapters", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact",
                "-flags:a", "+bitexact", "-metadata", "creation_time=",
                "-metadata:s:v", "handler_name=VideoHandler",
                "-metadata:s:a", "handler_name=SoundHandler"]
    return ["-map_metadata", "1", "-map_metadata:s:v", "1:s:v:0", "-map_metadata:s:a", "1:s:a:0"]


class LogoOverlay:
    """v3.6: the user's own logo (RGBA + editor.ops.WatermarkSettings) blended
    onto every frame, in RGB, inside its rectangle only (Y/U/V written back
    where the logo actually covers the picture)."""

    def __init__(self, logo, st, W: int, H: int, full_range: bool):
        from .editor import ops as EO
        x, y, lw, lh = EO.watermark_rect((H, W), logo.shape, st)
        x0, y0 = x - x % 2, y - y % 2
        x1, y1 = min(W, x + lw + (x + lw) % 2), min(H, y + lh + (y + lh) % 2)
        self.box = (x0, y0, x1 - x0, y1 - y0)
        interp = cv2.INTER_AREA if lw < logo.shape[1] else cv2.INTER_CUBIC
        lg = cv2.resize(logo, (lw, lh), interpolation=interp).astype(np.float32)
        a = np.zeros((y1 - y0, x1 - x0), np.float32)
        rgb = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
        a[y - y0:y - y0 + lh, x - x0:x - x0 + lw] = lg[..., 3] / 255.0 * (st.opacity / 100.0)
        rgb[y - y0:y - y0 + lh, x - x0:x - x0 + lw] = lg[..., :3]
        self.a, self.rgb, self.full = a[..., None], rgb, full_range
        self.m = a > 0.002
        self.mc = cv2.resize(a, ((x1 - x0) // 2, (y1 - y0) // 2), interpolation=cv2.INTER_AREA) > 0.002

    def __call__(self, y, u, v):
        x0, y0, w, h = self.box
        cu = u[y0 // 2:(y0 + h) // 2, x0 // 2:(x0 + w) // 2]
        cv_ = v[y0 // 2:(y0 + h) // 2, x0 // 2:(x0 + w) // 2]
        ys = y[y0:y0 + h, x0:x0 + w]
        base = yuv_to_rgb(ys, cu, cv_, self.full).astype(np.float32)
        out = base * (1 - self.a) + self.rgb * self.a
        Y2, U2, V2 = rgb_to_yuv(out, self.full)
        ys[self.m] = np.clip(np.rint(Y2[self.m]), 0, 255).astype(np.uint8)
        for c, P in ((cu, U2), (cv_, V2)):
            small = cv2.resize(P, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_AREA)
            c[self.mc] = np.clip(np.rint(small[self.mc]), 0, 255).astype(np.uint8)


def process_video(src: str, dst: str, opts: E.Options | None = None, strip_metadata=True,
                  progress=None, cancel=None, log=None, quality="high", geo=None, wm=None):
    """Remove the watermark from ``src`` and write ``dst``.

    progress(fraction 0..1, text) is called regularly; cancel() -> True aborts.
    Returns the Geometry used."""
    opts = opts or E.Options()
    log = log or (lambda *_: None)
    progress = progress or (lambda *_: None)
    info = probe(src)
    W, H = _dims(info)
    progress(0.0, "Đang phân tích video…")
    if geo is None:
        frames = sample_frames(src, info, 40, cancel)
        if opts.mode == "manual" and opts.manual_box and opts.method == "inpaint":
            bx, by, bw, bh = opts.manual_box
            s = float(min(bw, bh))
            geo = E.Geometry(bx + (bw - s) / 2, by + (bh - s) / 2, s, found=False,
                             note="manual-inpaint")
        else:
            geo = detect_video(frames, info, opts)
    if not geo.found and not (opts.mode == "manual" and opts.manual_box):
        log("Không phát hiện logo Gemini – video được giữ nguyên chất lượng (chỉ xử lý metadata).")
    method = "alpha" if geo.found and opts.method != "inpaint" else "inpaint"
    remover = None
    if geo.found or (opts.mode == "manual" and opts.manual_box):
        remover = FrameRemover(geo, W, H, _white_y(info), method, opts.seam,
                               full_range=info.color_range == "pc")
    os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
    ext = os.path.splitext(dst)[1].lower()

    overlay = LogoOverlay(wm[0], wm[1], W, H, info.color_range == "pc") if wm else None
    if remover is None and overlay is None:
        # nothing to remove: remux (copy streams) so quality is untouched
        args = [ffmpeg_path(), "-y", "-v", "error", "-i", src, "-map", "0:v:0", "-map", "0:a?",
                "-c", "copy"]
        args += ["-map_metadata", "-1", "-map_chapters", "-1", "-fflags", "+bitexact"] if strip_metadata else []
        args += [dst]
        p = run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode != 0:
            # container change needs a re-encode
            v, a = codec_args(ext, info, quality)
            args = [ffmpeg_path(), "-y", "-v", "error", "-i", src, "-map", "0:v:0", "-map", "0:a?"] + v + a
            if strip_metadata:
                args += ["-map_metadata", "-1", "-map_chapters", "-1", "-fflags", "+bitexact"]
            p = run(args + [dst], capture_output=True, text=True, encoding="utf-8", errors="replace")
            if p.returncode != 0:
                raise RuntimeError(p.stderr.strip()[-600:])
        progress(1.0, "Xong")
        return geo

    scales = None
    if remover is not None and opts.extra.get("scene_adapt", True):
        try:
            scales = scene_scales(src, info, remover, cancel, progress)
        except Cancelled:
            raise
        except Exception as ex:  # noqa: BLE001
            log(f"Bỏ qua bước đo theo cảnh: {ex}")
            scales = None
    fb = _frame_bytes(W, H)
    dec = popen([ffmpeg_path(), "-v", "error", "-i", src, "-an", "-sn", "-dn",
                 "-fps_mode", "cfr", "-r", info.fps_str,
                 "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                stdout=__import__("subprocess").PIPE, stderr=__import__("subprocess").DEVNULL,
                bufsize=fb * 2)
    v, a = codec_args(ext, info, quality)
    errf = tempfile.TemporaryFile()
    enc_args = [ffmpeg_path(), "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", info.fps_str,
                ] + _color_args(info) + ["-i", "-", "-i", src,
                "-map", "0:v:0", "-map", "1:a?"] + v + a + _color_args(info) \
        + metadata_args(strip_metadata) + [dst]
    enc = popen(enc_args, stdin=__import__("subprocess").PIPE, stderr=errf, bufsize=fb * 2)
    total = info.frames
    n = 0
    ok = False
    try:
        while True:
            if cancel and cancel():
                raise Cancelled()
            buf = dec.stdout.read(fb)
            if not buf or len(buf) < fb:
                break
            arr = bytearray(buf)
            y, u, vv = _split_yuv(arr, W, H)
            y = y.copy(); u = u.copy(); vv = vv.copy()
            sc = float(scales[min(n, len(scales) - 1)]) if scales is not None else None
            if remover is not None:
                remover(y, u, vv, sc)
            if overlay is not None:
                overlay(y, u, vv)
            enc.stdin.write(y.tobytes())
            enc.stdin.write(u.tobytes())
            enc.stdin.write(vv.tobytes())
            n += 1
            if n % 5 == 0:
                base = 0.15 if scales is not None else 0.0
                progress(min(0.99, base + (1 - base) * n / max(total, 1)), f"Khung {n}/{total}")
        ok = True
    finally:
        try:
            dec.stdout.close()
        except Exception:
            pass
        dec.kill()
        dec.wait()
        try:
            enc.stdin.close()
        except Exception:
            pass
        if not ok:
            enc.kill()
        rc = enc.wait()
        errf.seek(0)
        err = errf.read().decode("utf-8", "replace")
        errf.close()
        if not ok:
            try:
                os.remove(dst)
            except OSError:
                pass
    if rc != 0:
        try:
            os.remove(dst)
        except OSError:
            pass
        raise RuntimeError("ffmpeg lỗi: " + err.strip()[-800:])
    if n == 0:
        raise RuntimeError("Không giải mã được khung hình nào")
    progress(1.0, "Xong")
    return geo

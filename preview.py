"""Picture view: draws the mirror as a PNG picture on Blender's side, with the same look as the page (plain or crayon shading, overlay
colours, bones, wireframe, and the snapshot as a ghost or side by side).

GET /api/view.png?t=<token>&view=front&w=800&h=600&crayon=1&compare=ghost ...  (see view_png below for every option)

Uses:
 * the page falls back to these pictures when the browser has no WebGL (old graphics drivers, remote desktops), or with ?img=1 in its address
 * the Picture button in the page opens the current view as a PNG, to save or share
 * a script or a test can look at what the page shows without a browser

It only reads the mesh data that the mirror already made (CACHE.mesh_bytes), so it runs on the web server's thread and never touches
Blender's data. Drawing is done with numpy (no extra packages): a z-buffer rasteriser plus the page's own shading formulas.
"""
import math
import struct
import zlib

import numpy as np

from .core import OPS, EXTRA_GET, CACHE, OVERLAY

FOV = 0.7
EPS = 1e-3
HP = math.pi / 2 - EPS
VIEWS = {"front": (-math.pi / 2, 0.0), "back": (math.pi / 2, 0.0), "right": (0.0, 0.0), "left": (math.pi, 0.0),
         "top": (-math.pi / 2, HP), "bottom": (-math.pi / 2, -HP), "three_quarter": (-0.95, 0.2)}
SNAP = {"bytes": None, "bbox": None}
L1 = np.array([.4, .5, .8]) / np.linalg.norm([.4, .5, .8])
L2 = np.array([-.6, -.2, .5]) / np.linalg.norm([-.6, -.2, .5])


# ------------------------------------------------------------------ data
def parse_mesh(b):
    n, nt = struct.unpack_from("<II", b, 0)
    o = 8
    P = np.frombuffer(b, np.float32, n * 3, o).reshape(n, 3).astype(np.float64)
    o += n * 12
    N = np.frombuffer(b, np.float32, n * 3, o).reshape(n, 3).astype(np.float64)
    o += n * 12
    I = np.frombuffer(b, np.uint32, nt * 3, o).reshape(nt, 3).astype(np.int64)
    o += nt * 12
    H = np.frombuffer(b, np.float32, n, o).astype(np.float64)
    return P, N, I, H


def edges_of(I):
    e = np.concatenate([I[:, [0, 1]], I[:, [1, 2]], I[:, [2, 0]]])
    e.sort(axis=1)
    return np.unique(e, axis=0)


def png(rgb):
    """rgb: (h, w, 3) floats 0..1 -> PNG bytes"""
    h, w, _ = rgb.shape
    a = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


# ------------------------------------------------------------------ camera (the same turntable camera as the page)
class Cam:
    def __init__(self, yaw, pitch, dist, target, ortho, w, h):
        cp, sp = math.cos(pitch), math.sin(pitch)
        t = np.array(target, dtype=np.float64)
        eye = t + dist * np.array([cp * math.cos(yaw), cp * math.sin(yaw), sp])
        z = eye - t
        z /= np.linalg.norm(z)
        x = np.cross([0.0, 0.0, 1.0], z)
        x /= np.linalg.norm(x) or 1.0
        y = np.cross(z, x)
        self.R = np.stack([x, y, z])           # world -> view rotation
        self.eye = eye
        self.dist, self.ortho, self.w, self.h = dist, ortho, w, h
        self.f = 1.0 / math.tan(FOV / 2)
        self.hh = dist * math.tan(FOV / 2)
        self.near = dist * 0.02

    def project(self, P):
        """world points -> pixel x, pixel y, view depth (distance in front of the camera, bigger = farther)"""
        V = (P - self.eye) @ self.R.T
        depth = -V[:, 2]
        a = self.w / self.h
        if self.ortho:
            xn, yn = V[:, 0] / (self.hh * a), V[:, 1] / self.hh
        else:
            d = np.maximum(depth, 1e-9)
            xn, yn = self.f / a * V[:, 0] / d, self.f * V[:, 1] / d
        return (xn + 1) * 0.5 * self.w, (1 - yn) * 0.5 * self.h, depth


# ------------------------------------------------------------------ rasteriser
def raster(cam, X, Y, Z, I, keep=None):
    """all covered pixels of the triangles: (pixel index, depth, triangle index, b0, b1, b2) with perspective-correct barycentrics"""
    W, H = cam.w, cam.h
    if keep is not None:
        tid = np.where(keep)[0]
    else:
        tid = np.arange(len(I))
    T = I[tid]
    zz = Z[T]
    ok = (zz > cam.near).all(axis=1)
    tid, T = tid[ok], T[ok]
    xs, ys, zz = X[T], Y[T], Z[T]
    ix0 = np.maximum(np.ceil(xs.min(axis=1) - 0.5), 0).astype(np.int64)
    ix1 = np.minimum(np.floor(xs.max(axis=1) - 0.5), W - 1).astype(np.int64)
    iy0 = np.maximum(np.ceil(ys.min(axis=1) - 0.5), 0).astype(np.int64)
    iy1 = np.minimum(np.floor(ys.max(axis=1) - 0.5), H - 1).astype(np.int64)
    sw, sh = ix1 - ix0 + 1, iy1 - iy0 + 1
    vis = (sw > 0) & (sh > 0)
    area = (xs[:, 1] - xs[:, 0]) * (ys[:, 2] - ys[:, 0]) - (xs[:, 2] - xs[:, 0]) * (ys[:, 1] - ys[:, 0])
    vis &= np.abs(area) > 1e-12
    size = np.maximum(sw, sh)
    out = []
    lo = 0
    s = 1
    while True:
        sel = np.where(vis & (size > lo) & (size <= s))[0]
        if len(sel):
            oy, ox = np.divmod(np.arange(s * s), s)
            step = max(1, 3000000 // (s * s))
            for c0 in range(0, len(sel), step):
                k = sel[c0:c0 + step]
                px = ix0[k, None] + ox[None, :]
                py = iy0[k, None] + oy[None, :]
                cx, cy = px + 0.5, py + 0.5
                x0, x1, x2 = xs[k, 0:1], xs[k, 1:2], xs[k, 2:3]
                y0, y1, y2 = ys[k, 0:1], ys[k, 1:2], ys[k, 2:3]
                ar = area[k, None]
                w0 = ((x1 - cx) * (y2 - cy) - (x2 - cx) * (y1 - cy)) / ar
                w1 = ((x2 - cx) * (y0 - cy) - (x0 - cx) * (y2 - cy)) / ar
                w2 = 1.0 - w0 - w1
                m = (w0 >= -1e-7) & (w1 >= -1e-7) & (w2 >= -1e-7) & (px <= ix1[k, None]) & (py <= iy1[k, None])
                if not m.any():
                    continue
                r, cidx = np.nonzero(m)
                a0, a1, a2 = w0[r, cidx] / zz[k[r], 0], w1[r, cidx] / zz[k[r], 1], w2[r, cidx] / zz[k[r], 2]
                inv = a0 + a1 + a2
                out.append((py[r, cidx] * W + px[r, cidx], 1.0 / inv, tid[k[r]], a0 / inv, a1 / inv, a2 / inv))
        if s >= max(W, H) or not (vis & (size > s)).any():
            break
        lo, s = s, s * 2
    if not out:
        e = np.zeros(0)
        return e.astype(np.int64), e, e.astype(np.int64), e, e, e
    return tuple(np.concatenate([o[j] for o in out]) for j in range(6))


def ramp(t):
    t = np.clip(t, 0, 1)[:, None]
    stops = np.array([[0, 0, 1], [0, 1, 1], [0, 1, 0], [1, 1, 0], [1, 0, 0]], dtype=np.float64)
    seg = np.minimum((t[:, 0] * 4).astype(int), 3)
    f = (t[:, 0] * 4 - seg)[:, None]
    return stops[seg] * (1 - f) + stops[seg + 1] * f


def shade(cam, Nn, base, ov, toon, px, py):
    """the page's fragment shader, for many pixels at once"""
    n = Nn @ cam.R.T
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    d = np.maximum(n @ L1, 0) * .7 + np.maximum(n @ L2, 0) * .25
    r = (1 - np.maximum(n[:, 2], 0)) ** 3 * .25
    if toon:
        l = d + r * .4
        band = np.where(l < .22, .5, np.where(l < .5, .78, 1.0))
        c = base * band[:, None]
        fx, fy = px + 0.5, (cam.h - 1 - py) + 0.5        # gl_FragCoord: y counts from the bottom
        a, b = np.mod(fx + fy, 7.0), np.mod(fx - fy, 7.0)
        c = c * np.where((l < .22) & (a < 1.6), .55, 1.0)[:, None]
        c = c * np.where((l < .1) & (b < 1.6), .55, 1.0)[:, None]
        return c
    return base * (.45 + d * .75)[:, None] + (r * (1 - ov))[:, None]


def draw_lines(img, zbuf, cam, A, B, col, alpha, depth_test, bias):
    """1-pixel lines from points A to B (world), blended onto img"""
    if len(A) == 0:
        return
    xa, ya, za = cam.project(A)
    xb, yb, zb = cam.project(B)
    ok = (za > cam.near) & (zb > cam.near)
    xa, ya, za, xb, yb, zb = xa[ok], ya[ok], za[ok], xb[ok], yb[ok], zb[ok]
    ln = np.ceil(np.maximum(np.abs(xb - xa), np.abs(yb - ya))).astype(np.int64) + 1
    ln = np.minimum(ln, 4 * max(cam.w, cam.h))
    seg = np.repeat(np.arange(len(ln)), ln)
    t = (np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln)) / np.maximum(np.repeat(ln - 1, ln), 1)
    x = (xa[seg] + (xb - xa)[seg] * t).astype(np.int64)
    y = (ya[seg] + (yb - ya)[seg] * t).astype(np.int64)
    z = za[seg] + (zb - za)[seg] * t
    m = (x >= 0) & (x < cam.w) & (y >= 0) & (y < cam.h)
    x, y, z = x[m], y[m], z[m]
    pix = np.unique(y * cam.w + x) if not depth_test else y * cam.w + x
    if depth_test:
        pix = np.unique(pix[z <= zbuf.ravel()[pix] + bias])
    flat = img.reshape(-1, 3)
    flat[pix] = flat[pix] * (1 - alpha) + np.array(col) * alpha


def render(opts):
    """draw the mirror; opts are the query options (see view_png)"""
    mb = CACHE.mesh_bytes
    if len(mb) < 8:
        raise RuntimeError("nothing to draw yet")
    P, N, I, Hh = parse_mesh(mb)
    bbox = list(CACHE.bbox)
    bones = list(CACHE.bones)
    W = int(max(32, min(2000, opts.get("w", 800))))
    H = int(max(32, min(2000, opts.get("h", 600))))
    toon = bool(opts.get("crayon"))
    ov = OVERLAY["mode"] != "none" if opts.get("overlay") is None else bool(opts.get("overlay"))
    view = opts.get("view")
    if view in VIEWS:
        yaw, pitch = VIEWS[view]
        ortho = opts.get("ortho", 1 if view != "three_quarter" else 0)
    else:
        yaw, pitch, ortho = float(opts.get("yaw", 0.6)), float(opts.get("pitch", 0.15)), opts.get("ortho", 0)
    ext = max(bbox[3] - bbox[0], bbox[4] - bbox[1], bbox[5] - bbox[2])
    target = [opts.get("tx", (bbox[0] + bbox[3]) / 2), opts.get("ty", (bbox[1] + bbox[4]) / 2), opts.get("tz", (bbox[2] + bbox[5]) / 2)]
    dist = float(opts.get("dist", ext * 1.5)) or 1.0
    compare = opts.get("compare", "off")
    snap = None
    right = np.array([-math.sin(yaw), math.cos(yaw), 0.0])       # the camera's right, so "side by side" is side by side from any view
    shift = None
    if compare in ("ghost", "side") and SNAP["bytes"] is not None:
        snap = parse_mesh(SNAP["bytes"])
        if compare == "side":
            across = max(abs(right[0]) * (bb[3] - bb[0]) + abs(right[1]) * (bb[4] - bb[1]) for bb in (bbox, SNAP["bbox"]))
            shift = right * max(across, 0.3 * (bbox[5] - bbox[2])) * 1.15
            if "tx" not in opts:                                 # frame both bodies
                target = list(np.array(target) + shift / 2)
                dist *= 1.6
    cam = Cam(yaw, pitch, dist, target, bool(int(ortho)), W, H)

    # layers: 0 = the body, 1 = crayon outline (inverted hull), 2 = the snapshot side by side, 3 = its outline
    layers = [(P, N, I, Hh, 0)]
    if snap is not None and shift is not None:
        layers.append((snap[0] + shift, snap[1], snap[2], snap[3], 2))
    cands = []
    for (LP, LN, LI, _LH, lid) in layers:
        X, Y, Z = cam.project(LP)
        c = raster(cam, X, Y, Z, LI)
        cands.append(c + (np.full(len(c[0]), lid),))
        if toon:
            HP_ = LP + LN * dist * 0.0035
            X2, Y2, Z2 = cam.project(HP_)
            T = LI
            ar = (X2[T[:, 1]] - X2[T[:, 0]]) * (Y2[T[:, 2]] - Y2[T[:, 0]]) - (X2[T[:, 2]] - X2[T[:, 0]]) * (Y2[T[:, 1]] - Y2[T[:, 0]])
            back = ar > 0                                     # pixel y points down, so a back face winds this way round
            c = raster(cam, X2, Y2, Z2, LI, back)
            cands.append(c + (np.full(len(c[0]), lid + 1),))
    pix, dep, tri, b0, b1, b2, lay = (np.concatenate([c[j] for c in cands]) for j in range(7))
    bg = np.array([.93, .9, .84]) if toon else np.array([.105, .113, .137])
    img = np.tile(bg, (H * W, 1)).astype(np.float64)
    zbuf = np.full(H * W, np.inf)
    if len(pix):
        order = np.lexsort((dep, pix))
        pix, dep, tri, b0, b1, b2, lay = pix[order], dep[order], tri[order], b0[order], b1[order], b2[order], lay[order]
        first = np.ones(len(pix), bool)
        first[1:] = pix[1:] != pix[:-1]
        pix, dep, tri, b0, b1, b2, lay = pix[first], dep[first], tri[first], b0[first], b1[first], b2[first], lay[first]
        zbuf[pix] = dep
        py, px = np.divmod(pix, W)
        ink = (lay == 1) | (lay == 3)
        img[pix[ink]] = [.12, .1, .09]
        for (LP, LN, LI, LH, lid) in layers:
            m = lay == lid
            if not m.any():
                continue
            t = LI[tri[m]]
            bb = np.stack([b0[m], b1[m], b2[m]], axis=1)
            Nn = (LN[t] * bb[:, :, None]).sum(axis=1)
            if lid == 0 and ov:
                base = ramp((LH[t] * bb).sum(axis=1))
                o = 1.0
            else:
                if lid == 0:
                    base = np.array([.86, .74, .62]) if toon else np.array([.62, .66, .72])
                else:
                    base = np.array([.74, .8, .88]) if toon else np.array([.72, .6, .48])
                base = np.tile(base, (int(m.sum()), 1))
                o = 0.0
            img[pix[m]] = shade(cam, Nn, base, o, toon, px[m], py[m])
    img = img.reshape(H, W, 3)
    zb = zbuf.reshape(H, W)
    bias = dist * 0.004
    if opts.get("wire"):
        E = edges_of(I)
        draw_lines(img, zb, cam, P[E[:, 0]], P[E[:, 1]], (.05, .06, .08), .55, True, bias)
    if snap is not None and compare == "ghost":
        E = edges_of(snap[2])
        draw_lines(img, zb, cam, snap[0][E[:, 0]], snap[0][E[:, 1]], (1, .55, .1), .35, True, bias)
    if opts.get("bones", 1) and bones:
        A = np.array([b["h"] for b in bones], dtype=np.float64)
        B = np.array([b["t"] for b in bones], dtype=np.float64)
        draw_lines(img, zb, cam, A, B, (1, .62, .1), 1.0, False, 0)
    return img


_NUM = ("w", "h", "yaw", "pitch", "dist", "tx", "ty", "tz", "ortho", "crayon", "wire", "bones", "overlay")


def view_png(q):
    """query options: view=front|back|right|left|top|bottom|three_quarter (or yaw, pitch, dist, tx, ty, tz, ortho=0|1 for any camera),
    w, h (pixels, up to 2000), crayon=1, wire=1, bones=0, overlay=0|1 (default: as in the page), compare=ghost|side (needs a snapshot)"""
    opts = {}
    for k, v in q.items():
        v = v[0] if isinstance(v, list) else v
        if k in _NUM:
            try:
                opts[k] = float(v)
            except ValueError:
                raise RuntimeError("%s must be a number" % k)
        elif k in ("view", "compare"):
            opts[k] = str(v)
    return png(render(opts)), "image/png"


def op_snapshot(p=None):
    """keep the body as it is now, to compare against (compare=ghost or side in the picture view)"""
    p = p or {}
    if p.get("clear"):
        SNAP.update(bytes=None, bbox=None)
        return "snapshot cleared"
    if len(CACHE.mesh_bytes) < 8:
        raise RuntimeError("nothing to snapshot yet")
    SNAP.update(bytes=bytes(CACHE.mesh_bytes), bbox=list(CACHE.bbox))
    return "snapshot kept"


EXTRA_GET["/api/view.png"] = view_png
OPS["view_snapshot"] = op_snapshot

#!/usr/bin/env python3
"""Spur gear reducer designer: python program.py <order>.json <out>.step"""
import json, math, itertools, sys, os
import numpy as np
import cadquery as cq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalogue as cat

G = 0.22            # axial gap each side of a bearing (total play 0.44)
T_PLATE = 8.0       # end plate thickness (= M10 plug thread length)
T_COVER = 8.0
WALL = 5.0
T_FOOT = 12.0
FOOT_R = 4.0
PLUG = "DIN 908 M10x1"

# ----------------------------------------------------------------------------- loads / bearings
def load_order(path):
    with open(path) as f:
        return json.load(f)

def shaft_loads(o):
    gs = o["gear_set"]; m = gs["module_mm"]; z1 = gs["pinion_teeth"]
    a = math.radians(gs["pressure_angle_deg"])
    T = o["duty"]["input_torque_nm"] * 1000.0
    rp = m * z1 / 2.0
    Ft = T / rp
    return Ft, Ft * math.tan(a)

def reactions(forces, z1, z2):
    L = z2 - z1
    r1 = [0.0, 0.0]; r2 = [0.0, 0.0]
    for fx, fy, z in forces:
        k2 = (z - z1) / L; k1 = 1 - k2
        r1[0] += fx * k1; r1[1] += fy * k1
        r2[0] += fx * k2; r2[1] += fy * k2
    return math.hypot(*r1), math.hypot(*r2)

def shaft_forces(o, which):
    Ft, Fr = shaft_loads(o)
    if which == "pinion_shaft":
        fx, fy = -Fr, -Ft
        p = o["pinion_shaft"]["belt_pull"]
    else:
        fx, fy = Fr, Ft
        p = o["gear_shaft"]["chain_pull"]
    return [(fx, fy, 0.0), (p["force_n"][0], p["force_n"][1], p["at_z_mm"])]

def candidates(shaft):
    d = shaft["journal_diameter_mm"]; Lj = shaft["journal_length_mm"]; sh = shaft["shoulder_diameter_mm"]
    return [b for b in cat.BEARINGS.values()
            if abs(b.bore_mm - d) < 1e-9 and b.width_mm <= Lj + 1e-9 and b.shaft_shoulder_min_mm <= sh + 1e-9]

def bearing_options(o, strict=True):
    wall = o["duty"]["wall_between_bearing_seats_mm"]
    cd = o["gear_set"]["centre_distance_mm"]
    need = o["duty"]["required_bearing_life_h"]
    ps, gsf = o["pinion_shaft"], o["gear_shaft"]
    cp, cg = candidates(ps), candidates(gsf)
    def shaft_life(w, s, bl, bu):
        z1 = s["shoulders_z_mm"][0] - bl.width_mm / 2.0
        z2 = s["shoulders_z_mm"][1] + bu.width_mm / 2.0
        P1, P2 = reactions(shaft_forces(o, w), z1, z2)
        n = s["speed_rpm"]
        return min(cat.rating_life_hours(bl.dynamic_kn, P1, n), cat.rating_life_hours(bu.dynamic_kn, P2, n))
    res = []
    for pl, pu in itertools.product(cp, cp):
        lp = shaft_life("pinion_shaft", ps, pl, pu)
        if lp < need: continue
        for gl, gu in itertools.product(cg, cg):
            lg = shaft_life("gear_shaft", gsf, gl, gu)
            if lg < need: continue
            pairs = [(pl, gl), (pl, gu), (pu, gl), (pu, gu)] if strict else [(pl, gl), (pu, gu)]
            minwall = min(cd - (a.outside_mm + b.outside_mm) / 2.0 for a, b in pairs)
            if minwall < wall: continue
            cost = pl.outside_mm + pu.outside_mm + gl.outside_mm + gu.outside_mm
            res.append(dict(b=(pl, pu, gl, gu), cost=cost, margin=min(lp, lg) / need, wall=minwall))
    return res

# ----------------------------------------------------------------------------- 2D helpers
def _ccw_hull_idx(pts):
    P = sorted(set(pts))
    def cross(o, a, b): return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lower = []
    for p in P:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0: lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(P):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0: upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]

def hull_geom(circles):
    """Convex hull of discs (cx, cy, r) as ccw list of arcs and tangent lines."""
    pts = []
    for i, (cx, cy, r) in enumerate(circles):
        for k in range(360):
            a = math.radians(k)
            pts.append((round(cx + r*math.cos(a), 9), round(cy + r*math.sin(a), 9), i))
    H = _ccw_hull_idx(pts)
    seq = []
    for p in H:
        if not seq or seq[-1] != p[2]: seq.append(p[2])
    if len(seq) > 1 and seq[0] == seq[-1]: seq.pop()
    n = len(seq)
    if n == 1:
        return [("circle", circles[seq[0]])]
    tin = {}; tout = {}
    for k in range(n):
        i = seq[k]; j = seq[(k+1) % n]
        ci = np.array(circles[i][:2]); cj = np.array(circles[j][:2]); ri = circles[i][2]; rj = circles[j][2]
        d = cj - ci; L = np.linalg.norm(d); u = d / L
        n0 = np.array([u[1], -u[0]])
        b = (ri - rj) / L; a = math.sqrt(max(0.0, 1 - b*b))
        nn = a*n0 + b*u
        tout[k] = ci + ri*nn; tin[(k+1) % n] = cj + rj*nn
    segs = []
    for k in range(n):
        cx, cy, r = circles[seq[k]]
        a0 = math.atan2(tin[k][1] - cy, tin[k][0] - cx); a1 = math.atan2(tout[k][1] - cy, tout[k][0] - cx)
        da = (a1 - a0) % (2*math.pi)
        if 1e-6 < da < 2*math.pi - 1e-6:
            segs.append(("arc", (cx, cy, r), a0, a0 + da))
        segs.append(("line", tuple(tout[k]), tuple(tin[(k+1) % n])))
    return segs

def hull_wire(circles, z0=0.0):
    segs = hull_geom(circles)
    wp = cq.Workplane("XY", origin=(0, 0, z0))
    first = True
    for s in segs:
        if s[0] == "arc":
            (cx, cy, r), a0, a1 = s[1], s[2], s[3]
            p0 = (cx + r*math.cos(a0), cy + r*math.sin(a0)); p1 = (cx + r*math.cos(a1), cy + r*math.sin(a1))
            am = 0.5*(a0 + a1); pm = (cx + r*math.cos(am), cy + r*math.sin(am))
            if first: wp = wp.moveTo(*p0); first = False
            wp = wp.threePointArc(pm, p1)
        else:
            if first: wp = wp.moveTo(*s[1]); first = False
            wp = wp.lineTo(*s[2])
    return wp.close()

def hull_solid(circles, z0, z1):
    return hull_wire(circles, z0).extrude(z1 - z0)

def hull_samples(circles, step=0.5):
    out = []
    for s in hull_geom(circles):
        if s[0] == "arc":
            (cx, cy, r), a0, a1 = s[1], s[2], s[3]
            n = max(4, int(r*(a1 - a0)/step))
            for t in np.linspace(a0, a1, n, endpoint=False): out.append((cx + r*math.cos(t), cy + r*math.sin(t)))
        elif s[0] == "line":
            p, q = np.array(s[1]), np.array(s[2]); n = max(2, int(np.linalg.norm(q-p)/step))
            for t in np.linspace(0, 1, n, endpoint=False): out.append(tuple(p + t*(q-p)))
        else:
            (cx, cy, r) = s[1]
            for t in np.linspace(0, 2*math.pi, max(8, int(2*math.pi*r/step)), endpoint=False): out.append((cx + r*math.cos(t), cy + r*math.sin(t)))
    return np.array(out)

def rect_samples(x0, x1, y0, y1, step=0.5):
    pts = []
    for (ax, ay, bx, by) in ((x0,y0,x1,y0),(x1,y0,x1,y1),(x1,y1,x0,y1),(x0,y1,x0,y0)):
        n = max(2, int(math.hypot(bx-ax, by-ay)/step))
        for t in np.linspace(0, 1, n, endpoint=False): pts.append([ax + t*(bx-ax), ay + t*(by-ay)])
    return np.array(pts)

def inside_poly(poly, X, Y):
    x = np.asarray(X, float); y = np.asarray(Y, float)
    inside = np.zeros(x.shape, bool)
    xj, yj = poly[-1]
    for i in range(len(poly)):
        xi, yi = poly[i]
        cond = ((yi > y) != (yj > y))
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (xj - xi)*(y - yi)/(yj - yi) + xi
        inside ^= cond & (x < xint)
        xj, yj = xi, yi
    return inside

def dist_to_pts(pts, X, Y):
    X = np.asarray(X, float).ravel(); Y = np.asarray(Y, float).ravel()
    out = np.empty(len(X))
    for i in range(0, len(X), 1500):
        dx = X[i:i+1500, None] - pts[None, :, 0]; dy = Y[i:i+1500, None] - pts[None, :, 1]
        out[i:i+1500] = np.sqrt((dx*dx + dy*dy).min(axis=1))
    return out

def sdist(poly_pts, X, Y):
    d = dist_to_pts(poly_pts, X, Y)
    ins = inside_poly(poly_pts, np.asarray(X).ravel(), np.asarray(Y).ravel())
    return np.where(ins, d, -d)

def rect_dist_out(x, y, rx0, rx1, ry0, ry1):
    dx = np.maximum(np.maximum(rx0 - x, x - rx1), 0.0)
    dy = np.maximum(np.maximum(ry0 - y, y - ry1), 0.0)
    return np.hypot(dx, dy)


def rrect_samples(x0, x1, y0, y1, r, step=0.5):
    pts = []
    def arc(cx, cy, a0, a1):
        n = max(3, int(r*abs(a1 - a0)/step))
        for t in np.linspace(a0, a1, n, endpoint=False): pts.append([cx + r*math.cos(t), cy + r*math.sin(t)])
    def line(ax, ay, bx, by):
        n = max(2, int(math.hypot(bx-ax, by-ay)/step))
        for t in np.linspace(0, 1, n, endpoint=False): pts.append([ax + t*(bx-ax), ay + t*(by-ay)])
    line(x0 + r, y0, x1 - r, y0); arc(x1 - r, y0 + r, -math.pi/2, 0)
    line(x1, y0 + r, x1, y1 - r); arc(x1 - r, y1 - r, 0, math.pi/2)
    line(x1 - r, y1, x0 + r, y1); arc(x0 + r, y1 - r, math.pi/2, math.pi)
    line(x0, y1 - r, x0, y0 + r); arc(x0 + r, y0 + r, math.pi, 1.5*math.pi)
    return np.array(pts)

class Region:
    """Union of convex-ish polygons given by ordered boundary samples."""
    def __init__(self, polys):
        self.polys = polys
        keep_pts = []
        for i, p in enumerate(polys):
            keep = np.ones(len(p), bool)
            for j, q in enumerate(polys):
                if i != j: keep &= ~inside_poly(q, p[:, 0], p[:, 1])
            keep_pts.append(p[keep])
        self.bpts = np.concatenate(keep_pts)
    def inside(self, X, Y):
        X = np.asarray(X, float).ravel(); Y = np.asarray(Y, float).ravel()
        m = np.zeros(len(X), bool)
        for p in self.polys: m |= inside_poly(p, X, Y)
        return m
    def sdist(self, X, Y):
        d = dist_to_pts(self.bpts, X, Y)
        return np.where(self.inside(X, Y), d, -d)

def chamber_region(P):
    polys = [hull_samples(P["chamber_circles"])]
    w = P.get("well")
    if w:
        polys.append(rrect_samples(w["x0"], w["x1"], w["y0"], w["y1"], 4.0))
    return Region(polys)

# ----------------------------------------------------------------------------- CAD primitives
def rect_prism(x0, x1, y0, y1, z0, z1):
    return (cq.Workplane("XY", origin=(0, 0, z0)).center((x0+x1)/2.0, (y0+y1)/2.0)
            .rect(x1-x0, y1-y0).extrude(z1 - z0))

def cyl_z(x, y, r, z0, z1):
    return cq.Workplane("XY", origin=(x, y, z0)).circle(r).extrude(z1 - z0)

def cyl_y(x, z, r, y0, y1):
    return cq.Workplane("XZ", origin=(x, y0, z)).circle(r).extrude(-(y1 - y0))

def box(x0, x1, y0, y1, z0, z1):
    return rect_prism(x0, x1, y0, y1, z0, z1)

# ----------------------------------------------------------------------------- design
def tip_radius(m, z):
    return m * (z / 2.0 + 1.0)

def pick_seal(d_ext):
    best = None
    for s in cat.SEALS.values():
        if abs(s.shaft_mm - d_ext) < 1e-6 and (best is None or s.bore_mm < best.bore_mm):
            best = s
    return best

def hs_for(b):
    lo = (b.bore_mm + b.outside_mm) / 2.0 + 0.6
    hi = b.housing_shoulder_max_mm - 0.1
    return 0.5 * (lo + hi) if lo <= hi else hi

def design(o):
    gs = o["gear_set"]; m = gs["module_mm"]; z1 = gs["pinion_teeth"]; z2 = gs["gear_teeth"]
    cd = gs["centre_distance_mm"]; fw = gs["face_width_mm"]
    inst = o["installation"]
    P = dict(o=o, m=m, z1=z1, z2=z2, cd=cd, fw=fw)
    P["ra1"] = tip_radius(m, z1); P["ra2"] = tip_radius(m, z2)
    opts = bearing_options(o, True)
    if not opts: opts = bearing_options(o, False)
    if not opts: raise RuntimeError("no bearing choice")
    y_high = inst["space_mm"]["high"][1]; y_b = inst["base_top_y_mm"]
    holes = inst["tapped_holes_xz_mm"]
    xh_left = max(h[0] for h in holes if h[0] < cd/2.0); xh_right = min(h[0] for h in holes if h[0] >= cd/2.0)
    def geom(opt):
        pl, pu, gl, gu = opt["b"]
        R1c = max(P["ra1"], pl.outside_mm/2, pu.outside_mm/2) + 1.5
        R2c = max(P["ra2"], gl.outside_mm/2, gu.outside_mm/2) + 1.5
        y_top = min(y_high - 0.3, R2c + 5.0)
        w_L = max(3.4, min(WALL, -xh_left - 8.0 - R1c)); w_R = max(3.4, min(WALL, xh_right - 8.0 - cd - R2c))
        x_L = -(R1c + w_L); x_R = cd + R2c + w_R
        Rv = max(R1c, R2c)
        ok = (y_top - Rv >= 3.6) and (-y_b - Rv >= 3.6) and (xh_left <= x_L - 8.0 + 1e-9) and (xh_right >= x_R + 8.0 - 1e-9)
        return ok, R1c, R2c, y_top, x_L, x_R
    scored = []
    for opt in opts:
        ok = geom(opt)[0]
        pen = 0 if opt["margin"] >= 1.08 else 30
        scored.append((0 if ok else 1000, opt["cost"] + pen, opt))
    scored.sort(key=lambda t: (t[0], t[1]))
    opt = scored[0][2]
    ok, R1c, R2c, y_top, x_L, x_R = geom(opt)
    P["geom_ok"] = ok
    pl, pu, gl, gu = opt["b"]
    P["brg"] = dict(pl=pl, pu=pu, gl=gl, gu=gu)
    P["R1c"], P["R2c"], P["y_top"], P["x_L"], P["x_R"], P["y_b"] = R1c, R2c, y_top, x_L, x_R, y_b
    ps = o["pinion_shaft"]; gsf = o["gear_shaft"]
    ends = {}
    def mk(name, shaft, side, b, ext):
        sgn = -1 if side == 0 else 1
        zs = shaft["shoulders_z_mm"][side]; Lj = shaft["journal_length_mm"]
        e = dict(name=name, x=shaft["axis_x_mm"], zs=zs, sgn=sgn, b=b, B=b.width_mm, D=b.outside_mm, d=b.bore_mm, Lj=Lj, ext=ext)
        e["zbo"] = zs + sgn * b.width_mm
        e["zh"] = e["zbo"] + sgn * G
        e["hs"] = hs_for(b)
        e["zje"] = zs + sgn * Lj
        if ext:
            s = pick_seal(shaft["extension_diameter_mm"])
            e["seal"] = s
            e["zsi"] = e["zje"] + sgn * (G + 1.3)
            e["zso"] = e["zsi"] + sgn * 7.0
            e["zout"] = e["zso"] + sgn * 0.5
            e["zrel_end"] = e["zsi"]
        else:
            e["zbot"] = e["zje"] + sgn * (G + 1.5)
            e["zout"] = e["zbot"] + sgn * 4.5
            e["zrel_end"] = e["zbot"]
        ends[name] = e
    mk("pl", ps, 0, pl, True); mk("pu", ps, 1, pu, False)
    mk("gl", gsf, 0, gl, False); mk("gu", gsf, 1, gu, True)
    P["ends"] = ends
    P["z_cl"] = max(ends["pl"]["zs"], ends["gl"]["zs"])
    P["z_j"] = min(ends["pu"]["zs"], ends["gu"]["zs"])
    P["z_pl"] = P["z_cl"] - T_PLATE
    P["z_pc"] = P["z_j"] + T_COVER
    P["z_outL"] = min(ends["pl"]["zout"], ends["gl"]["zout"])
    P["z_outU"] = max(ends["pu"]["zout"], ends["gu"]["zout"])
    Rv = max(R1c, R2c)
    ring = min(4.0, y_top - Rv - 0.6, -y_b - Rv - 0.6, x_R - cd - R2c - 0.6)
    P["blk_ring"] = max(ring, 3.0)
    P["case_circles"] = [(0.0, 0.0, R1c + P["blk_ring"]), (cd, 0.0, R2c + P["blk_ring"])]
    P["cover_circles"] = [(0.0, 0.0, pu.outside_mm/2.0 + 4.0),
                          (cd, 0.0, max(gu.outside_mm, ends["gu"]["seal"].bore_mm)/2.0 + 4.0)]
    P["chamber_circles"] = [(0.0, 0.0, R1c), (cd, 0.0, R2c)]
    return P

# ----------------------------------------------------------------------------- plug planning
def _plan_plugs_once(P):
    cd = P["cd"]; ends = P["ends"]
    plug = cat.PLUGS[PLUG]
    rh = plug.thread_mm / 2.0; rcb = plug.collar_mm / 2.0 + 0.2; rblk = rcb + 3.4
    reg = chamber_region(P)
    blk = hull_samples(P["case_circles"] + well_circles(P))
    xs = np.arange(P["x_L"], P["x_R"] + 0.1, 1.0); ys = np.arange(P["y_b"], P["y_top"] + 0.1, 1.0)
    X, Y = np.meshgrid(xs, ys); Xf, Yf = X.ravel(), Y.ravel()
    s_ch = reg.sdist(Xf, Yf)
    pre = s_ch >= rh + 0.1
    Xf, Yf, s_ch = Xf[pre], Yf[pre], s_ch[pre]
    s_blk = sdist(blk, Xf, Yf)
    seats = [(ends["pl"]["x"], max(ends["pl"]["D"], ends["pl"]["seal"].bore_mm)/2.0), (ends["gl"]["x"], ends["gl"]["D"]/2.0)]
    d_seat = np.minimum(*[np.hypot(Xf - sx, Yf) - sr for sx, sr in seats])
    rect_fit = (Xf >= P["x_L"] + rblk + 0.5) & (Xf <= P["x_R"] - rblk - 0.5) & (Yf >= P["y_b"] + rblk + 0.5) & (Yf <= P["y_top"] - rblk - 0.5)
    y_low = float(reg.bpts[:, 1].min())
    bottom = Yf - rh - y_low
    out = dict(extra=[], drain=None, filler=None)
    ladder = [(4.0, 0.8, 1.2, 2.6, 2.0), (3.6, 0.7, 1.0, 2.7, 1.5), (3.3, 0.6, 1.0, 2.7, 1.5), (3.15, 0.5, 0.8, 2.8, 1.0), (3.05, 0.3, 0.6, 2.9, 0.6), (3.0, 0.2, 0.5, 2.95, 0.4), (2.6, 0.0, 0.3, 3.0, 0.0)]
    for ring, mh, bmin, bmax, mhf in ladder:
        in_base = s_blk >= rcb + ring
        seat_ok = d_seat >= rcb + ring
        dr = seat_ok & (in_base | rect_fit) & (s_ch >= rh + mh) & (bottom >= bmin) & (bottom <= bmax)
        if dr.any():
            idx = np.where(dr)[0]
            score = np.where(in_base[idx], 0.0, 50.0) + np.abs(Xf[idx] - cd)
            k = idx[np.argmin(score)]
            out["drain"] = (float(Xf[k]), float(Yf[k]))
            if not in_base[k]: out["extra"].append((float(Xf[k]), float(Yf[k]), rblk))
            break
    for ring, mh, bmin, bmax, mhf in ladder:
        in_base = s_blk >= rcb + ring
        seat_ok = d_seat >= rcb + ring
        fl = seat_ok & (in_base | rect_fit) & (s_ch >= rh + mhf) & (Yf - rh >= 2.0)
        if out["drain"] is not None:
            fl &= np.hypot(Xf - out["drain"][0], Yf - out["drain"][1]) >= 2*rcb + ring + 0.2
        if fl.any():
            idx = np.where(fl)[0]
            margin = np.minimum(s_ch[idx] - rh, d_seat[idx] - rcb - ring)
            score = np.where(in_base[idx], 100.0, 0.0) + np.minimum(margin, 15.0)
            k = idx[np.argmax(score)]
            out["filler"] = (float(Xf[k]), float(Yf[k]))
            if not in_base[k]: out["extra"].append((float(Xf[k]), float(Yf[k]), rblk))
            break
    return out

def well_circles(P):
    w = P.get("well")
    if not w: return []
    r = 4.0 + P["blk_ring"]
    return [(w["x0"] + 4.0, w["y0"] + 4.0, r), (w["x1"] - 4.0, w["y0"] + 4.0, r)]

def plan_plugs(P):
    P["well"] = None
    out = _plan_plugs_once(P)
    if out["drain"] is not None and out["filler"] is not None:
        return out
    # try a drain well below the gear circle
    avail = (-P["y_b"]) - P["R2c"] - 3.8
    best = out
    for delta in (min(avail, 3.0), min(avail, 6.0), min(avail, 9.0)):
        if delta < 1.0: break
        for w in (12.0, 16.0, 22.0):
            cd, R2c = P["cd"], P["R2c"]
            if w >= R2c - 10: continue
            y_f = -(R2c + delta)
            y_t = -math.sqrt(R2c**2 - w**2) + 1.5
            P["well"] = dict(x0=cd - w, x1=cd + w, y0=y_f, y1=y_t, delta=delta)
            o2 = _plan_plugs_once(P)
            if o2["drain"] is not None and o2["filler"] is not None:
                return o2
            if o2["drain"] is not None and best["drain"] is None: best = o2; best["_well"] = dict(P["well"])
    if "_well" in best: P["well"] = best.pop("_well")
    else: P["well"] = None
    if best["drain"] is None or best["filler"] is None:
        plug = cat.PLUGS[PLUG]; rcb = plug.collar_mm/2.0 + 0.2; rblk = rcb + 3.4
        if best["drain"] is None:
            best["drain"] = (P["cd"], -P["R2c"] + 6.8); best["extra"].append((best["drain"][0], best["drain"][1], rblk))
        if best["filler"] is None:
            best["filler"] = (P["cd"] + 0.5*P["R2c"], 0.55*P["R2c"]); best["extra"].append((best["filler"][0], best["filler"][1], rblk))
    return best

# ----------------------------------------------------------------------------- screw planning
def plan_screws(P, cover_r=36.5, sizes=("M4", "M3", "M5", "M6"), grid=1.0, margin=3.2, smin_base=12.0):
    cd = P["cd"]; ends = P["ends"]; inst = P["o"]["installation"]
    reg = chamber_region(P)
    ch = reg.bpts
    rc = rect_samples(P["x_L"], P["x_R"], P["y_b"], P["y_top"], 2.0)
    kb = hull_samples(P["cover_circles"], 1.0)
    xs = np.arange(P["x_L"] + 0.5, P["x_R"], 3.5); ys = np.arange(P["y_b"] + 0.5, P["y_top"], 3.5)
    X, Y = np.meshgrid(xs, ys); Xf, Yf = X.ravel(), Y.ravel()
    keep = reg.sdist(Xf, Yf) < 0
    jx = np.concatenate([Xf[keep], rc[::2, 0], ch[::3, 0]]); jy = np.concatenate([Yf[keep], rc[::2, 1], ch[::3, 1]])
    xs = np.arange(P["x_L"], P["x_R"] + 0.1, grid); ys = np.arange(P["y_b"], P["y_top"] + 0.1, grid)
    X, Y = np.meshgrid(xs, ys); cx, cy = X.ravel(), Y.ravel()
    d_rc = np.minimum(np.minimum(cx - P["x_L"], P["x_R"] - cx), np.minimum(cy - P["y_b"], P["y_top"] - cy))
    g = inst["guard_plate_mm"]
    d_guard = rect_dist_out(cx, cy, g["x"][0], g["x"][1], g["y"][0], g["y"][1])
    pu, gu = ends["pu"], ends["gu"]
    seat_c = [(pu["x"], pu["D"]/2.0), (gu["x"], max(gu["D"], gu["seal"].bore_mm)/2.0)]
    d_seat = np.minimum(*[np.hypot(cx - sx, cy) - sr for sx, sr in seat_c])
    # coarse prefilter on distance from chamber / block outlines (full signed distance only where needed)
    pre = (d_rc >= 4.0)
    cx, cy, d_rc, d_guard, d_seat = cx[pre], cy[pre], d_rc[pre], d_guard[pre], d_seat[pre]
    s_ch_c = reg.sdist(cx, cy)
    s_kb = sdist(kb, cx, cy)
    for size in sizes:
        sc = cat.SCREWS[size]
        rt = sc.thread_mm/2.0; rcl = sc.clearance_hole_mm/2.0; rcb = sc.counterbore_mm/2.0
        edge = max(rt, rcl) + margin
        ok = (d_rc >= edge) & (-s_ch_c >= rt + margin) & (d_seat >= rcl + margin) & (-s_kb >= rcb + 0.8) & (d_guard >= rcb + 0.8)
        idx = np.where(ok)[0]
        if len(idx) == 0: continue
        C = np.stack([cx[idx], cy[idx]], 1)
        cov = np.zeros((len(C), len(jx)), bool)
        for i in range(0, len(C), 400):
            dx = C[i:i+400, 0:1] - jx[None, :]; dy = C[i:i+400, 1:2] - jy[None, :]
            cov[i:i+400] = (dx*dx + dy*dy) <= cover_r**2
        cnt = cov.sum(axis=0)
        if (cnt == 0).any(): continue
        cnt = cnt.astype(float)
        wts = 1.0 / cnt**2
        unc = np.ones(len(jx), bool); chosen = []
        s_min = max(smin_base, 2*(rcb + 1.5))
        failed = False
        allowed = np.ones(len(C), bool)
        while unc.any():
            wu = (wts * unc).astype(np.float32)
            gain = cov.astype(np.float32) @ wu if len(C) * len(jx) < 4e7 else np.concatenate(
                [cov[i:i+2000].astype(np.float32) @ wu for i in range(0, len(C), 2000)])
            gain = np.where(allowed, gain, -1.0)
            c = int(np.argmax(gain))
            if gain[c] <= 0: failed = True; break
            chosen.append(c); unc &= ~cov[c]
            allowed &= np.hypot(C[:, 0] - C[c, 0], C[:, 1] - C[c, 1]) >= s_min
            if len(chosen) > 30: failed = True; break
        if failed: continue
        for c in list(chosen):
            rest = [k for k in chosen if k != c]
            if rest and cov[rest].any(axis=0).all(): chosen = rest
        pts_xy = [(float(C[c, 0]), float(C[c, 1])) for c in chosen]
        L = next(l for l in cat.SCREW_LENGTHS if l - T_COVER >= 1.5*sc.thread_mm + 0.3)
        return dict(size=size, L=L, pts=pts_xy)
    return None

# ----------------------------------------------------------------------------- builders
def end_bore_cut(e, z_face_in, z_face_out):
    sgn = e["sgn"]; x = e["x"]
    z_in = z_face_in - sgn * 2.0
    cut = cyl_z(x, 0, e["D"]/2.0, min(e["zh"], z_in), max(e["zh"], z_in))
    za = e["zh"] - sgn * 0.5; zb = e["zrel_end"]
    cut = cut.union(cyl_z(x, 0, e["hs"]/2.0, min(za, zb), max(za, zb)))
    if e["ext"]:
        za = e["zsi"] - sgn * 0.5; zb = z_face_out + sgn * 1.0
        cut = cut.union(cyl_z(x, 0, e["seal"].bore_mm/2.0, min(za, zb), max(za, zb)))
    return cut

def foot_tab(x_wall, x_end, z_lo, z_hi, y0, y1, fil_lo=True, fil_hi=True, R=FOOT_R):
    s = 1.0 if x_end > x_wall else -1.0
    xa, xb = sorted((x_wall - s*1.0, x_end))
    tab = box(xa, xb, y0, y1, z_lo, z_hi)
    for zc, dz, flag in ((z_hi, 1.0, fil_hi), (z_lo, -1.0, fil_lo)):
        if not flag: continue
        xs0, xs1 = sorted((x_wall - s*1.0, x_wall + s*R))
        z0, z1 = sorted((zc, zc + dz*R))
        fill = box(xs0, xs1, y0, y1, z0, z1)
        fill = fill.cut(cyl_y(x_wall + s*R, zc + dz*R, R, y0 - 1, y1 + 1))
        tab = tab.union(fill)
    return tab

def add_feet(case, P):
    inst = P["o"]["installation"]
    holes = inst["tapped_holes_xz_mm"]
    y0 = P["y_b"]; y1 = y0 + T_FOOT
    left = [h for h in holes if h[0] < P["cd"]/2.0]; right = [h for h in holes if h[0] >= P["cd"]/2.0]
    scr = cat.SCREWS[inst["foot_screw"]]
    z_j, z_pl = P["z_j"], P["z_pl"]
    for side, hs in (("L", left), ("R", right)):
        zs = [h[1] for h in hs]; xh = hs[0][0]
        z_lo = min(zs) - 10.0; z_hi = max(zs) + 10.0
        fl = fh = True
        if z_hi + FOOT_R > z_j - 0.5: z_hi = z_j; fh = False
        if z_lo - FOOT_R < z_pl + 0.5: z_lo = z_pl; fl = False
        x_end = xh - 10.0 if side == "L" else xh + 10.0
        x_wall = P["x_L"] if side == "L" else P["x_R"]
        case = case.union(foot_tab(x_wall, x_end, z_lo, z_hi, y0, y1, fl, fh))
    for (x, z) in holes:
        case = case.cut(cyl_y(x, z, scr.clearance_hole_mm/2.0, y0 - 1, y1 + 1))
    return case

def build_case(P, sp, plugs):
    ends = P["ends"]; cd = P["cd"]
    xL, xR, yb, yt = P["x_L"], P["x_R"], P["y_b"], P["y_top"]
    z_pl, z_j, z_cl, z_outL = P["z_pl"], P["z_j"], P["z_cl"], P["z_outL"]
    body = rect_prism(xL, xR, yb, yt, z_pl, z_j)
    circles = list(P["case_circles"]) + list(plugs["extra"]) + well_circles(P)
    body = body.union(hull_solid(circles, z_outL, z_pl))
    tool = hull_solid(P["chamber_circles"], z_cl, z_j + 5.0)
    w = P.get("well")
    if w:
        r4 = 4.0
        x0, x1, y0, y1 = w["x0"], w["x1"], w["y0"], w["y1"]
        k = 1.0 - math.sqrt(0.5)
        wb = (cq.Workplane("XY", origin=(0, 0, z_cl)).moveTo(x0, y1).lineTo(x0, y0 + r4)
              .threePointArc((x0 + r4*k, y0 + r4*k), (x0 + r4, y0)).lineTo(x1 - r4, y0)
              .threePointArc((x1 - r4*k, y0 + r4*k), (x1, y0 + r4)).lineTo(x1, y1).close().extrude(z_j + 5.0 - z_cl))
        tool = tool.union(wb)
    body = body.cut(tool)
    for k in ("pl", "gl"):
        body = body.cut(end_bore_cut(ends[k], z_cl, z_outL))
    body = add_feet(body, P)
    sc = cat.SCREWS[sp["size"]]
    depth = (sp["L"] - T_COVER) + 2.5
    for (x, y) in sp["pts"]:
        body = body.cut(cyl_z(x, y, sc.thread_mm/2.0, z_j - depth, z_j + 1.0))
    plug = cat.PLUGS[PLUG]
    for key in ("drain", "filler"):
        x, y = plugs[key]
        body = body.cut(cyl_z(x, y, plug.collar_mm/2.0 + 0.2, z_outL - 1.0, z_pl))
        body = body.cut(cyl_z(x, y, plug.thread_mm/2.0, z_pl - 0.5, z_cl + 2.0))
    return body

def build_cover(P, sp):
    ends = P["ends"]
    xL, xR, yb, yt = P["x_L"], P["x_R"], P["y_b"], P["y_top"]
    z_j, z_pc, z_outU = P["z_j"], P["z_pc"], P["z_outU"]
    body = rect_prism(xL, xR, yb, yt, z_j, z_pc)
    body = body.union(hull_solid(P["cover_circles"], z_pc, z_outU))
    for k in ("pu", "gu"):
        body = body.cut(end_bore_cut(ends[k], z_j, z_outU))
    sc = cat.SCREWS[sp["size"]]
    for (x, y) in sp["pts"]:
        body = body.cut(cyl_z(x, y, sc.clearance_hole_mm/2.0, z_j - 1.0, z_pc + 1.0))
    return body

def loc(shape, x, y, z):
    return shape.moved(cq.Location(cq.Vector(x, y, z)))

def catalogue_parts(P, sp, plugs):
    parts = []
    ends = P["ends"]
    for k in ("pl", "pu", "gl", "gu"):
        e = ends[k]
        s = cat.part(e["b"].designation).val()
        z0 = e["zs"] - e["B"] if e["sgn"] < 0 else e["zs"]
        parts.append((f"bearing_{k}", loc(s, e["x"], 0.0, z0)))
        if e["ext"]:
            sl = cat.part(e["seal"].designation).val()
            z0 = e["zsi"] - 7.0 if e["sgn"] < 0 else e["zsi"]
            parts.append((f"seal_{k}", loc(sl, e["x"], 0.0, z0)))
    for i, (x, y) in enumerate(sp["pts"]):
        s = cat.part(f"ISO 4762 {sp['size']}x{sp['L']}").val()
        parts.append((f"screw_{i}", loc(s, x, y, P["z_pc"])))
    for key in ("drain", "filler"):
        x, y = plugs[key]
        s = cat.part(PLUG).val().rotate(cq.Vector(0, 0, 0), cq.Vector(0, 1, 0), 180)
        parts.append((f"plug_{key}", loc(s, x, y, P["z_pl"])))
    return parts

def one_solid(wp):
    sol = wp.solids().vals()
    if len(sol) != 1:
        sol = sorted(sol, key=lambda s: -s.Volume())[:1]
    s = sol[0]
    try:
        if not s.isValid():
            s = s.fix()
    except Exception:
        pass
    return s

def build_model(order_path):
    o = load_order(order_path)
    P = design(o)
    plugs = plan_plugs(P)
    sp = None
    for margin in (3.8, 3.4, 3.2):
        sp = plan_screws(P, margin=margin)
        if sp is not None: break
    if sp is None: sp = plan_screws(P, smin_base=8.0)
    if sp is None: sp = plan_screws(P, cover_r=38.0, smin_base=8.0)
    if sp is None: sp = plan_screws(P, cover_r=39.0, smin_base=6.0, margin=3.05)
    if sp is None: sp = plan_screws(P, cover_r=40.0, smin_base=5.0, margin=3.0, sizes=("M3", "M4"))
    if sp is None: raise RuntimeError("no screw layout")
    case = one_solid(build_case(P, sp, plugs))
    cover = one_solid(build_cover(P, sp))
    parts = catalogue_parts(P, sp, plugs)
    return P, sp, plugs, case, cover, parts

def export_model(case, cover, parts, out):
    solids = [case, cover] + [p for _, p in parts]
    comp = cq.Compound.makeCompound(solids)
    cq.exporters.export(cq.Workplane(obj=comp), out)

def main(argv):
    if len(argv) != 2:
        raise SystemExit(__doc__)
    P, sp, plugs, case, cover, parts = build_model(argv[0])
    export_model(case, cover, parts, argv[1])

if __name__ == "__main__":
    main(sys.argv[1:])

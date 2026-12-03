
"""Design program for an enclosed spur gear unit to DG-07.

usage: python program.py <order>.json <out>.step
Reads an order, chooses bearings, seals, screws and plugs from the catalogue and designs a case
and a cover (aluminium, milled from plate). Writes every added part as a separate solid.
"""
import json, math, sys, os, itertools, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import catalogue as cat

GAP = 0.175      # axial gap behind each bearing (total play 0.35)
T_A = 3.5        # length of shoulder hole behind the bearing seat
M_S = 1.5        # seal clearance beyond journal end
R_CLR = 1.5      # recess clearance beyond journal end
BACK = 4.0       # metal behind a blind recess
BOSS_W = 4.0     # wall around bores
T_E = 12.0       # case end plate
EAR_W = 4.0      # wall around tapped holes
EDGE_W = 4.0     # wall between clearance hole and plate edge
SEAL_REC = 0.5   # seal sits this far inside its bore end
CLR_TIP = 1.4    # clearance chamber wall to gear tip circle
T_C = 8.0        # cover plate
H_FOOT = 12.0    # foot thickness

def load_order(path):
    with open(path) as f:
        return json.load(f)

def gear_info(o):
    g = o["gear_set"]; m = g["module_mm"]
    z1, z2 = g["pinion_teeth"], g["gear_teeth"]
    return dict(m=m, z1=z1, z2=z2, cd=g["centre_distance_mm"], fw=g["face_width_mm"],
                ra1=m*(z1+2)/2.0, ra2=m*(z2+2)/2.0, rp1=m*z1/2.0, rp2=m*z2/2.0,
                alpha=math.radians(g["pressure_angle_deg"]))

def shaft_loads(o, which, sign=1.0):
    gi = gear_info(o)
    T = o["duty"]["input_torque_nm"]*1000.0
    Ft = T/gi["rp1"]; Fr = Ft*math.tan(gi["alpha"])
    if which == "pinion_shaft":
        loads = [(0.0, -sign*Fr, -sign*Ft)]
        bp = o["pinion_shaft"]["belt_pull"]
        loads.append((bp["at_z_mm"], bp["force_n"][0], bp["force_n"][1]))
    else:
        loads = [(0.0, sign*Fr, sign*Ft)]
        cp = o["gear_shaft"]["chain_pull"]
        loads.append((cp["at_z_mm"], cp["force_n"][0], cp["force_n"][1]))
    return loads

def bearing_loads(o, which, b_low, b_up, sign=1.0):
    sh = o[which]
    zl = sh["shoulders_z_mm"][0] - b_low.width_mm/2.0
    zu = sh["shoulders_z_mm"][1] + b_up.width_mm/2.0
    L = zu - zl
    R1 = np.zeros(2); R2 = np.zeros(2)
    for z, fx, fy in shaft_loads(o, which, sign):
        f = np.array([fx, fy])
        R1 += f*(zu - z)/L
        R2 += f*(z - zl)/L
    return float(np.hypot(*R1)), float(np.hypot(*R2))

def candidates(o, which):
    sh = o[which]; d = sh["journal_diameter_mm"]; L = sh["journal_length_mm"]
    return [b for b in cat.BEARINGS.values() if b.bore_mm == d and b.width_mm <= L + 1e-9]



def choose_bearings(o, gi):
    """pick the four bearings; returns dict"""
    req = o["duty"]["required_bearing_life_h"]
    wall = o["duty"]["wall_between_bearing_seats_mm"]
    cd = gi["cd"]
    ybase = abs(o["installation"]["base_top_y_mm"])
    ytop = o["installation"]["space_mm"]["high"][1]
    cp = candidates(o, "pinion_shaft"); cg = candidates(o, "gear_shaft")
    rows = []
    for pl, pu, gl, gu in itertools.product(cp, cp, cg, cg):
        if cd - pl.outside_mm/2 - gl.outside_mm/2 < wall - 1e-9: continue
        if cd - pu.outside_mm/2 - gu.outside_mm/2 < wall - 1e-9: continue
        geo = all(b.outside_mm/2 + BOSS_W <= min(ybase, ytop) for b in (pl, pu, gl, gu))
        rs = []
        for sign in (1.0, -1.0):
            r = []
            for (which, bl, bu) in (("pinion_shaft", pl, pu), ("gear_shaft", gl, gu)):
                n = o[which]["speed_rpm"]
                P1, P2 = bearing_loads(o, which, bl, bu, sign)
                r.append(cat.rating_life_hours(bl.dynamic_kn, max(P1, 1e-9), n)/req)
                r.append(cat.rating_life_hours(bu.dynamic_kn, max(P2, 1e-9), n)/req)
            rs.append(min(r))
        sumD = pl.outside_mm + pu.outside_mm + gl.outside_mm + gu.outside_mm
        rows.append((geo, rs[0], rs[1], sumD, dict(p_lo=pl, p_up=pu, g_lo=gl, g_up=gu)))
    if not rows:
        raise RuntimeError("no bearing combination")
    pool = [r for r in rows if r[0]] or rows
    okp = [r for r in pool if r[1] >= 1.0005]
    if not okp:
        okp = [max(pool, key=lambda r: r[1])]
        return okp[0][4]
    CAP = 1.6
    rstar = max(min(r[1], CAP) for r in okp)
    thr = max(1.0005, 0.97*rstar)
    cand = [r for r in okp if min(r[1], CAP) >= thr]
    # prefer combos that also hold with flipped tooth-force sign
    cand.sort(key=lambda r: (-(min(r[2], 1.0) >= 1.0), r[3], -r[1]))
    return cand[0][4]

def ds_for(b):
    lo = (b.bore_mm + b.outside_mm)/2.0
    hi = b.housing_shoulder_max_mm
    ds = round(((lo + hi)/2.0)*2)/2.0
    ds = min(max(ds, lo + 0.5), hi - 0.5)
    return ds

def seal_for(ext):
    opts = [s for s in cat.SEALS.values() if abs(s.shaft_mm - ext) < 1e-9]
    if not opts: raise RuntimeError("no seal")
    opts.sort(key=lambda s: s.bore_mm)
    return opts[0]

def make_layout(o, gi, brg):
    inst = o["installation"]
    L = {}
    L["cd"] = gi["cd"]
    shafts = {}
    for key, name, bl, bu in (("p", "pinion_shaft", brg["p_lo"], brg["p_up"]), ("g", "gear_shaft", brg["g_lo"], brg["g_up"])):
        sh = o[name]
        zs = {"lo": sh["shoulders_z_mm"][0], "up": sh["shoulders_z_mm"][1]}
        Lj = sh["journal_length_mm"]
        ext_side = "lo" if sh["end_z_mm"] < 0 else "up"
        seal = seal_for(sh["extension_diameter_mm"])
        d = dict(x=sh["axis_x_mm"], ext_side=ext_side, seal=seal, ext=sh["extension_diameter_mm"], J=sh["journal_diameter_mm"], Lj=Lj)
        for side, b in (("lo", bl), ("up", bu)):
            e = -1.0 if side == "lo" else 1.0
            z_s = zs[side]
            B = b.width_mm
            z_b = z_s + e*B
            z_sh = z_b + e*GAP
            z_je = z_s + e*Lj
            s = dict(b=b, e=e, zs=z_s, zb=z_b, z_sh=z_sh, z_je=z_je, ds=ds_for(b))
            if side == ext_side:
                u_si = max(B + GAP + T_A, Lj + M_S)
                s["z_si"] = z_s + e*u_si
                s["z_o"] = z_s + e*(u_si + seal.width_mm + SEAL_REC)
                s["ext"] = True
                s["rb"] = max(b.outside_mm, seal.bore_mm)/2.0 + BOSS_W
            else:
                s["z_rb"] = z_je + e*R_CLR
                s["z_o"] = s["z_rb"] + e*BACK
                s["ext"] = False
                s["rb"] = b.outside_mm/2.0 + BOSS_W
            d[side] = s
        shafts[key] = d
    L["shafts"] = shafts
    L["z_f"] = max(shafts["p"]["lo"]["zs"], shafts["g"]["lo"]["zs"]) + 1.0
    zs_min_up = min(shafts["p"]["up"]["zs"], shafts["g"]["up"]["zs"])
    L["z_j"] = zs_min_up - 1.0
    # chamber rectangle
    rbp = max(shafts["p"][s]["b"].outside_mm for s in ("lo","up"))/2.0
    rbg = max(shafts["g"][s]["b"].outside_mm for s in ("lo","up"))/2.0
    L["rbear"] = {"p": rbp, "g": rbg}
    xc0 = -max(gi["ra1"] + CLR_TIP, rbp + 0.5)
    xc1 = gi["cd"] + max(gi["ra2"] + CLR_TIP, rbg + 0.5)
    yc = max(gi["ra2"] + CLR_TIP, rbp + 0.5, rbg + 0.5)
    L["chamber"] = (xc0, xc1, -yc, yc)
    # feet
    holes = inst["tapped_holes_xz_mm"]
    xl = [h[0] for h in holes if h[0] < gi["cd"]/2.0]
    xr = [h[0] for h in holes if h[0] >= gi["cd"]/2.0]
    sc = cat.SCREWS[inst["foot_screw"]]
    L["foot_screw"] = sc
    L["holes"] = [tuple(h) for h in holes]
    xh_l = max(xl); xh_r = min(xr)
    cbr = sc.counterbore_mm/2.0
    x0 = max(xc0 - 8.0, xh_l + cbr + 0.5)
    x1 = min(xc1 + 8.0, xh_r - cbr - 0.5)
    ytop = inst["space_mm"]["high"][1]
    y1 = min(yc + 8.0, ytop)
    y0 = inst["base_top_y_mm"]
    L["outline"] = (x0, x1, y0, y1)
    rh_foot = sc.clearance_hole_mm/2.0
    L["pad"] = max(9.0, rh_foot + 4.0)
    L["pad_z"] = max(8.5, rh_foot + 4.0)
    zh_max = max(h[1] for h in holes)
    need_j = zh_max + L["pad_z"]
    if need_j > L["z_j"]:
        L["z_j"] = min(zs_min_up, need_j)
    return L


def place_ears(o, gi, L, size="M4", cover_r=37.0, step=2.5, bands=(0.0, 2.5, 5.5)):
    sc = cat.SCREWS[size]
    x0, x1, y0, y1 = L["outline"]
    xc0, xc1, yc0, yc1 = L["chamber"]
    cd = gi["cd"]
    r_ear = sc.thread_mm/2.0 + EAR_W
    r_cl = sc.clearance_hole_mm/2.0
    cb = sc.counterbore_mm/2.0
    inst = o["installation"]
    ybase = inst["base_top_y_mm"]
    gp = inst["guard_plate_mm"]
    gx0, gx1 = gp["x"]; gy0, gy1 = gp["y"]
    keep = []
    keep.append((0.0, 0.0, gi["ra1"] + 1.5 + r_ear))
    keep.append((cd, 0.0, gi["ra2"] + 1.5 + r_ear))
    for k, x in (("p", 0.0), ("g", cd)):
        keep.append((x, 0.0, L["rbear"][k] + 1.0 + r_ear))
        s = L["shafts"][k]["up"]
        keep.append((x, 0.0, s["rb"] + cb + 1.0))
    for k in ("p", "g"):
        s = L["shafts"][k]
        if s["ext_side"] == "up":
            keep.append((s["x"], 0.0, s["ext"]/2.0 + cb + 1.0))
    m_edge = r_cl + EDGE_W
    cands = []
    def add(x, y):
        if x < x0 + m_edge or x > x1 - m_edge or y < y0 + m_edge or y > y1 - m_edge: return
        for (cx, cy, rr) in keep:
            if math.hypot(x - cx, y - cy) < rr: return
        if y - cb - 0.5 < ybase: return
        if L.get("guard_shadow", False) and gx0 - cb - 0.5 <= x <= gx1 + cb + 0.5 and gy0 - cb - 0.5 <= y <= gy1 + cb + 0.5: return
        for q in cands:
            if abs(q[0]-x) < 1e-6 and abs(q[1]-y) < 1e-6: return
        cands.append((x, y))
    for a0 in bands:
        a = m_edge + a0 + 1e-6
        xs = np.arange(x0 + a, x1 - a + 1e-9, step)
        ys = np.arange(y0 + a, y1 - a + 1e-9, step)
        for x in xs:
            add(float(x), y1 - a); add(float(x), y0 + a)
        for y in ys:
            add(x0 + a, float(y)); add(x1 - a, float(y))
    pts = []
    gx = np.arange(x0 + 0.5, x1, 2.0)
    gy = np.arange(y0 + 0.5, y1, 2.0)
    for xx in gx:
        for yy in gy:
            if xc0 < xx < xc1 and yc0 < yy < yc1: continue
            pts.append((xx, yy))
    for xx in (x0, x1):
        for yy in (y0, y1):
            pts.append((xx, yy))
    pts = np.array(pts)
    if not cands:
        return None
    C = np.array(cands)
    D = np.hypot(pts[:, None, 0] - C[None, :, 0], pts[:, None, 1] - C[None, :, 1])
    cover = D <= cover_r
    covered = np.zeros(len(pts), bool)
    chosen = []
    min_sp = 2*cb + 2.5
    while not covered.all():
        gain = (cover & ~covered[:, None]).sum(axis=0).astype(float)
        for i in chosen:
            gain[np.hypot(C[:, 0] - C[i, 0], C[:, 1] - C[i, 1]) < min_sp] = -1
        j = int(np.argmax(gain))
        if gain[j] <= 0:
            return None
        chosen.append(j)
        covered |= cover[:, j]
    for j in list(chosen):
        rest = [i for i in chosen if i != j]
        if rest and (cover[:, rest].any(axis=1)).all():
            chosen.remove(j)
    return dict(size=size, pos=[(float(C[j, 0]), float(C[j, 1])) for j in chosen], r_ear=r_ear)


def seg_point_dist(a, b, p):
    a = np.asarray(a, float); b = np.asarray(b, float); p = np.asarray(p, float)
    ab = b - a
    t = np.clip(np.dot(p - a, ab)/max(np.dot(ab, ab), 1e-12), 0, 1)
    return float(np.linalg.norm(a + t*ab - p))


def place_plugs(o, gi, L, ears, plug="DIN 908 M10x1", avoid_guard=True, min_slack=0.5, need_vis=True):
    pl = cat.PLUGS[plug]
    rh = pl.thread_mm/2.0
    rc = pl.collar_mm/2.0
    x0, x1, y0, y1 = L["outline"]
    xc0, xc1, yc0, yc1 = L["chamber"]
    z_f = L["z_f"]
    z_out = z_f - T_E
    z_tip = z_out + pl.thread_length_mm
    tunnel = z_f - z_tip
    oil = [tuple(p) for p in o["oil_space_points_mm"]]
    ears_xy = ears["pos"]; r_ear = ears["r_ear"]
    bosses = []
    for k in ("p", "g"):
        s = L["shafts"][k]
        bosses.append((s["x"], 0.0, s["lo"]["rb"] + rc + 1.0))
        bosses.append((s["x"], 0.0, s["lo"]["b"].outside_mm/2.0 + rh + 3.5))
    def vis_counts(xp, yp):
        res = []
        for sd in (0.0, 0.5, 1.0, 2.0, min(3.0, tunnel - 0.3)):
            z0 = z_tip + sd
            cnt = 0
            for (ox, oy, oz) in oil:
                if oz <= z_f + 0.5: continue
                t = (z_f - z0)/(oz - z0)
                lat = math.hypot(ox - xp, oy - yp)*t
                if lat > rh - 0.6: continue
                mx, my = xp + (ox - xp)*t, yp + (oy - yp)*t
                blocked = False
                for (ex, ey) in ears_xy:
                    if seg_point_dist((mx, my), (ox, oy), (ex, ey)) < r_ear + 0.3:
                        blocked = True; break
                if blocked: continue
                cnt += 1
            res.append(cnt)
        return res
    def visible(xp, yp):
        return min(vis_counts(xp, yp)) >= 1
    def slack_grid(X, Y, drain):
        sl = np.minimum(X - (xc0 + rh + 1.5), (xc1 - rh - 1.5) - X)
        if not drain:
            sl = np.minimum(sl, Y - (yc0 + rh + 1.0))
        sl = np.minimum(sl, (yc1 - rh - 1.5) - Y)
        sl = np.minimum(sl, X - (x0 + rc + 1.0)); sl = np.minimum(sl, (x1 - rc - 1.0) - X)
        sl = np.minimum(sl, Y - (y0 + rc + 1.0)); sl = np.minimum(sl, (y1 - rc - 1.0) - Y)
        for (cx, cy, rr) in bosses:
            sl = np.minimum(sl, np.hypot(X - cx, Y - cy) - rr)
        for (ex, ey) in ears_xy:
            sl = np.minimum(sl, np.hypot(X - ex, Y - ey) - (r_ear + rh + 1.5))
        if avoid_guard:
            gp = o["installation"]["guard_plate_mm"]
            gx0, gx1 = gp["x"]; gy0, gy1 = gp["y"]
            m = rc + 0.5
            dx = np.maximum(np.maximum(gx0 - X, X - gx1), 0.0); dy = np.maximum(np.maximum(gy0 - Y, Y - gy1), 0.0)
            sl = np.minimum(sl, np.hypot(dx, dy) - m)
        return sl
    res = {}
    yd = yc0 + 1.0 + rh
    xs = np.arange(xc0 + 3, xc1 - 3, 1.0)
    sl = slack_grid(xs, np.full_like(xs, yd), True)
    order = np.argsort(-sl)
    found = None; bests = -1e9
    for i in order[:200]:
        if sl[i] < min_slack: break
        vc = vis_counts(float(xs[i]), yd)
        if need_vis and min(vc) < 1: continue
        sc = min(sl[i], 4.0) + 1.5*(vc[0] + vc[1])
        if sc > bests:
            bests = sc; found = (float(xs[i]), yd)
    if found is None:
        return None
    res["drain"] = found
    gx = np.arange(xc0 + 3, xc1 - 3, 2.0)
    gy = np.arange(rh + 1.0, yc1 - rh - 1.0, 2.0)
    X, Y = np.meshgrid(gx, gy)
    X = X.ravel(); Y = Y.ravel()
    sl = slack_grid(X, Y, False)
    sl = np.where(np.hypot(X - found[0], Y - found[1]) < 2*rc + 2.0, -1.0, sl)
    score = sl + 0.02*Y
    order = np.argsort(-score)
    fnd = None; bests = -1e9
    for i in order[:600]:
        if sl[i] < min_slack: break
        vc = vis_counts(float(X[i]), float(Y[i]))
        if need_vis and min(vc) < 1: continue
        sc = min(sl[i], 4.0) + 1.5*(vc[0] + vc[1]) + 0.02*Y[i]
        if sc > bests:
            bests = sc; fnd = (float(X[i]), float(Y[i]))
    if fnd is None:
        return None
    res["filler"] = fnd
    res["plug"] = plug
    return res

import cadquery as cq

def mkbox(x0, x1, y0, y1, z0, z1):
    return cq.Solid.makeBox(x1-x0, y1-y0, z1-z0, cq.Vector(x0, y0, z0))

def mkcylz(x, y, z0, z1, r):
    return cq.Solid.makeCylinder(r, z1-z0, cq.Vector(x, y, z0), cq.Vector(0, 0, 1))

def mkcyly(x, z, y0, y1, r):
    return cq.Solid.makeCylinder(r, y1-y0, cq.Vector(x, y0, z), cq.Vector(0, 1, 0))

def fuse_all(base, items):
    if not items: return base
    return base.fuse(*items).clean()

def cut_all(base, items):
    if not items: return base
    return base.cut(*items).clean()

def screw_len(size, plate):
    sc = cat.SCREWS[size]
    need = plate + 1.5*sc.thread_mm
    for l in cat.SCREW_LENGTHS:
        if l >= need - 1e-9:
            return l
    raise RuntimeError("no screw length")

def build_case(o, gi, L, ears, plugs):
    x0, x1, y0, y1 = L["outline"]
    xc0, xc1, yc0, yc1 = L["chamber"]
    z_f, z_j = L["z_f"], L["z_j"]
    z_out = z_f - T_E
    sc = cat.SCREWS[ears["size"]]
    r_ear = ears["r_ear"]
    body = mkbox(x0, x1, y0, y1, z_out, z_j)
    body = body.cut(mkbox(xc0, xc1, yc0, yc1, z_f, z_j + 1.0))
    add = []
    for (ex, ey) in ears["pos"]:
        add.append(mkcylz(ex, ey, z_f - 0.5, z_j, r_ear))
    for k in ("p", "g"):
        s = L["shafts"][k]
        add.append(mkcylz(s["x"], 0.0, s["lo"]["z_o"], z_out + 1.0, s["lo"]["rb"]))
    # feet
    holes = L["holes"]
    pad = L["pad"]
    left = [h for h in holes if h[0] < gi["cd"]/2.0]
    right = [h for h in holes if h[0] >= gi["cd"]/2.0]
    for grp, sgn in ((left, -1), (right, 1)):
        if not grp:
            continue
        xh = min(h[0] for h in grp) if sgn < 0 else max(h[0] for h in grp)
        zlo = min(h[1] for h in grp) - L["pad_z"]
        zhi = max(h[1] for h in grp) + L["pad_z"]
        # inner link box limited to the z range of the case body
        zl2 = max(zlo, z_out); zh2 = min(zhi, z_j)
        if sgn < 0:
            add.append(mkbox(xh - pad, x0, y0, y0 + H_FOOT, zlo, zhi))
            add.append(mkbox(x0 - 1.0, x0 + 1.0, y0, y0 + H_FOOT, zl2, zh2))
        else:
            add.append(mkbox(x1, xh + pad, y0, y0 + H_FOOT, zlo, zhi))
            add.append(mkbox(x1 - 1.0, x1 + 1.0, y0, y0 + H_FOOT, zl2, zh2))
    body = fuse_all(body, add)
    cuts = []
    for k in ("p", "g"):
        s = L["shafts"][k]
        sd = s["lo"]
        b = sd["b"]
        cuts.append(mkcylz(s["x"], 0.0, sd["z_sh"], z_f + 0.5, b.outside_mm/2.0))
        if sd["ext"]:
            cuts.append(mkcylz(s["x"], 0.0, sd["z_si"] - 0.0, sd["z_sh"] + 0.01, sd["ds"]/2.0))
            cuts.append(mkcylz(s["x"], 0.0, sd["z_o"] - 1.0, sd["z_si"] + 0.01, s["seal"].bore_mm/2.0))
        else:
            cuts.append(mkcylz(s["x"], 0.0, sd["z_rb"], sd["z_sh"] + 0.01, sd["ds"]/2.0))
    # tapped holes
    Ls = screw_len(ears["size"], T_C)
    Hd = (Ls - T_C) + 2.5
    for (ex, ey) in ears["pos"]:
        cuts.append(mkcylz(ex, ey, z_j - Hd, z_j + 1.0, sc.thread_mm/2.0))
    # plug holes
    pl = cat.PLUGS[plugs["plug"]]
    for key in ("drain", "filler"):
        px, py = plugs[key]
        cuts.append(mkcylz(px, py, z_out - 1.0, z_f + 0.5, pl.thread_mm/2.0))
    # foot holes
    fs = L["foot_screw"]
    for (hx, hz) in holes:
        cuts.append(mkcyly(hx, hz, y0 - 1.0, y0 + H_FOOT + 1.0, fs.clearance_hole_mm/2.0))
    body = cut_all(body, cuts)
    return body

def build_cover(o, gi, L, ears):
    x0, x1, y0, y1 = L["outline"]
    z_j = L["z_j"]
    sc = cat.SCREWS[ears["size"]]
    plate = mkbox(x0, x1, y0, y1, z_j, z_j + T_C)
    add = []
    for k in ("p", "g"):
        s = L["shafts"][k]
        add.append(mkcylz(s["x"], 0.0, z_j + T_C - 1.0, s["up"]["z_o"], s["up"]["rb"]))
    body = fuse_all(plate, add)
    cuts = []
    for k in ("p", "g"):
        s = L["shafts"][k]
        sd = s["up"]
        b = sd["b"]
        cuts.append(mkcylz(s["x"], 0.0, z_j - 1.0, sd["z_sh"], b.outside_mm/2.0))
        if sd["ext"]:
            cuts.append(mkcylz(s["x"], 0.0, sd["z_sh"] - 0.01, sd["z_si"], sd["ds"]/2.0))
            cuts.append(mkcylz(s["x"], 0.0, sd["z_si"] - 0.01, sd["z_o"] + 1.0, s["seal"].bore_mm/2.0))
        else:
            cuts.append(mkcylz(s["x"], 0.0, sd["z_sh"] - 0.01, sd["z_rb"], sd["ds"]/2.0))
    for (ex, ey) in ears["pos"]:
        cuts.append(mkcylz(ex, ey, z_j - 1.0, z_j + T_C + 1.0, sc.clearance_hole_mm/2.0))
    return cut_all(body, cuts)

def tr(shape, dx, dy, dz):
    return shape.moved(cq.Location(cq.Vector(dx, dy, dz)))

# ---------------------------------------------------------------- mirrored design
def mirror_order(o):
    import copy
    d = copy.deepcopy(o)
    for name in ("pinion_shaft", "gear_shaft"):
        sh = d[name]
        z0, z1 = sh["shoulders_z_mm"]
        sh["shoulders_z_mm"] = [-z1, -z0]
        sh["end_z_mm"] = -sh["end_z_mm"]
        for key in ("belt_pull", "chain_pull"):
            if key in sh:
                sh[key]["at_z_mm"] = -sh[key]["at_z_mm"]
    inst = d["installation"]
    inst["tapped_holes_xz_mm"] = [[h[0], -h[1]] for h in inst["tapped_holes_xz_mm"]]
    g = inst["guard_plate_mm"]
    g["z"] = [-g["z"][1], -g["z"][0]]
    lo, hi = inst["space_mm"]["low"], inst["space_mm"]["high"]
    inst["space_mm"]["low"] = [lo[0], lo[1], -hi[2]]
    inst["space_mm"]["high"] = [hi[0], hi[1], -lo[2]]
    d["oil_space_points_mm"] = [[p[0], p[1], -p[2]] for p in d["oil_space_points_mm"]]
    return d

def plan(od):
    """od: order in design coordinates (cover on the +z side)"""
    gi = gear_info(od)
    b = choose_bearings(od, gi)
    L = make_layout(od, gi, b)
    e = None
    narrow = (0.0, 2.5, 5.5)
    wide = (0.0, 2.5, 5.5, 8.5, 12.5, 18.5)
    attempts = [("M4", narrow, 36.0), ("M3", narrow, 36.0),
                ("M4", wide, 36.0), ("M3", wide, 36.0),
                ("M4", narrow, 37.0), ("M3", narrow, 37.0),
                ("M4", wide, 37.0), ("M3", wide, 37.0), ("M5", narrow, 37.0),
                ("M4", wide, 38.5), ("M3", wide, 38.5), ("M3", wide, 39.3), ("M4", wide, 39.3)]
    for sz, bands, cr in attempts:
        e = place_ears(od, gi, L, size=sz, cover_r=cr, bands=bands)
        if e is not None:
            e["cover_r"] = cr
            break
    if e is None:
        raise RuntimeError("no screw layout")
    pg = None
    for kw in (dict(), dict(avoid_guard=False), dict(avoid_guard=False, min_slack=0.2),
               dict(avoid_guard=False, min_slack=0.0), dict(avoid_guard=False, min_slack=0.0, need_vis=False)):
        pg = place_plugs(od, gi, L, e, **kw)
        if pg is not None:
            break
    if pg is None:
        raise RuntimeError("no plug place")
    return gi, b, L, e, pg

def build_actual(od, gi, L, ears, plugs):
    """returns (custom dict, std list) in actual coordinates (z flipped back)"""
    parts_d = {"case": build_case(od, gi, L, ears, plugs), "cover": build_cover(od, gi, L, ears)}
    custom = {}
    for k, v in parts_d.items():
        m = v.mirror("XY")
        sols = m.Solids()
        custom[k] = sols[0] if len(sols) == 1 else m
    std = []
    for k in ("p", "g"):
        s = L["shafts"][k]
        for side in ("lo", "up"):
            sd = s[side]
            b = sd["b"]
            z0d = min(sd["zs"], sd["zb"])
            z0 = -(z0d + b.width_mm)
            std.append((f"bearing_{k}_{side}", tr(cat.part(b.designation).val(), s["x"], 0.0, z0)))
        sd = s[s["ext_side"]]
        z0d = min(sd["z_si"], sd["z_si"] + sd["e"]*s["seal"].width_mm)
        z0 = -(z0d + s["seal"].width_mm)
        std.append((f"seal_{k}", tr(cat.part(s["seal"].designation).val(), s["x"], 0.0, z0)))
    Ls = screw_len(ears["size"], T_C)
    des = f"ISO 4762 {ears['size']}x{Ls}"
    for i, (ex, ey) in enumerate(ears["pos"]):
        sc = cat.part(des).val().rotate(cq.Vector(0, 0, 0), cq.Vector(0, 1, 0), 180)
        std.append((f"screw_{i}", tr(sc, ex, ey, -(L["z_j"] + T_C))))
    z_out = -(L["z_f"] - T_E)
    for key in ("drain", "filler"):
        px, py = plugs[key]
        p = cat.part(plugs["plug"]).val()
        std.append((f"plug_{key}", tr(p, px, py, z_out)))
    return custom, std

def _valid(custom):
    for k, v in custom.items():
        try:
            if (not v.isValid()) or len(v.Solids()) != 1 or v.Volume() <= 0:
                return False
        except Exception:
            return False
    return True

def make_model(o):
    global T_E, T_C, BOSS_W, CLR_TIP, EAR_W, EDGE_W, BACK
    od = mirror_order(o)
    last = None
    variants = [(12.0, 8.0, 4.0, 1.4, 4.0, 4.0, 4.0), (12.5, 8.0, 4.0, 1.4, 4.0, 4.0, 4.0),
                (12.0, 8.0, 3.6, 1.4, 3.6, 3.6, 3.6), (12.0, 9.0, 3.5, 1.5, 3.5, 3.5, 3.5)]
    for (te, tc, bw, ct, ew, edw, bk) in variants:
        T_E, T_C, BOSS_W, CLR_TIP, EAR_W, EDGE_W, BACK = te, tc, bw, ct, ew, edw, bk
        try:
            gi, b, L, e, pg = plan(od)
            custom, std = build_actual(od, gi, L, e, pg)
            if _valid(custom):
                return dict(od=od, gi=gi, brg=b, L=L, ears=e, plugs=pg, custom=custom, std=std)
        except Exception as ex:
            last = ex
    if last is not None:
        raise last
    raise RuntimeError("no valid model")

def main(argv):
    order_path, out_path = argv[1], argv[2]
    o = load_order(order_path)
    m = make_model(o)
    solids = list(m["custom"].values()) + [s for _, s in m["std"]]
    comp = cq.Compound.makeCompound(solids)
    cq.exporters.export(cq.Workplane(obj=comp), out_path)

if __name__ == "__main__":
    main(sys.argv)

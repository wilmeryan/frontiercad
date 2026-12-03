
import sys, os, json, math, itertools
import numpy as np
import cadquery as cq

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.insert(0, os.getcwd())
import catalogue as cat

# ----------------------------------------------------------------- constants
WALL = 4.0          # wall of case/cover
C_RUN = 1.5         # running clearance gear tip -> chamber wall
G_HALF = 0.175      # half of the axial play
PLATE_CASE = 12.0   # thickness of the thin end wall of the case (plug thread 8 + 4 free)
PLATE_COVER = 8.0   # thickness of the cover plate
PLUG = "DIN 908 M10x1"
SCREW = "M4"
HOLE_FOOT_PAD = 9.5   # foot pad extends this far from hole axis
T_FOOT = 12.0

# ----------------------------------------------------------------- order data
class Shaft:
    pass

def load(path):
    with open(path) as f:
        o = json.load(f)
    gs = o["gear_set"]
    G = dict(m=gs["module_mm"], z1=gs["pinion_teeth"], z2=gs["gear_teeth"], a=gs["centre_distance_mm"],
             W=gs["face_width_mm"], alpha=math.radians(gs["pressure_angle_deg"]))
    G["R1"] = G["m"] * (G["z1"] + 2) / 2.0
    G["R2"] = G["m"] * (G["z2"] + 2) / 2.0
    G["r1"] = G["m"] * G["z1"] / 2.0
    shafts = []
    for key, pull in (("pinion_shaft", "belt_pull"), ("gear_shaft", "chain_pull")):
        s = o[key]
        S = Shaft()
        S.key = key
        S.x = s["axis_x_mm"]; S.n = s["speed_rpm"]
        S.d = s["journal_diameter_mm"]; S.L = s["journal_length_mm"]
        S.zs1, S.zs2 = s["shoulders_z_mm"]
        S.dsh = s["shoulder_diameter_mm"]; S.d1 = s["extension_diameter_mm"]
        S.zend = s["end_z_mm"]
        S.ext = -1 if S.zend < 0 else 1
        S.pull = (s[pull]["force_n"][0], s[pull]["force_n"][1], s[pull]["at_z_mm"])
        shafts.append(S)
    return o, G, shafts[0], shafts[1]

def tooth_forces(o, G):
    T = o["duty"]["input_torque_nm"] * 1000.0
    Ft = T / G["r1"]
    Fr = Ft * math.tan(G["alpha"])
    return Ft, Fr

def reactions(forces, za, zb):
    L = zb - za
    Rb = [0.0, 0.0]; tot = [0.0, 0.0]
    for fx, fy, z in forces:
        Rb[0] += fx * (z - za) / L; Rb[1] += fy * (z - za) / L
        tot[0] += fx; tot[1] += fy
    Ra = [tot[0] - Rb[0], tot[1] - Rb[1]]
    return Ra, Rb

def shaft_lives(o, G, S, is_pinion, blo, bup, sign=1.0):
    Ft, Fr = tooth_forces(o, G)
    if is_pinion:
        f = [(-Fr * sign, -Ft * sign, 0.0)]
    else:
        f = [(Fr * sign, Ft * sign, 0.0)]
    f.append(S.pull)
    za = S.zs1 - blo.width_mm / 2.0
    zb = S.zs2 + bup.width_mm / 2.0
    Ra, Rb = reactions(f, za, zb)
    Pa = math.hypot(*Ra); Pb = math.hypot(*Rb)
    la = cat.rating_life_hours(blo.dynamic_kn, max(Pa, 1e-9), S.n)
    lb = cat.rating_life_hours(bup.dynamic_kn, max(Pb, 1e-9), S.n)
    return la, lb

def bearing_candidates(S):
    out = []
    for b in cat.BEARINGS.values():
        if abs(b.bore_mm - S.d) < 1e-9 and b.width_mm <= S.L + 1e-9 and b.shaft_shoulder_min_mm <= S.dsh + 1e-9:
            out.append(b)
    return out

def select_bearings(o, G, P, Q):
    req = o["duty"]["required_bearing_life_h"]
    wall = o["duty"]["wall_between_bearing_seats_mm"]
    a = G["a"]
    pairs = []
    for S, isp in ((P, True), (Q, False)):
        cands = bearing_candidates(S)
        if not cands:
            # fall back to any bearing with the right bore that fits the journal length
            cands = [b for b in cat.BEARINGS.values() if abs(b.bore_mm - S.d) < 1e-9]
        lst = []
        for blo in cands:
            for bup in cands:
                l1 = shaft_lives(o, G, S, isp, blo, bup, 1.0)
                l2 = shaft_lives(o, G, S, isp, blo, bup, -1.0)
                r_main = min(l1) / req
                r_both = min(min(l1), min(l2)) / req
                lst.append((blo, bup, r_main, r_both))
        pairs.append(lst)
    for stage, wmode in ((0, "strict"), (0, "pair"), (1, "strict"), (1, "pair"), (2, "strict"), (2, "pair"), (3, None)):
        best = None
        for (plo, pup, pm, pb) in pairs[0]:
            for (glo, gup, gm, gb) in pairs[1]:
                Dp = max(plo.outside_mm, pup.outside_mm)
                Dg = max(glo.outside_mm, gup.outside_mm)
                if wmode == "strict":
                    w_actual = a - (Dp + Dg) / 2.0
                else:
                    w_actual = min(a - (plo.outside_mm + glo.outside_mm) / 2.0, a - (pup.outside_mm + gup.outside_mm) / 2.0)
                if wmode is not None and w_actual < wall - 1e-9:
                    continue
                rm = min(pm, gm); rb = min(pb, gb)
                if stage == 0 and rm < 1.0: continue
                if stage == 1 and rm < 0.97: continue
                tier = 0
                if rb >= 1.0: tier += 1
                if rm >= 1.05: tier += 1
                if rb >= 1.05: tier += 1
                if stage >= 2:
                    score = (min(rm, 1.4), -(Dp + Dg))
                else:
                    score = (tier, min(rm, 1.4), -(Dp + Dg))
                if best is None or score > best[0]:
                    best = (score, (plo, pup, glo, gup), rm, rb, w_actual)
        if best is not None:
            return best
    return None

def housing_shoulder_dia(b):
    lo = (b.bore_mm + b.outside_mm) / 2.0 + 1.0
    hi = b.housing_shoulder_max_mm - 0.5
    return round((lo + hi) / 2.0, 1)

def pick_seal(d1):
    c = [s for s in cat.SEALS.values() if abs(s.shaft_mm - d1) < 1e-9]
    c.sort(key=lambda s: s.bore_mm)
    return c[0]


# ----------------------------------------------------------------- layout
class Lay:
    pass

def compute_layout(o, G, P, Q, bs):
    """bs = (p_lo, p_up, g_lo, g_up) bearings. Everything in mm."""
    L = Lay()
    L.G = G; L.P = P; L.Q = Q
    L.b = dict(p_lo=bs[0], p_up=bs[1], g_lo=bs[2], g_up=bs[3])
    L.a = G["a"]
    inst = o["installation"]
    L.base_y = inst["base_top_y_mm"]
    L.space_lo = inst["space_mm"]["low"]; L.space_hi = inst["space_mm"]["high"]
    L.guard = inst["guard_plate_mm"]
    L.foot_screw = inst["foot_screw"]
    L.holes = [tuple(h) for h in inst["tapped_holes_xz_mm"]]
    L.oil_pts = [tuple(p) for p in o["oil_space_points_mm"]]
    # chamber radii
    Dp = max(bs[0].outside_mm, bs[1].outside_mm)
    Dg = max(bs[2].outside_mm, bs[3].outside_mm)
    L.Dp, L.Dg = Dp, Dg
    # wall and running clearance (reduced only if the space is tight)
    room_top = L.space_hi[1] - G["R2"]
    room_bot = (-L.base_y) - G["R2"]
    c_run, wall = C_RUN, WALL
    room = min(room_top, room_bot)
    if room < c_run + wall + 0.15:
        c_run = 1.1
        wall = max(3.5, min(WALL, room - c_run - 0.1))
    L.c_run, L.wall = c_run, wall
    L.Rc1 = max(G["R1"] + c_run, Dp / 2.0 + 1.0)
    L.Rc2 = max(G["R2"] + c_run, Dg / 2.0 + 1.0)
    L.rho1 = L.Rc1 + wall
    L.rho2 = L.Rc2 + wall
    L.y_floor = -max(L.Rc1, L.Rc2)
    yb_nat = L.y_floor - wall
    yb_nat = max(yb_nat, L.base_y)
    gap0 = yb_nat - L.base_y
    L.y_b = yb_nat if gap0 <= 8.0 else L.base_y + 8.0
    # z limits of chamber
    # cover inner face (joint plane): at least at the bearing inner faces, 0.5 mm further in if the feet allow
    hole_zmin = min(h[1] for h in L.holes)
    zj0 = max(P.zs1, Q.zs1)
    L.z_j = max(zj0, min(zj0 + 0.5, hole_zmin - 8.0))
    L.z_hi = min(P.zs2, Q.zs2) - 0.5  # case end wall inner face (bore starts 0.5 mm before the bearings)
    # per shaft per side data
    def side(S, which, b):
        d = {}
        sgn = -1 if which == "lo" else 1
        zs = S.zs1 if which == "lo" else S.zs2
        d["b"] = b
        d["zs"] = zs
        d["sgn"] = sgn
        B = b.width_mm
        d["u_b"] = B + G_HALF
        d["z_b"] = zs + sgn * d["u_b"]               # housing shoulder face
        d["d_hs"] = housing_shoulder_dia(b)
        d["D"] = b.outside_mm
        d["z0_bearing"] = zs - B if which == "lo" else zs
        through = (S.ext == sgn)
        d["through"] = through
        if through:
            seal = pick_seal(S.d1)
            d["seal"] = seal
            u_s = max(S.L + 1.0, d["u_b"] + 3.5)
            d["u_s"] = u_s
            d["z_seal_in"] = zs + sgn * u_s                    # inner face of the seal
            d["z_seal0"] = zs - (u_s + seal.width_mm) if which == "lo" else zs + u_s   # lower z of seal
            d["u_end"] = u_s + seal.width_mm + 0.5
        else:
            u_r = S.L + G_HALF + 1.5
            d["u_r"] = u_r
            d["z_rec"] = zs + sgn * u_r
            d["u_end"] = u_r + 4.0
        d["z_end"] = zs + sgn * d["u_end"]
        return d
    L.s = {}
    L.s["p_lo"] = side(P, "lo", bs[0]); L.s["p_up"] = side(P, "up", bs[1])
    L.s["g_lo"] = side(Q, "lo", bs[2]); L.s["g_up"] = side(Q, "up", bs[3])
    L.z_out_lo = min(L.s["p_lo"]["z_end"], L.s["g_lo"]["z_end"])
    L.z_out_hi = max(L.s["p_up"]["z_end"], L.s["g_up"]["z_end"])
    L.island_r = {"p": Dp / 2.0 + 4.0, "g": Dg / 2.0 + 4.0}
    return L

# ----------------------------------------------------------------- 2D geometry of the profile
def profile_params(Rc1, Rc2, a):
    nx = (Rc1 - Rc2) / a
    ny = math.sqrt(1.0 - nx * nx)
    th = math.atan2(ny, nx)
    T1 = (Rc1 * nx, Rc1 * ny)
    T2 = (a + Rc2 * nx, Rc2 * ny)
    return th, T1, T2

def outline_wp(r1, r2, a, y_bot, z0):
    """closed profile: left vertical, arc over pinion, tangent line, arc over gear, right vertical, flat bottom"""
    th, T1, T2 = profile_params(r1, r2, a)
    m2 = (a + r2 * math.cos(th / 2.0), r2 * math.sin(th / 2.0))
    m1a = (th + math.pi) / 2.0
    m1 = (r1 * math.cos(m1a), r1 * math.sin(m1a))
    wp = (cq.Workplane("XY").workplane(offset=z0)
          .moveTo(-r1, y_bot).lineTo(a + r2, y_bot).lineTo(a + r2, 0.0)
          .threePointArc(m2, T2).lineTo(*T1).threePointArc(m1, (-r1, 0.0)).close())
    return wp

def prism(r1, r2, a, y_bot, z0, z1):
    return outline_wp(r1, r2, a, y_bot, z0).extrude(z1 - z0)

def cyl(x, y, r, z0, z1):
    return cq.Workplane("XY").workplane(offset=z0).center(x, y).circle(r).extrude(z1 - z0)

def box(x0, x1, y0, y1, z0, z1):
    return (cq.Workplane("XY").workplane(offset=z0).center((x0 + x1) / 2.0, (y0 + y1) / 2.0)
            .rect(x1 - x0, y1 - y0).extrude(z1 - z0))

def top_y(L, x, r1, r2):
    """upper boundary y of the profile (radii r1, r2 around pinion/gear axis) at x"""
    a = L.a
    th, T1, T2 = profile_params(r1, r2, a)
    if x < -r1 or x > a + r2:
        return None
    if x <= T1[0]:
        return math.sqrt(max(r1 * r1 - x * x, 0.0))
    if x >= T2[0]:
        return math.sqrt(max(r2 * r2 - (x - a) ** 2, 0.0))
    t = (x - T1[0]) / (T2[0] - T1[0])
    return T1[1] + t * (T2[1] - T1[1])


# ----------------------------------------------------------------- chamber boundary sampling
def chamber_boundary(L, step=1.0):
    """list of (qx, qy, nx, ny, wall) along the chamber boundary"""
    a = L.a; Rc1, Rc2, yf = L.Rc1, L.Rc2, L.y_floor
    th, T1, T2 = profile_params(Rc1, Rc2, a)
    pts = []
    def add(q, n, w):
        pts.append((q[0], q[1], n[0], n[1], w))
    # left vertical (from floor up to y=0)
    n = int(abs(0 - yf) / step) + 1
    for i in range(n + 1):
        y = yf + (0 - yf) * i / n
        add((-Rc1, y), (-1.0, 0.0), L.wall)
    # pinion arc from pi down to th
    arc = (math.pi - th) * Rc1
    n = max(int(arc / step), 2)
    for i in range(1, n + 1):
        t = math.pi - (math.pi - th) * i / n
        add((Rc1 * math.cos(t), Rc1 * math.sin(t)), (math.cos(t), math.sin(t)), L.wall)
    # tangent line
    ln = math.hypot(T2[0] - T1[0], T2[1] - T1[1])
    nx_, ny_ = (Rc1 - Rc2) / a, math.sqrt(1 - ((Rc1 - Rc2) / a) ** 2)
    n = max(int(ln / step), 2)
    for i in range(1, n + 1):
        f = i / n
        add((T1[0] + f * (T2[0] - T1[0]), T1[1] + f * (T2[1] - T1[1])), (nx_, ny_), L.wall)
    # gear arc from th down to 0
    arc = th * Rc2
    n = max(int(arc / step), 2)
    for i in range(1, n + 1):
        t = th - th * i / n
        add((a + Rc2 * math.cos(t), Rc2 * math.sin(t)), (math.cos(t), math.sin(t)), L.wall)
    # right vertical down to floor
    n = int(abs(yf) / step) + 1
    for i in range(1, n + 1):
        y = 0 + (yf - 0) * i / n
        add((a + Rc2, y), (1.0, 0.0), L.wall)
    # bottom from right to left
    wb = L.y_floor - L.y_b
    n = int((a + Rc2 + Rc1) / step) + 1
    for i in range(1, n + 1):
        x = a + Rc2 - (a + Rc2 + Rc1) * i / n
        add((x, yf), (0.0, -1.0), wb)
    return np.array(pts)

def chamber_inside(L, x, y, r1=None, r2=None, yf=None):
    r1 = L.Rc1 if r1 is None else r1
    r2 = L.Rc2 if r2 is None else r2
    yf = L.y_floor if yf is None else yf
    t = top_y(L, x, r1, r2)
    if t is None:
        return False
    return (y >= yf) and (y <= t)

# ----------------------------------------------------------------- cover screws (lugs)
def lug_geometry(sz):
    tight = sz.endswith("t")
    base = sz[:-1] if tight else sz
    s = cat.SCREWS[base]
    r_thr = s.thread_mm / 2.0
    r_clr = s.clearance_hole_mm / 2.0
    wl = 3.3 if tight else 3.6
    rho = max(r_clr + wl, r_thr + max(wl, 3.5))
    return s, r_thr, r_clr, rho

def foot_keepouts(L):
    """list of (x, z) hole axes plus radius for keep-out cylinders above feet"""
    return [(h[0], h[1]) for h in L.holes]

def plan_lugs(L, sz, cover_len_hint=40.0):
    s, r_thr, r_clr, rho = lug_geometry(sz)
    a = L.a
    P, Q = L.P, L.Q
    bd = chamber_boundary(L, 1.0)
    C_BOSS = 1.2
    K1 = max(L.G["R1"] + C_BOSS, L.Dp / 2.0 + 0.5)
    K2 = max(L.G["R2"] + C_BOSS, L.Dg / 2.0 + 0.5)
    r_kc = s.counterbore_mm / 2.0 + 0.5
    # lug z-range in the case
    lug_len = 20.0
    zr = (L.z_j, L.z_j + lug_len)
    foot_s = cat.SCREWS[L.foot_screw]
    foot_r = foot_s.counterbore_mm / 2.0 + 0.5
    pad_top = L.base_y + T_FOOT
    cands = []
    ext_r1 = P.d1 / 2.0 + r_kc + 1.0
    for (qx, qy, nx, ny, wall) in bd:
        for kind in ("in", "out"):
            if kind == "in":
                cx, cy = qx - r_thr * nx, qy - r_thr * ny
                if cy - rho < L.y_b + 0.05: continue
                # keep-out around gears
                if math.hypot(cx, cy) < K1 + rho: continue
                if math.hypot(cx - a, cy) < K2 + rho: continue
            else:
                d_o = r_thr + 4.0
                cx, cy = qx + d_o * nx, qy + d_o * ny
                # protrusion limits (space)
                if cx - rho < L.space_lo[0] + 0.5 or cx + rho > L.space_hi[0] - 0.5: continue
                if cy + rho > L.space_hi[1] - 0.5: continue
                if cy - rho < L.base_y + 0.5: continue
                # outside lug must not hit the gears' keep-out either
                if math.hypot(cx, cy) < K1 + rho - 1.0: continue
                if math.hypot(cx - a, cy) < K2 + rho - 1.0: continue
                # feet keep-outs
                bad = False
                for (hx, hz) in foot_keepouts(L):
                    zov = not (zr[1] < hz - foot_r - 0.5 or zr[0] > hz + foot_r + 0.5)
                    if zov and abs(cx - hx) < foot_r + rho + 0.5 and cy + rho > L.base_y:
                        bad = True; break
                if bad: continue
            # 3.7: straight way must clear the pinion extension (xy distance to pinion axis)
            if math.hypot(cx - P.x, cy) < ext_r1 + 0.0: continue
            if math.hypot(cx - Q.x, cy) < Q.d1 / 2.0 + r_kc + 1.0: pass
            # inside the space and above the base (for the straight way)
            if cy - r_kc < L.base_y + 0.2: continue
            cands.append((cx, cy, kind, qx, qy))
    # rim sample points: chamber boundary and outline boundary and mid
    samp = []
    for (qx, qy, nx, ny, wall) in bd:
        for f in (0.0, 0.5, 1.0):
            samp.append((qx + f * wall * nx, qy + f * wall * ny))
    # outline corners (bottom left / bottom right)
    samp.append((-L.rho1, L.y_b)); samp.append((L.a + L.rho2, L.y_b))
    samp = np.array(samp)
    cx = np.array([c[0] for c in cands]); cy = np.array([c[1] for c in cands])
    D = np.hypot(samp[:, 0][None, :] - cx[:, None], samp[:, 1][None, :] - cy[:, None])
    return cands, samp, D, rho, r_thr

def select_lugs(L, sz, R_COV=37.0, plan=None):
    cands, samp, D, rho, r_thr = plan if plan is not None else plan_lugs(L, sz)
    if not cands:
        return None
    cov = D <= R_COV
    uncovered = np.ones(samp.shape[0], bool)
    chosen = []
    while uncovered.any():
        gain = (cov & uncovered[None, :]).sum(axis=1)
        # forbid overlap with chosen
        for j in chosen:
            dd = np.hypot(np.array([c[0] for c in cands]) - cands[j][0], np.array([c[1] for c in cands]) - cands[j][1])
            gain = np.where(dd < 2 * rho + 2.0, -1, gain)
        k = int(np.argmax(gain))
        if gain[k] <= 0:
            return None
        chosen.append(k)
        uncovered &= ~cov[k]
    # prune redundant
    changed = True
    while changed:
        changed = False
        for k in list(chosen):
            others = [j for j in chosen if j != k]
            if not others:
                continue
            c2 = np.any(cov[others], axis=0)
            if c2.all():
                chosen.remove(k); changed = True
                break
    lugs = [cands[k] for k in chosen]
    dmax = np.min(D[chosen], axis=0).max()
    return lugs, dmax

# ----------------------------------------------------------------- plug positions
def lateral_exit(L, x, y, free_len):
    """smallest lateral offset at the exit plane over the oil points (line from axis point to oil point)"""
    best = None
    for (xo, yo, zo) in L.oil_pts:
        lat = math.hypot(xo - x, yo - y)
        zs = L.z_hi + free_len - 0.1
        t = (zs - L.z_hi) / (zs - zo)
        e = lat * t
        if best is None or e < best[0]:
            best = (e, (xo, yo, zo))
    return best

def plan_plugs(L, plug, exit_margin=0.8, isl_margin=1.5, in_margin=1.0, dy=1.0):
    r_h = plug.thread_mm / 2.0
    free_len = PLATE_CASE - plug.thread_length_mm
    coll_r = plug.collar_mm / 2.0
    a = L.a
    island = [(0.0, L.island_r["p"]), (a, L.island_r["g"])]
    def ok_pos(x, y):
        # hole circle (+margin) must be inside the chamber
        for k in range(24):
            ang = 2 * math.pi * k / 24
            if not chamber_inside(L, x + (r_h + in_margin) * math.cos(ang), y + (r_h + in_margin) * math.sin(ang)):
                return False
        for (ix, ir) in island:
            if math.hypot(x - ix, y) < ir + coll_r + isl_margin:
                return False
        return True
    # drain
    yd = L.y_floor + r_h + dy
    best = None
    xs = np.arange(-L.Rc1 + r_h + in_margin, L.a + L.Rc2 - r_h - in_margin + 0.01, 1.0)
    for x in xs:
        if not ok_pos(x, yd): continue
        e, opt = lateral_exit(L, x, yd, free_len)
        if e > r_h - exit_margin: continue
        sc = (round(e, 1), -min(math.hypot(x - ix, yd) - ir for ix, ir in island))
        if best is None or sc < best[0]:
            best = (sc, x, yd)
    drain = None if best is None else (float(best[1]), float(best[2]))
    # filler
    best = None
    for x in xs:
        tp = top_y(L, x, L.Rc1, L.Rc2)
        if tp is None: continue
        for y in np.arange(r_h + 2.0, tp - r_h - in_margin, 1.0):
            if not ok_pos(x, y): continue
            if drain is not None and math.hypot(x - drain[0], y - drain[1]) < 30.0: continue
            e, opt = lateral_exit(L, x, y, free_len)
            if e > r_h - exit_margin: continue
            sc = (round(e, 1), -min(math.hypot(x - ix, y) - ir for ix, ir in island))
            if best is None or sc < best[0]:
                best = (sc, x, y)
    filler = None if best is None else (float(best[1]), float(best[2]))
    return drain, filler


# ----------------------------------------------------------------- solid helpers (Shape level)
def cylz(x, y, r, z0, z1):
    return cq.Solid.makeCylinder(r, z1 - z0, cq.Vector(x, y, z0), cq.Vector(0, 0, 1))

def cyly(x, z, r, y0, y1):
    return cq.Solid.makeCylinder(r, y1 - y0, cq.Vector(x, y0, z), cq.Vector(0, 1, 0))

def boxs(x0, x1, y0, y1, z0, z1):
    return cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, cq.Vector(x0, y0, z0))

def _try_op(op, base, tool):
    try:
        r = op(base, tool)
        if r is not None and len(r.Solids()) >= 1:
            return r
    except Exception:
        pass
    for dz in (1e-4, -1e-4, 3e-4):
        try:
            r = op(base, tool.translate(cq.Vector(0.0, 0.0, dz)))
            if r is not None and len(r.Solids()) >= 1:
                return r
        except Exception:
            continue
    raise RuntimeError("boolean operation failed")

def fuse_all(base, tools):
    r = base
    for t in tools:
        r = _try_op(lambda a, b: a.fuse(b), r, t)
    try:
        r2 = r.clean()
        if r2.isValid() and len(r2.Solids()) == len(r.Solids()):
            return r2
    except Exception:
        pass
    return r

def cut_all(base, tools):
    r = base
    for t in tools:
        r = _try_op(lambda a, b: a.cut(b), r, t)
    return r

def std_len(minlen):
    for l in cat.SCREW_LENGTHS:
        if l >= minlen - 1e-9:
            return l
    raise RuntimeError("no screw long enough")

# ----------------------------------------------------------------- the parts
def build_case(L, lugs, sz, drain, filler, plug, tap_depth):
    s, r_thr, r_clr, rho = lug_geometry(sz)
    a = L.a
    zj, zhi = L.z_j, L.z_hi
    zp = zhi + PLATE_CASE
    outline = outline_wp(L.rho1, L.rho2, a, L.y_b, zj).extrude(zp - zj).val()
    chamber = outline_wp(L.Rc1, L.Rc2, a, L.y_floor, zj - 1.0).extrude(zhi - (zj - 1.0)).val()
    body = outline.cut(chamber)
    adds = []
    # end-wall islands
    adds.append(cylz(0.0, 0.0, L.island_r["p"], zp - 1.0, L.z_out_hi))
    adds.append(cylz(a, 0.0, L.island_r["g"], zp - 1.0, L.z_out_hi))
    # lugs / bosses
    lug_len = tap_depth + 4.0
    for (cx, cy, kind, qx, qy) in lugs:
        adds.append(cylz(cx, cy, rho, zj, zj + lug_len))
    # feet pads
    pads = []
    xs = sorted(set(h[0] for h in L.holes))
    left = [h for h in L.holes if h[0] < a / 2.0]
    right = [h for h in L.holes if h[0] >= a / 2.0]
    pe = max(HOLE_FOOT_PAD, cat.SCREWS[L.foot_screw].counterbore_mm / 2.0 + 2.0)
    for grp, side in ((left, -1), (right, 1)):
        xh = sum(h[0] for h in grp) / len(grp)
        z0 = max(min(h[1] for h in grp) - pe, zj)
        z1 = max(h[1] for h in grp) + pe
        if side < 0:
            x0, x1 = xh - pe, -L.rho1 + 2.0
        else:
            x0, x1 = a + L.rho2 - 2.0, xh + pe
        adds.append(boxs(x0, x1, L.base_y, L.base_y + T_FOOT, z0, z1))
    body = fuse_all(body, adds)
    cuts = []
    # upper seats
    for key, S in (("p_up", L.P), ("g_up", L.Q)):
        d = L.s[key]
        x = S.x
        cuts.append(cylz(x, 0.0, d["D"] / 2.0, zhi - 1.0, d["z_b"]))
        if d["through"]:
            cuts.append(cylz(x, 0.0, d["d_hs"] / 2.0, d["z_b"], d["z_seal_in"]))
            cuts.append(cylz(x, 0.0, d["seal"].bore_mm / 2.0, d["z_seal_in"], L.z_out_hi + 1.0))
        else:
            cuts.append(cylz(x, 0.0, d["d_hs"] / 2.0, d["z_b"], d["z_rec"]))
    # plug holes
    r_h = plug.thread_mm / 2.0
    for (px, py) in (drain, filler):
        cuts.append(cylz(px, py, r_h, zhi - 1.0, zp + 1.0))
    # tapped holes
    for (cx, cy, kind, qx, qy) in lugs:
        cuts.append(cylz(cx, cy, r_thr, zj - 0.5, zj + tap_depth))
    # foot holes
    fh = cat.SCREWS[L.foot_screw].clearance_hole_mm / 2.0
    for (hx, hz) in L.holes:
        cuts.append(cyly(hx, hz, fh, L.base_y - 1.0, L.base_y + T_FOOT + 1.0))
    body = cut_all(body, cuts)
    return body

def build_cover(L, lugs, sz):
    s, r_thr, r_clr, rho = lug_geometry(sz)
    a = L.a
    zj = L.z_j
    zpl = zj - PLATE_COVER
    plate = outline_wp(L.rho1, L.rho2, a, L.y_b, zpl).extrude(zj - zpl).val()
    adds = []
    for (cx, cy, kind, qx, qy) in lugs:
        if kind == "out":
            adds.append(cylz(cx, cy, rho, zpl, zj))
    plate = fuse_all(plate, adds)
    isl = [cylz(0.0, 0.0, L.island_r["p"], L.z_out_lo, zpl + 1.0), cylz(a, 0.0, L.island_r["g"], L.z_out_lo, zpl + 1.0)]
    for (cx, cy, kind, qx, qy) in lugs:
        isl.append(cylz(cx, cy, rho, L.z_out_lo, zpl + 1.0))
    body = fuse_all(plate, isl)
    cuts = []
    for key, S in (("p_lo", L.P), ("g_lo", L.Q)):
        d = L.s[key]
        x = S.x
        cuts.append(cylz(x, 0.0, d["D"] / 2.0, d["z_b"], zj + 1.0))
        if d["through"]:
            cuts.append(cylz(x, 0.0, d["d_hs"] / 2.0, d["z_seal_in"], d["z_b"]))
            cuts.append(cylz(x, 0.0, d["seal"].bore_mm / 2.0, L.z_out_lo - 1.0, d["z_seal_in"]))
        else:
            cuts.append(cylz(x, 0.0, d["d_hs"] / 2.0, d["z_rec"], d["z_b"]))
    for (cx, cy, kind, qx, qy) in lugs:
        cuts.append(cylz(cx, cy, r_clr, L.z_out_lo - 1.0, zj + 0.5))
    body = cut_all(body, cuts)
    return body

# ----------------------------------------------------------------- catalogue parts placement
def solids_of(wp):
    if isinstance(wp, cq.Workplane):
        return wp.solids().vals()
    return list(wp.Solids())

def place(part_wp, x, y, z, flip=False):
    sh = part_wp.val() if isinstance(part_wp, cq.Workplane) else part_wp
    if flip:
        sh = sh.rotate(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), 180.0)
    return sh.translate(cq.Vector(x, y, z))

def catalogue_parts(L, lugs, sz, tap_depth, screw_len, drain, filler, plug):
    parts = []
    names = []
    for key, S in (("p_lo", L.P), ("p_up", L.P), ("g_lo", L.Q), ("g_up", L.Q)):
        d = L.s[key]
        parts.append(place(cat.part(d["b"].designation), S.x, 0.0, d["z0_bearing"])); names.append("bearing " + d["b"].designation + " " + key)
        if d["through"]:
            parts.append(place(cat.part(d["seal"].designation), S.x, 0.0, d["z_seal0"])); names.append(d["seal"].designation)
    des = f"ISO 4762 {sz}x{screw_len}"
    for (cx, cy, kind, qx, qy) in lugs:
        parts.append(place(cat.part(des), cx, cy, L.z_out_lo, flip=True)); names.append(des)
    zp = L.z_hi + PLATE_CASE
    for (px, py) in (drain, filler):
        parts.append(place(cat.part(plug.designation), px, py, zp)); names.append(plug.designation)
    return parts, names


# ----------------------------------------------------------------- main design
def design(order_path, verbose=True):
    o, G, P, Q = load(order_path)
    best = select_bearings(o, G, P, Q)
    if best is None:
        raise RuntimeError("no bearing choice")
    sc, bs, rm, rb, wa = best
    L = compute_layout(o, G, P, Q, bs)
    plug = cat.PLUGS[PLUG]
    # cover screws
    lugs = None
    plans = {}
    for sz, rcov in (("M4", 37.0), ("M3", 37.0), ("M4", 38.0), ("M3", 38.0), ("M3t", 38.0), ("M4", 39.0), ("M3", 39.0), ("M3t", 39.0), ("M3t", 39.6), ("M3t", 45.0), ("M4", 45.0)):
        if sz not in plans:
            plans[sz] = plan_lugs(L, sz)
        r = select_lugs(L, sz, rcov, plans[sz])
        if r is not None:
            lugs, dmax = r
            break
    if lugs is None:
        raise RuntimeError("no lug layout")
    s, r_thr, r_clr, rho = lug_geometry(sz)
    sz_base = sz[:-1] if sz.endswith("t") else sz
    T_lug = L.z_j - L.z_out_lo
    eng_min = 1.5 * s.thread_mm + 0.5
    screw_len = std_len(T_lug + eng_min)
    tap_depth = (screw_len - T_lug) + 2.5
    drain = filler = None
    for (em, im, inm, dy) in ((0.8, 1.5, 1.0, 1.0), (0.8, 1.0, 1.0, 1.5), (0.6, 0.6, 0.6, 1.5), (0.4, 0.3, 0.4, 2.0), (0.3, 0.1, 0.3, 2.5)):
        d1, f1 = plan_plugs(L, plug, em, im, inm, dy)
        if drain is None and d1 is not None:
            drain = d1
        if filler is None and f1 is not None:
            filler = f1
        if drain is not None and filler is not None:
            break
    if drain is None or filler is None:
        raise RuntimeError("no plug position")
    case = build_case(L, lugs, sz, drain, filler, plug, tap_depth)
    cover = build_cover(L, lugs, sz)
    cparts, cnames = catalogue_parts(L, lugs, sz_base, tap_depth, screw_len, drain, filler, plug)
    info = dict(L=L, lugs=lugs, sz=sz_base, szv=sz, screw_len=screw_len, tap_depth=tap_depth, drain=drain, filler=filler,
                bearings=[b.designation for b in bs], ratio=(rm, rb), dmax=dmax)
    return case, cover, cparts, cnames, info

def main(argv):
    order_path, out_path = argv[0], argv[1]
    case, cover, cparts, cnames, info = design(order_path)
    solids = []
    for s in (case, cover):
        solids.extend(s.Solids())
    for p in cparts:
        solids.extend(p.Solids())
    comp = cq.Compound.makeCompound(solids)
    cq.exporters.export(comp, out_path)

if __name__ == "__main__":
    main(sys.argv[1:])

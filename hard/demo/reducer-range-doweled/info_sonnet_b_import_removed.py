#!/usr/bin/env python3
"""Spur-gear reducer designer: python program.py <order>.json <out>.step"""
import sys, os, json, math, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cadquery as cq
import catalogue as cat
from types import SimpleNamespace as NS
# ---- p3_2d ----


# ---------- 2D helpers (numpy polylines) ----------
def hull_params(c1, r1, c2, r2):
    (x1,y1),(x2,y2) = c1,c2
    dx,dy = x2-x1, y2-y1
    d = math.hypot(dx,dy)
    ux,uy = dx/d, dy/d
    vx,vy = -uy, ux
    cb = (r1-r2)/d
    sb = math.sqrt(max(0.0,1-cb*cb))
    nU = (cb*ux + sb*vx, cb*uy + sb*vy)
    nL = (cb*ux - sb*vx, cb*uy - sb*vy)
    return nU, nL

def hull_poly(c1, r1, c2, r2, step=0.5):
    """CCW polyline of the convex hull of two circles."""
    nU, nL = hull_params(c1, r1, c2, r2)
    aU = math.atan2(nU[1], nU[0]); aL = math.atan2(nL[1], nL[0])
    pts = []
    # arc around c2 from angle aL (lower tangent) CCW to aU (upper tangent)
    def arc(c, r, a0, a1):
        while a1 < a0: a1 += 2*math.pi
        n = max(2, int((a1-a0)*r/step))
        return [(c[0]+r*math.cos(a0+(a1-a0)*i/n), c[1]+r*math.sin(a0+(a1-a0)*i/n)) for i in range(n+1)]
    pts += arc(c2, r2, aL, aU)
    pts += arc(c1, r1, aU, aL)
    P = np.array(pts)
    # densify straight segments
    out = []
    n = len(P)
    for i in range(n):
        p = P[i]; q = P[(i+1) % n]
        out.append(p)
        L = float(np.hypot(*(q-p)))
        if L > step*1.5:
            k = int(L/step)
            for j in range(1, k+1):
                out.append(p + (q-p)*(j/(k+1)))
    return np.array(out)

def poly_area(P):
    x,y = P[:,0],P[:,1]
    return 0.5*np.sum(x*np.roll(y,-1)-np.roll(x,-1)*y)

def point_in_poly(P, q):
    x,y = q
    xs,ys = P[:,0],P[:,1]
    xs2,ys2 = np.roll(xs,-1),np.roll(ys,-1)
    cond = ((ys>y)!=(ys2>y))
    with np.errstate(divide='ignore', invalid='ignore'):
        xint = xs + (y-ys)*(xs2-xs)/(ys2-ys)
    return bool(np.sum(cond & (x < xint)) % 2 == 1)

def dist_to_polyline(P, q, closed=True):
    A = P; B = np.roll(P,-1,axis=0) if closed else P[1:]
    if not closed: A = P[:-1]
    AB = B-A
    t = np.einsum('ij,ij->i', np.asarray(q)-A, AB)/np.maximum(np.einsum('ij,ij->i',AB,AB),1e-12)
    t = np.clip(t,0,1)
    C = A + AB*t[:,None]
    return float(np.min(np.hypot(*(C-np.asarray(q)).T)))

def sdist(P, q):
    """signed distance to convex/any polygon: negative inside"""
    d = dist_to_polyline(P,q)
    return -d if point_in_poly(P,q) else d


def sdist_many(P, pts):
    """signed distance (negative inside) of many points to polygon P (closed)."""
    pts = np.asarray(pts, dtype=float)
    A = P; B = np.roll(P, -1, axis=0)
    AB = B - A
    L2 = np.maximum(np.einsum('ij,ij->i', AB, AB), 1e-12)
    out = np.empty(len(pts))
    for s in range(0, len(pts), 256):
        q = pts[s:s+256]
        t = ((q[:, None, 0] - A[None, :, 0])*AB[None, :, 0] + (q[:, None, 1] - A[None, :, 1])*AB[None, :, 1])/L2[None, :]
        t = np.clip(t, 0, 1)
        cx = A[None, :, 0] + AB[None, :, 0]*t; cy = A[None, :, 1] + AB[None, :, 1]*t
        d = np.sqrt((cx - q[:, None, 0])**2 + (cy - q[:, None, 1])**2).min(axis=1)
        # inside test (even-odd)
        x = q[:, 0][:, None]; y = q[:, 1][:, None]
        ys = A[None, :, 1]; ys2 = B[None, :, 1]; xs = A[None, :, 0]; xs2 = B[None, :, 0]
        cond = ((ys > y) != (ys2 > y))
        with np.errstate(divide='ignore', invalid='ignore'):
            xint = xs + (y - ys)*(xs2 - xs)/(ys2 - ys)
        inside = (np.sum(cond & (x < xint), axis=1) % 2) == 1
        out[s:s+256] = np.where(inside, -d, d)
    return out

# ---- p4_sel ----


C_RUN = 1.5      # clearance beyond gear tip circle
W0 = 4.0         # wall around chamber
T_COVER = 10.0   # cover plate thickness
G_HALF = 0.175   # axial gap each side (total play 0.35)
T_SH = 4.0       # housing shoulder ring thickness
T_BACK = 4.0     # back wall of blind pocket
SEAL_GAP = 1.0
POCKET_GAP = 1.5
WALL_BOSS = 3.2
LIFE_FAC = 1.03
SCREW_SIZE = "M4"
SC = cat.SCREWS[SCREW_SIZE]
PIN_D = 4.0
EAR_R = max(SC.clearance_hole_mm/2, SC.thread_mm/2, PIN_D/2) + 3.15   # ear radius
EAR_S = max(SC.thread_mm/2, PIN_D/2) + 3.2                              # hole centre offset from chamber wall

def beam_P(forces, za, zb):
    L = zb - za
    rbx = sum(fx*(z-za) for z,fx,fy in forces)/L
    rby = sum(fy*(z-za) for z,fx,fy in forces)/L
    sx = sum(fx for z,fx,fy in forces); sy = sum(fy for z,fx,fy in forces)
    return math.hypot(sx-rbx, sy-rby), math.hypot(rbx, rby)

def force_sets(od, sgn_r=1, sgn_t=1):
    gs = od["gear_set"]; du = od["duty"]
    rp = gs["module_mm"]*gs["pinion_teeth"]/2.0
    Ft = du["input_torque_nm"]*1000.0/rp
    Fr = Ft*math.tan(math.radians(gs["pressure_angle_deg"]))
    ps = od["pinion_shaft"]; gh = od["gear_shaft"]
    bp = ps["belt_pull"]; cp = gh["chain_pull"]
    fp = [(0.0, -sgn_r*Fr, -sgn_t*Ft), (bp["at_z_mm"], bp["force_n"][0], bp["force_n"][1])]
    fg = [(0.0, sgn_r*Fr, sgn_t*Ft), (cp["at_z_mm"], cp["force_n"][0], cp["force_n"][1])]
    return fp, fg

def life_of(b, P, n):
    return cat.rating_life_hours(b.dynamic_kn, P, n)

def bearing_candidates(sh):
    d = sh["journal_diameter_mm"]
    return [b for b in cat.BEARINGS.values() if b.bore_mm == d and b.width_mm <= sh["journal_length_mm"] + 1e-9]

def combo_lives(od, combo, conv):
    pl, pu, gl, gu = combo
    fp, fg = force_sets(od, *conv)
    ps = od["pinion_shaft"]; gh = od["gear_shaft"]
    za = ps["shoulders_z_mm"][0] - pl.width_mm/2; zb = ps["shoulders_z_mm"][1] + pu.width_mm/2
    Pa, Pb = beam_P(fp, za, zb)
    za2 = gh["shoulders_z_mm"][0] - gl.width_mm/2; zb2 = gh["shoulders_z_mm"][1] + gu.width_mm/2
    Pc, Pd = beam_P(fg, za2, zb2)
    return (life_of(pl, Pa, ps["speed_rpm"]), life_of(pu, Pb, ps["speed_rpm"]),
            life_of(gl, Pc, gh["speed_rpm"]), life_of(gu, Pd, gh["speed_rpm"]))

CONVS = [(1,1),(1,-1),(-1,1),(-1,-1)]

def choose_bearings(od):
    req = od["duty"]["required_bearing_life_h"]
    wall = od["duty"]["wall_between_bearing_seats_mm"]
    a = od["gear_set"]["centre_distance_mm"]
    ps = od["pinion_shaft"]; gh = od["gear_shaft"]
    cp = bearing_candidates(ps); cg = bearing_candidates(gh)
    allc = []
    for pl, pu, gl, gu in itertools.product(cp, cp, cg, cg):
        w1 = a - pl.outside_mm/2 - gl.outside_mm/2
        w2 = a - pu.outside_mm/2 - gu.outside_mm/2
        combo = (pl, pu, gl, gu)
        lv = combo_lives(od, combo, (1, 1))
        allc.append((combo, lv, min(w1, w2) >= wall - 1e-9))
    def pick(fac, need_wall):
        pool = []
        for combo, lv, wok in allc:
            if need_wall and not wok: continue
            if min(lv) < req*fac: continue
            robust = min(min(combo_lives(od, combo, cv)) for cv in CONVS) >= req*fac
            pool.append((combo, lv, robust))
        if not pool: return None
        rob = [o for o in pool if o[2]]
        pool = rob if rob else pool
        pool.sort(key=lambda o: (o[0][3].outside_mm, o[0][1].outside_mm, sum(b.outside_mm for b in o[0]), -min(o[1])))
        return pool[0][0]
    for fac, nw in ((LIFE_FAC, True), (1.0005, True)):
        r = pick(fac, nw)
        if r is not None: return r
    # no combination meets the life: best life with the wall, then without
    for nw in (True, False):
        best = None
        for combo, lv, wok in allc:
            if nw and not wok: continue
            if best is None or min(lv) > best[1]: best = (combo, min(lv))
        if best is not None: return best[0]
    return None

def pick_seal(d_ext):
    c = [s for s in cat.SEALS.values() if abs(s.shaft_mm - d_ext) < 1e-6]
    c.sort(key=lambda s: s.bore_mm)
    return c[0]

def shoulder_bore(b):
    lo = (b.bore_mm + b.outside_mm)/2 + 2.5
    hi = b.housing_shoulder_max_mm - 0.5
    return (lo + hi)/2 if hi >= lo else hi

# ---- p5_design ----


PLUG = "DIN 908 M10x1"

def design(od, c_extra=0.0, e_shift=0.0, verbose=False):
    D = NS()
    gs = od["gear_set"]; m = gs["module_mm"]; z1 = gs["pinion_teeth"]; z2 = gs["gear_teeth"]
    D.a = a = gs["centre_distance_mm"]; D.fw = fw = gs["face_width_mm"]
    D.Rp = Rp = m*(z1+2)/2.0; D.Rg = Rg = m*(z2+2)/2.0
    ps = od["pinion_shaft"]; gh = od["gear_shaft"]; inst = od["installation"]
    pl, pu, gl, gu = choose_bearings(od)
    D.b = NS(pl=pl, pu=pu, gl=gl, gu=gu)
    D.sh = {}
    for key, s, bl, bu, side in (("p", ps, pl, pu, -1), ("g", gh, gl, gu, +1)):
        d = NS()
        d.dj = s["journal_diameter_mm"]; d.Lj = s["journal_length_mm"]
        d.zL, d.zU = s["shoulders_z_mm"]; d.ds = s["shoulder_diameter_mm"]; d.de = s["extension_diameter_mm"]
        d.bl, d.bu = bl, bu; d.ext_side = (1 if s["end_z_mm"] > 0 else -1); d.x = s["axis_x_mm"]; d.end_z = s["end_z_mm"]
        d.seal = pick_seal(d.de)
        D.sh[key] = d
    sp, sg = D.sh["p"], D.sh["g"]
    D.z_j = max(sp.zL, sg.zL)       # joint plane (negative)
    D.z_f = min(sp.zU, sg.zU)       # case floor (positive)
    T_K = 8.0                       # plug thread length of M10x1
    D.T_K = T_K; D.T_C = T_COVER
    # pockets per shaft per side
    def pocket(sh, side):
        b = sh.bu if side > 0 else sh.bl
        zs = sh.zU if side > 0 else sh.zL
        us = abs(zs)
        P = NS(); P.side = side; P.b = b; P.D = b.outside_mm; P.d = b.bore_mm; P.B = b.width_mm
        P.u_s = us; P.u_hs = us + b.width_mm + G_HALF; P.u_je = us + sh.Lj
        P.Ds = shoulder_bore(b)
        P.has_seal = (sh.ext_side == side)
        if P.has_seal:
            P.seal = sh.seal
            P.u_t = max(P.u_je + SEAL_GAP, P.u_hs + T_SH)
            P.u_o = P.u_t + sh.seal.width_mm
        else:
            P.u_pb = P.u_je + POCKET_GAP
            P.u_o = P.u_pb + T_BACK
        P.R_b = b.outside_mm/2 + WALL_BOSS
        return P
    D.pk = {("p",+1): pocket(sp,+1), ("p",-1): pocket(sp,-1), ("g",+1): pocket(sg,+1), ("g",-1): pocket(sg,-1)}
    D.u_case = max(D.pk[("p",+1)].u_o, D.pk[("g",+1)].u_o)    # outer face of case pad (z)
    D.u_cov = max(D.pk[("p",-1)].u_o, D.pk[("g",-1)].u_o)     # outer face of cover pad (-z)
    D.z_top = D.u_case; D.z_bot = -D.u_cov
    # chamber circles
    Dp = max(pl.outside_mm, pu.outside_mm); Dg = max(gl.outside_mm, gu.outside_mm)
    D.rho_p = max(Rp + C_RUN, Dp/2 + 0.5)
    D.rho_g0 = max(Rg + C_RUN, Dg/2 + 0.5)
    D.rho_g = D.rho_g0 + c_extra
    D.e = e_shift
    D.cg = (D.a, -e_shift)            # centre of the gear-side chamber circle
    D.rg_ch = D.rho_g + e_shift       # its radius (top stays at rho_g)
    D.y_low = -(D.rho_g + 2*e_shift)  # lowest point of the oil space
    D.y_base = inst["base_top_y_mm"]; D.y_top = inst["space_mm"]["high"][1]
    top_room = D.y_top - D.rho_g0 - 0.1                       # keep the top strictly inside the space
    bot_room = (-D.y_base) - (D.rho_g0 + 2*e_shift) - 0.1     # and above the base plate
    D.W = max(3.3, min(W0, top_room, bot_room))
    holes = inst["tapped_holes_xz_mm"]
    D.holes = holes
    D.guard = inst.get("guard_plate_mm")
    D.foot_screw = cat.SCREWS[inst["foot_screw"]]
    return D

# ---- p6_plan ----


def plan_plugs(D, od, relax=0):
    a = D.a
    CH = hull_poly((0,0), D.rho_p, D.cg, D.rg_ch, 0.5)
    PADK = hull_poly((0,0), D.pk[("p",1)].R_b, (a,0), D.pk[("g",1)].R_b, 0.5)
    y0 = D.y_low
    coll = [8.0, 7.7, 7.5, 7.3][min(relax, 3)]      # collar radius 7 + clearance
    inside = [5.5, 5.3, 5.2, 5.1][min(relax, 3)]    # hole radius 5 + margin
    emin = [0.3, 0.2, 0.1, 0.0][min(relax, 3)]
    best = None
    r = D.rg_ch - 5.0 - emin - 0.5
    for th in np.arange(0, 30.01, 0.5):
        for sgn in (1, -1):
            t = math.radians(th*sgn)
            for rr in (r, r - 0.3, r - 0.6, r - 1.0, r - 1.5, r - 2.0):
                c = (D.cg[0] + rr*math.sin(t), D.cg[1] - rr*math.cos(t))
                edge = (c[1] - 5.0) - y0
                if edge < emin or edge > 2.9: continue
                if c[1] - 7.0 < D.y_base + 0.3: continue
                if sdist(CH, c) > -inside: continue
                if sdist(PADK, c) < coll: continue
                best = c; break
            if best: break
        if best: break
    if best is None and relax >= 3:
        best = (D.cg[0], y0 + 0.6)       # last resort: hole straddles the chamber bottom
    drain = best
    fill = None
    if drain is not None:
        xs = np.arange(-D.rho_p, a + D.rg_ch, 1.5); ys = np.arange(7.0 - 0.5*relax, D.rho_g, 1.5)
        G = np.array([(x, y) for x in xs for y in ys])
        s1 = -sdist_many(CH, G) - inside
        m1 = s1 >= 0
        G = G[m1]; s1 = s1[m1]
        if len(G):
            s2 = sdist_many(PADK, G) - coll
            m2 = (s2 >= 0) & (np.hypot(G[:,0]-drain[0], G[:,1]-drain[1]) >= 16)
            G = G[m2]; s1 = s1[m2]; s2 = s2[m2]
            if len(G):
                sc = np.minimum(s1, s2) + 0.01*G[:,1]
                k = int(np.argmax(sc)); fill = (float(G[k,0]), float(G[k,1]))
    if drain is not None and fill is None and relax >= 3:
        # last resort: best compromise position
        xs = np.arange(-D.rho_p, a + D.rg_ch, 1.5); ys = np.arange(6.0, D.rho_g, 1.5)
        G = np.array([(x, y) for x in xs for y in ys])
        s1 = -sdist_many(CH, G) - inside
        s2 = sdist_many(PADK, G) - coll
        ok = np.hypot(G[:,0]-drain[0], G[:,1]-drain[1]) >= 16
        sc = np.where(ok, np.minimum(s1, s2), -1e9)
        k = int(np.argmax(sc)); fill = (float(G[k,0]), float(G[k,1]))
    return drain, fill

def guard_blocks(D, q):
    """True if the key access path of a cover screw at q (100 mm from the head top, towards -z) meets the guard plate."""
    g = getattr(D, "guard", None)
    if not g: return False
    z_head = (D.z_j - D.T_C) - SC.head_height_mm
    z0, z1 = z_head - 100.0, z_head
    gz0, gz1 = g["z"][0], g["z"][1]
    if gz1 < z0 or gz0 > z1: return False
    r = SC.counterbore_mm/2.0 + 0.3
    return (g["x"][0] - r <= q[0] <= g["x"][1] + r) and (g["y"][0] - r <= q[1] <= g["y"][1] + r)

def plan_fasteners(D, od, level=0):
    a = D.a
    xs_p = [h[0] for h in D.holes if h[0] < a/2]; xs_g = [h[0] for h in D.holes if h[0] >= a/2]
    xh1 = max(xs_p); xh2 = min(xs_g)
    racc = D.foot_screw.counterbore_mm/2.0 + 0.5
    Xmin = xh1 + racc - (0.4 if level >= 2 else 0.0); Xmax = xh2 - racc + (0.4 if level >= 2 else 0.0)
    PADC = hull_poly((0,0), D.pk[("p",-1)].R_b, (a,0), D.pk[("g",-1)].R_b, 0.5)
    ring = np.vstack([hull_poly((0,0), D.rho_p + s, D.cg, D.rg_ch + s, 2.0) for s in (0.0, 2.0, D.W)])
    cand = []; offs = []
    for s in [EAR_S + 1.0*i for i in range(0, 8)]:
        Q = hull_poly((0,0), D.rho_p + s, D.cg, D.rg_ch + s, 1.0)
        for q in Q:
            x,y = q
            if y - (EAR_R + 0.05) < D.y_base: continue
            if y + (EAR_R + 0.05) > D.y_top: continue
            if x - EAR_R < Xmin: continue
            if x + EAR_R > Xmax: continue
            if guard_blocks(D, q): continue
            if level < 1 and sdist(PADC, q) < SC.counterbore_mm/2 + 0.5: continue
            if level >= 1 and sdist(PADC, q) < SC.counterbore_mm/2: continue
            cand.append((x,y)); offs.append(s)
    return np.array(cand), np.array(offs), ring, Xmin, Xmax

def _greedy(cand, offs, B, targets_mask0, ok0):
    n = len(cand)
    unc = targets_mask0.copy(); ok = ok0.copy(); screws = []
    while unc.any():
        cnt = B[:, unc].sum(axis=1).astype(float) - 0.05*(offs - EAR_S)
        cnt[~ok] = -1
        k = int(np.argmax(cnt))
        if cnt[k] <= 0: return screws, False
        screws.append(k)
        unc &= ~B[k]
        ok &= np.hypot(cand[:,0]-cand[k,0], cand[:,1]-cand[k,1]) >= 12.5
    return screws, True

def choose_pins_and_screws(D, od, cand, offs, ring, cov=34.0):
    n = len(cand)
    if n < 3: return None
    a = D.a
    Lb = a + D.rg_ch + D.rho_p + 2*D.W
    # coverage matrix on ring targets
    Bring = (np.hypot(cand[:,0][:,None]-ring[:,0][None,:], cand[:,1][:,None]-ring[:,1][None,:]) <= cov)
    # candidate pin pairs: farthest first
    sub = np.arange(0, n, 3)
    pairs = []
    for ii in sub:
        d = np.hypot(cand[sub,0]-cand[ii,0], cand[sub,1]-cand[ii,1])
        for jj in np.argsort(-d)[:4]:
            if d[jj] >= 0.6*Lb: pairs.append((d[jj] - 2.0*((offs[ii]-EAR_S)+(offs[sub[jj]]-EAR_S)), ii, sub[jj]))
    pairs.sort(reverse=True)
    tried = 0
    best_fallback = None
    for sc_, i1, i2 in pairs[:60]:
        p1 = cand[i1]; p2 = cand[i2]
        pins = [(float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1]))]
        extra = np.array([(p[0]+EAR_R*math.cos(2*math.pi*k/12), p[1]+EAR_R*math.sin(2*math.pi*k/12)) for p in pins for k in range(12)])
        Bex = (np.hypot(cand[:,0][:,None]-extra[:,0][None,:], cand[:,1][:,None]-extra[:,1][None,:]) <= cov)
        B = np.hstack([Bring, Bex])
        ok0 = np.ones(n, bool)
        for p in pins:
            ok0 &= np.hypot(cand[:,0]-p[0], cand[:,1]-p[1]) >= 12.5
        scr, good = _greedy(cand, offs, B, np.ones(B.shape[1], bool), ok0)
        if good:
            return pins, [(float(cand[k,0]), float(cand[k,1])) for k in scr], True
        if best_fallback is None: best_fallback = (pins, [(float(cand[k,0]), float(cand[k,1])) for k in scr])
        tried += 1
    if best_fallback: return best_fallback[0], best_fallback[1], False
    return None


def plan_screws_adaptive(D, od):
    res = None
    for level in (0, 1, 2):
        cand, offs, ring, Xmin, Xmax = plan_fasteners(D, od, level)
        if len(cand) < 3: continue
        for cov in (34.0, 36.0, 37.5, 38.5):
            res = choose_pins_and_screws(D, od, cand, offs, ring, cov=cov)
            if res is not None and res[2]: return res
    return res

# ---- p7_cad ----


def hull_wp(c1, r1, c2, r2, z0, z1):
    pass  # info only: stray import removed by us
    (x1,y1),(x2,y2) = c1,c2
    dx,dy = x2-x1, y2-y1
    d = math.hypot(dx,dy); ux,uy = dx/d, dy/d
    nU, nL = hull_params(c1,r1,c2,r2)
    p1U = (x1+r1*nU[0], y1+r1*nU[1]); p2U = (x2+r2*nU[0], y2+r2*nU[1])
    p1L = (x1+r1*nL[0], y1+r1*nL[1]); p2L = (x2+r2*nL[0], y2+r2*nL[1])
    m2 = (x2+r2*ux, y2+r2*uy); m1 = (x1-r1*ux, y1-r1*uy)
    w = (cq.Workplane("XY").workplane(offset=z0).moveTo(*p1U).lineTo(*p2U).threePointArc(m2, p2L)
         .lineTo(*p1L).threePointArc(m1, p1U).close())
    return w.extrude(z1-z0)

def box_xy(x0,y0,x1,y1,z0,z1):
    return cq.Workplane("XY").workplane(offset=z0).center((x0+x1)/2,(y0+y1)/2).rect(x1-x0,y1-y0).extrude(z1-z0)

def poly_xy(pts, z0, z1):
    return cq.Workplane("XY").workplane(offset=z0).polyline(pts).close().extrude(z1-z0)

def disc_xy(x,y,r,z0,z1):
    return cq.Workplane("XY").workplane(offset=z0).center(x,y).circle(r).extrude(z1-z0)

def closed_outline_face(solid2d, r=3.0):
    """morphological closing (dilate r, erode r) of the 2D region = bottom faces of solid2d."""
    try:
        faces = solid2d.faces("<Z").vals()
        grown = None
        for f in faces:
            w = f.outerWire()
            w1 = w.offset2D(r, "arc")[0]
            fs = cq.Face.makeFromWires(w1)
            bb = fs.BoundingBox()
            sol = cq.Workplane("XY").add(cq.Solid.extrudeLinear(fs.translate(cq.Vector(0, 0, -bb.zmin)), cq.Vector(0, 0, 1.0)))
            grown = sol if grown is None else grown.union(sol)
        gf = grown.faces("<Z").vals()
        if len(gf) > 1:
            gf = sorted(gf, key=lambda f: -f.Area())
        w = gf[0].outerWire()
        w2 = w.offset2D(-r, "arc")[0]
        face = cq.Face.makeFromWires(w2)
        if not face.isValid() or face.Area() < 0.5*max(f.Area() for f in faces):
            raise RuntimeError("closing produced a bad face")
        return face
    except Exception:
        faces = sorted(solid2d.faces("<Z").vals(), key=lambda f: -f.Area())
        return cq.Face.makeFromWires(faces[0].outerWire())

def extrude_face(face, z0, z1):
    # face is planar at some z; move to z0 and extrude to z1
    bb = face.BoundingBox()
    f = face.translate(cq.Vector(0,0,z0-bb.zmin))
    return cq.Workplane("XY").add(cq.Solid.extrudeLinear(f, cq.Vector(0,0,z1-z0)))

# ---- p8_build ----


T_FOOT = 12.0
R_FOOT_X = 9.0
L_SCREW = 20          # M4x20 : head on cover, engaged 10 in case
TAP_DEPTH = 12.5
PIN_L = 16
PIN_LC = 7.0          # pin length inside the cover (recessed 3 from outer face)
PIN_LK = PIN_L - PIN_LC
PIN_HOLE_DEPTH = PIN_LK + 1.0

def cyl_z(x, y, r, z0, z1):
    return cq.Workplane("XY").workplane(offset=z0).center(x, y).circle(r).extrude(z1 - z0)

def cyl_y(x, z, r, y0, y1):
    return cq.Workplane("XZ").workplane(offset=-y1).center(x, z).circle(r).extrude(y1 - y0)

def make_plan(D0, od):
    PL = NS()
    PL.drain = None; PL.filler = None
    a = D0.a
    xs_g = [h[0] for h in D0.holes if h[0] >= a/2]
    racc = D0.foot_screw.counterbore_mm/2.0 + 0.5
    e_cor = (min(xs_g) - racc - a) - D0.W - D0.rho_g0
    found = None
    for margin in (4.5, 3.4):
        e_base = (-D0.y_base - D0.rho_g0 - margin)/2.0
        e_max = max(0.0, min(e_base, e_cor, 8.0))
        es = [0.5*k for k in range(0, int(e_max/0.5) + 1)]
        if e_max - es[-1] > 0.05: es.append(e_max)
        for relax in (0, 1, 2):
            for e in es:
                D2 = design(od, e_shift=e)
                dr, fl = plan_plugs(D2, od, relax)
                if dr is not None and fl is not None:
                    found = (D2, dr, fl); break
            if found: break
        if found: break
    if found is None:
        D2 = design(od, e_shift=es[-1])
        dr, fl = plan_plugs(D2, od, 3)
        found = (D2, dr, fl)
    D2, dr, fl = found
    PL.D = D2; PL.drain = dr; PL.filler = fl; PL.c_extra = D2.e
    pins, screws, ok = plan_screws_adaptive(D2, od)
    PL.pins = pins; PL.screws = screws; PL.cov_ok = ok
    return PL

def pocket_cuts(D, key, side):
    """list of cutting solids for the bearing pocket of shaft `key` on `side` (+1 case, -1 cover)."""
    P = D.pk[(key, side)]; sh = D.sh[key]; x = sh.x
    zf = D.z_f if side > 0 else D.z_j
    Z = lambda u: side*u
    cuts = []
    # bearing seat bore: from chamber side (extend 1 mm into the chamber) to housing shoulder
    z0, z1 = sorted([zf - side*1.0, Z(P.u_hs)])
    cuts.append(cyl_z(x, 0, P.D/2, z0, z1))
    if P.has_seal:
        z0, z1 = sorted([Z(P.u_hs) - side*0.5, Z(P.u_t)])
        cuts.append(cyl_z(x, 0, P.Ds/2, z0, z1))
        z0, z1 = sorted([Z(P.u_t) - side*0.0, Z(P.u_o) + side*1.0])
        cuts.append(cyl_z(x, 0, P.seal.bore_mm/2, z0, z1))
    else:
        z0, z1 = sorted([Z(P.u_hs) - side*0.5, Z(P.u_pb)])
        cuts.append(cyl_z(x, 0, P.Ds/2, z0, z1))
    return cuts

def finalize_pockets(D):
    # flush the seal with the pad top, blind pockets keep their depth
    for side, u_pad in ((+1, D.u_case), (-1, D.u_cov)):
        for key in ("p", "g"):
            P = D.pk[(key, side)]
            if P.has_seal:
                P.u_o = u_pad
                P.u_t = u_pad - P.seal.width_mm

def build_cover(D, PL):
    a = D.a
    ears = PL.screws + PL.pins
    base = hull_wp((0,0), D.rho_p + D.W, D.cg, D.rg_ch + D.W, 0, 1)
    for (x, y) in ears:
        base = base.union(disc_xy(x, y, EAR_R, 0, 1))
    face = closed_outline_face(base)
    z_in = D.z_j; z_out = D.z_j - D.T_C
    cover = extrude_face(face, z_out, z_in)
    cover = cover.intersect(box_xy(-1000, D.y_base, 1000, D.y_top, z_out - 1, z_in + 1))
    # pad
    padc = hull_wp((0,0), D.pk[("p",-1)].R_b, (a,0), D.pk[("g",-1)].R_b, D.z_bot, z_out)
    cover = cover.union(padc)
    for key in ("p", "g"):
        for c in pocket_cuts(D, key, -1):
            cover = cover.cut(c)
    # screw clearance holes, pin holes
    for (x, y) in PL.screws:
        cover = cover.cut(cyl_z(x, y, SC.clearance_hole_mm/2, z_out - 1, z_in + 1))
    for (x, y) in PL.pins:
        cover = cover.cut(cyl_z(x, y, PIN_D/2, z_out - 1, z_in - 0.0 + 0.0))
    return cover

def case_outline_solid(D, PL, od):
    a = D.a
    ears = PL.screws + PL.pins
    base = hull_wp((0,0), D.rho_p + D.W, D.cg, D.rg_ch + D.W, 0, 1)
    xs_p = [h[0] for h in D.holes if h[0] < a/2]; xs_g = [h[0] for h in D.holes if h[0] >= a/2]
    xh1 = max(xs_p); xh2 = min(xs_g)
    cb = D.foot_screw.counterbore_mm
    x_out_p = -(D.rho_p + D.W); x_out_g = a + D.rg_ch + D.W
    xw_p = max(x_out_p, xh1 + cb/2 + 4.5); xw_g = min(x_out_g, xh2 - cb/2 - 4.5)
    rfx = max(9.0, cb/2 + 1.5)
    yb = D.y_base; yf = yb + T_FOOT
    base = base.union(poly_xy([(xw_p, yb), (xw_g, yb), (xw_g, -D.e), (xw_p, 0.0)], 0, 1))
    base = base.union(box_xy(xh1 - rfx, yb, xw_p + 1.0, yf, 0, 1))
    base = base.union(box_xy(xw_g - 1.0, yb, xh2 + rfx, yf, 0, 1))
    for (x, y) in ears:
        base = base.union(disc_xy(x, y, EAR_R, 0, 1))
    D.xw_p, D.xw_g, D.xh1, D.xh2, D.rfx = xw_p, xw_g, xh1, xh2, rfx
    return base

def build_case(D, PL, od):
    a = D.a
    base = case_outline_solid(D, PL, od)
    face = closed_outline_face(base)
    z_in = D.z_j; z_out = D.z_f + D.T_K
    case = extrude_face(face, z_in, z_out)
    case = case.intersect(box_xy(-1000, D.y_base, 1000, D.y_top, z_in - 1, z_out + 1))
    zlo = min(h[1] for h in D.holes) - 8.5
    if zlo < z_in - 1e-6:
        yb = D.y_base; yf = yb + T_FOOT
        case = case.union(box_xy(D.xh1 - D.rfx, yb, D.xw_p + 1.0, yf, zlo, z_in + 0.0))
        case = case.union(box_xy(D.xw_g - 1.0, yb, D.xh2 + D.rfx, yf, zlo, z_in + 0.0))
    # chamber
    case = case.cut(hull_wp((0,0), D.rho_p, D.cg, D.rg_ch, D.z_j - 1, D.z_f))
    # pad
    padk = hull_wp((0,0), D.pk[("p",1)].R_b, (a,0), D.pk[("g",1)].R_b, z_out, D.z_top)
    case = case.union(padk)
    for key in ("p", "g"):
        for c in pocket_cuts(D, key, +1):
            case = case.cut(c)
    # plug holes
    for p in (PL.drain, PL.filler):
        if p is not None:
            case = case.cut(cyl_z(p[0], p[1], 5.0, D.z_f - 0.5, z_out + 1))
    # tapped holes and pin holes in the rim
    for (x, y) in PL.screws:
        case = case.cut(cyl_z(x, y, SC.thread_mm/2, D.z_j - 1, D.z_j + TAP_DEPTH))
    for (x, y) in PL.pins:
        case = case.cut(cyl_z(x, y, PIN_D/2, D.z_j - 1, D.z_j + PIN_HOLE_DEPTH))
    # foot holes
    ch = D.foot_screw.clearance_hole_mm
    for (x, z) in D.holes:
        case = case.cut(cyl_y(x, z, ch/2, D.y_base - 1, D.y_base + T_FOOT + 1))
    return case

# ---- p9_asm ----


def place_parts(D, PL, od):
    parts = {}
    def tr(wp, x=0, y=0, z=0):
        return wp.val().translate(cq.Vector(x, y, z))
    for key in ("p", "g"):
        sh = D.sh[key]
        # bearings
        parts["bear_%s_L" % key] = tr(cat.part(sh.bl.designation), sh.x, 0, sh.zL - sh.bl.width_mm)
        parts["bear_%s_U" % key] = tr(cat.part(sh.bu.designation), sh.x, 0, sh.zU)
        # seal
        side = sh.ext_side
        P = D.pk[(key, side)]
        if side > 0:
            parts["seal_%s" % key] = tr(cat.part(P.seal.designation), sh.x, 0, P.u_t)
        else:
            parts["seal_%s" % key] = tr(cat.part(P.seal.designation), sh.x, 0, -P.u_o)
    z_out = D.z_j - D.T_C
    scr = cat.part("ISO 4762 %sx%d" % (SCREW_SIZE, L_SCREW)).val()
    scr = scr.rotate(cq.Vector(0,0,0), cq.Vector(1,0,0), 180)
    for i, (x, y) in enumerate(PL.screws):
        parts["screw_%d" % i] = scr.translate(cq.Vector(x, y, z_out))
    pin = cat.part("ISO 8734 %gx%d" % (PIN_D, PIN_L)).val()
    for i, (x, y) in enumerate(PL.pins):
        parts["pin_%d" % i] = pin.translate(cq.Vector(x, y, D.z_j - PIN_LC))
    plug = cat.part(PLUG).val()
    for nm, p in (("plug_drain", PL.drain), ("plug_fill", PL.filler)):
        if p is not None:
            parts[nm] = plug.translate(cq.Vector(p[0], p[1], D.z_f + D.T_K))
    return parts

def common_vol(A, B):
    try:
        bbA = A.BoundingBox(); bbB = B.BoundingBox()
        if (bbA.xmax < bbB.xmin or bbB.xmax < bbA.xmin or bbA.ymax < bbB.ymin or bbB.ymax < bbA.ymin
            or bbA.zmax < bbB.zmin or bbB.zmax < bbA.zmin):
            return 0.0
        c = A.intersect(B)
        return c.Volume()
    except Exception as e:
        return -1.0


# ---- main ----
def single_solid(shape):
    s = shape.val() if hasattr(shape, "val") else shape
    if isinstance(s, cq.Solid):
        return s
    sols = s.Solids()
    if not sols:
        raise RuntimeError("no solid")
    return max(sols, key=lambda q: q.Volume())

ATTEMPTS = [
    {},
    {"W0": 4.3, "T_COVER": 10.5},
    {"W0": 3.8, "C_RUN": 1.4},
    {"W0": 4.6, "EAR_S": EAR_S + 0.15, "T_COVER": 11.0},
    {"W0": 4.0, "EAR_S": EAR_S + 0.3, "C_RUN": 1.6},
]

def selfcheck(od, D, PL, case, cover, parts):
    problems = []
    if PL.drain is None or PL.filler is None: problems.append("plug position")
    if not PL.cov_ok: problems.append("joint coverage")
    if not (cover.isValid() and case.isValid()): problems.append("invalid solid")
    inst = od["installation"]
    lo = inst["space_mm"]["low"]; hi = inst["space_mm"]["high"]
    for nm, s in (("case", case), ("cover", cover)):
        bb = s.BoundingBox()
        if (bb.xmin < lo[0]-1e-6 or bb.xmax > hi[0]+1e-6 or bb.ymin < lo[1]-1e-6 or bb.ymax > hi[1]+1e-6
                or bb.zmin < lo[2]-1e-6 or bb.zmax > hi[2]+1e-6):
            problems.append("space " + nm)
    for k, p in parts.items():
        if p.BoundingBox().ymin < inst["base_top_y_mm"] - 1e-6: problems.append("below base " + k)
    mass = (case.Volume() + cover.Volume())*inst["density_kg_m3"]*1e-9
    if mass > inst["max_mass_kg"]: problems.append("mass")
    if common_vol(case, cover) > 0.001: problems.append("case/cover overlap")
    for k, p in parts.items():
        for nm, s in (("case", case), ("cover", cover)):
            v = common_vol(p, s)
            if v > 0.001 or v < 0: problems.append("overlap %s %s" % (k, nm))
    return problems

def mirror_order(od):
    """the same order seen with z reversed (used when the case is better placed on the other side)"""
    import copy
    m = copy.deepcopy(od)
    for key in ("pinion_shaft", "gear_shaft"):
        s = m[key]
        zl, zu = s["shoulders_z_mm"]
        s["shoulders_z_mm"] = [-zu, -zl]
        s["end_z_mm"] = -s["end_z_mm"]
        for pull in ("belt_pull", "chain_pull"):
            if pull in s: s[pull]["at_z_mm"] = -s[pull]["at_z_mm"]
    inst = m["installation"]
    inst["tapped_holes_xz_mm"] = [[x, -z] for x, z in inst["tapped_holes_xz_mm"]]
    if "guard_plate_mm" in inst:
        gz = inst["guard_plate_mm"]["z"]
        inst["guard_plate_mm"]["z"] = [-gz[1], -gz[0]]
    lo = inst["space_mm"]["low"]; hi = inst["space_mm"]["high"]
    inst["space_mm"]["low"] = [lo[0], lo[1], -hi[2]]; inst["space_mm"]["high"] = [hi[0], hi[1], -lo[2]]
    m["oil_space_points_mm"] = [[x, y, -z] for x, y, z in od["oil_space_points_mm"]]
    return m

def build_frame(od, att):
    g = globals()
    base = {k: g[k] for k in ("W0", "T_COVER", "C_RUN", "EAR_S")}
    try:
        for k, v in att.items(): g[k] = v
        D0 = design(od)
        PL = make_plan(D0, od)
        D = PL.D
        finalize_pockets(D)
        cover = single_solid(build_cover(D, PL))
        case = single_solid(build_case(D, PL, od))
        parts = place_parts(D, PL, od)
        return D, PL, case, cover, parts
    finally:
        for k, v in base.items(): g[k] = v

def mirror_shapes(case, cover, parts):
    return (single_solid(case.mirror("XY")), single_solid(cover.mirror("XY")), {k: v.mirror("XY") for k, v in parts.items()})

FORCE_FRAME = os.environ.get("REDUCER_FRAME")

def build_model(od):
    frames = [False, True]
    if FORCE_FRAME == "A": frames = [False]
    if FORCE_FRAME == "B": frames = [True]
    last = None; first = None; best = None
    for att in ATTEMPTS:
        for mirrored in frames:
            od_f = mirror_order(od) if mirrored else od
            try:
                D, PL, case, cover, parts = build_frame(od_f, att)
                if mirrored:
                    case, cover, parts = mirror_shapes(case, cover, parts)
                res = (D, PL, case, cover, parts)
                probs = selfcheck(od, D, PL, case, cover, parts)
                if first is None: first = res
                if not probs:
                    return res
                sys.stderr.write("frame %s attempt %r: problems %r\n" % ("B" if mirrored else "A", att, probs))
                if best is None or len(probs) < best[0]: best = (len(probs), res)
            except Exception as e:
                last = e
                sys.stderr.write("frame %s attempt failed: %r\n" % ("B" if mirrored else "A", e))
    if best is not None: return best[1]
    if first is not None: return first
    raise last

def main(argv):
    if len(argv) < 3:
        print("usage: program.py <order>.json <out>.step"); return 2
    od = json.load(open(argv[1]))
    D, PL, case, cover, parts = build_model(od)
    shapes = [case, cover] + [parts[k] for k in sorted(parts)]
    comp = cq.Compound.makeCompound(shapes)
    cq.exporters.export(comp, argv[2], exportType="STEP")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv))

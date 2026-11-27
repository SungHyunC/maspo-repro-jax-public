"""One JSBSim 1.3.0 frame (FGFDMExec::Run) as a pure JAX function, for the F-16 and A-4 models.

Model order per frame (FGFDMExec.h eModels): Propagate, Input, Inertial, Atmosphere, Winds, Systems
(FCS), MassBalance, Auxiliary, Propulsion, Aerodynamics, GroundReactions (s2s.ground), ExternalReactions,
BuoyantForces, Aircraft, Accelerations. Every module reads what the modules before it computed in
this frame and what the modules after it computed in the previous frame, exactly as in JSBSim:
  - Propagate integrates with the accelerations of the previous frame (EOM in the ECI frame,
    rotational position/rate rectangular Euler, translational rate Adams-Bashforth 2, translational
    position Adams-Bashforth 3, WGS84 J2 gravity, rotating Earth);
  - the FCS reads alpha, Mach, vc, n-pilot, ... of the previous frame and runs its components with
    the channel dt captured when the model was loaded (1/120 s; HHMARL sets dt = 0.01 s afterwards);
  - Auxiliary computes pilot accelerations from the previous frame's accelerations.
State is a dict pytree of float64 arrays for one aircraft; batch it with jax.vmap.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import consts as C
from .ground import GroundReactions
from .jfunc import compile_function, make_table1, make_table2
from .xmlparse import parse_aircraft

jax.config.update("jax_enable_x64", True)

A_E, B_E = C.SEMIMAJOR, C.SEMIMINOR
EC = B_E / A_E
EC2 = EC * EC
E2 = 1.0 - EC2
CC = A_E * E2
OMEGA = np.array([0.0, 0.0, C.OMEGA_EARTH])
FCS_DT = 1.0 / 120.0          # FGFDMExec default dT when the model is loaded (FGFCSComponent::dt)


# ----------------------------------------------------------------------------------------------
# rotations (FGQuaternion / FGMatrix33 conventions; matrices are row-major numpy-style here)

def quat_T(q):
    q0, q1, q2, q3 = q[0], q[1], q[2], q[3]
    q0q0, q1q1, q2q2, q3q3 = q0 * q0, q1 * q1, q2 * q2, q3 * q3
    q0q1, q0q2, q0q3 = q0 * q1, q0 * q2, q0 * q3
    q1q2, q1q3, q2q3 = q1 * q2, q1 * q3, q2 * q3
    return jnp.array([
        [q0q0 + q1q1 - q2q2 - q3q3, 2.0 * (q1q2 + q0q3), 2.0 * (q1q3 - q0q2)],
        [2.0 * (q1q2 - q0q3), q0q0 - q1q1 + q2q2 - q3q3, 2.0 * (q2q3 + q0q1)],
        [2.0 * (q1q3 + q0q2), 2.0 * (q2q3 - q0q1), q0q0 - q1q1 - q2q2 + q3q3]])


def quat_from_mat(m):
    """FGMatrix33::GetQuaternion (no normalisation)."""
    m11, m12, m13 = m[0, 0], m[0, 1], m[0, 2]
    m21, m22, m23 = m[1, 0], m[1, 1], m[1, 2]
    m31, m32, m33 = m[2, 0], m[2, 1], m[2, 2]
    t = jnp.stack([1.0 + m11 + m22 + m33, 1.0 + m11 - m22 - m33,
                   1.0 - m11 + m22 - m33, 1.0 - m11 - m22 + m33])
    idx = jnp.argmax(t)
    s = 0.5 * jnp.sqrt(jnp.maximum(t, 0.0))
    s0, s1, s2, s3 = s[0], s[1], s[2], s[3]
    safe = lambda v: jnp.where(v == 0.0, 1.0, v)
    c0 = jnp.stack([s0, 0.25 * (m23 - m32) / safe(s0), 0.25 * (m31 - m13) / safe(s0), 0.25 * (m12 - m21) / safe(s0)])
    c1 = jnp.stack([0.25 * (m23 - m32) / safe(s1), s1, 0.25 * (m12 + m21) / safe(s1), 0.25 * (m31 + m13) / safe(s1)])
    c2 = jnp.stack([0.25 * (m31 - m13) / safe(s2), 0.25 * (m12 + m21) / safe(s2), s2, 0.25 * (m23 + m32) / safe(s2)])
    c3 = jnp.stack([0.25 * (m12 - m21) / safe(s3), 0.25 * (m13 + m31) / safe(s3), 0.25 * (m23 + m32) / safe(s3), s3])
    return jnp.select([idx == 0, idx == 1, idx == 2], [c0, c1, c2], c3)


def quat_mul(a, b):
    return jnp.stack([
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]])


def quat_qdot(q, w):
    p, qq, r = w[0], w[1], w[2]
    return jnp.stack([
        -0.5 * (q[1] * p + q[2] * qq + q[3] * r),
        0.5 * (q[0] * p - q[3] * qq + q[2] * r),
        0.5 * (q[3] * p + q[0] * qq - q[1] * r),
        0.5 * (-q[2] * p + q[1] * qq + q[0] * r)])


def quat_normalize(q):
    n = jnp.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    keep = (n == 0.0) | (jnp.abs(n - 1.0) < 1e-10)
    return jnp.where(keep, q, q * (1.0 / jnp.where(n == 0.0, 1.0, n)))


def quat_from_euler(phi, tht, psi):
    """FGQuaternion::InitializeFromEulerAngles (normalised)."""
    thtd2, psid2, phid2 = 0.5 * tht, 0.5 * psi, 0.5 * phi
    Sthtd2, Spsid2, Sphid2 = jnp.sin(thtd2), jnp.sin(psid2), jnp.sin(phid2)
    Cthtd2, Cpsid2, Cphid2 = jnp.cos(thtd2), jnp.cos(psid2), jnp.cos(phid2)
    Cphid2Cthtd2 = Cphid2 * Cthtd2
    Cphid2Sthtd2 = Cphid2 * Sthtd2
    Sphid2Sthtd2 = Sphid2 * Sthtd2
    Sphid2Cthtd2 = Sphid2 * Cthtd2
    q = jnp.stack([Cphid2Cthtd2 * Cpsid2 + Sphid2Sthtd2 * Spsid2,
                   Sphid2Cthtd2 * Cpsid2 - Cphid2Sthtd2 * Spsid2,
                   Cphid2Sthtd2 * Cpsid2 + Sphid2Cthtd2 * Spsid2,
                   Cphid2Cthtd2 * Spsid2 - Sphid2Sthtd2 * Cpsid2])
    return quat_normalize(q)


def euler_from_mat(m):
    """FGMatrix33::GetEuler: (phi, theta, psi in [0, 2pi))."""
    m13 = m[0, 2]
    lock_hi = m13 <= -1.0
    lock_lo = m13 >= 1.0
    lock = lock_hi | lock_lo
    tht = jnp.where(lock_hi, 0.5 * math.pi, jnp.where(lock_lo, -0.5 * math.pi,
                                                      jnp.arcsin(jnp.clip(-m13, -1.0, 1.0))))
    phi = jnp.where(lock, jnp.arctan2(-m[2, 1], m[1, 1]), jnp.arctan2(m[1, 2], m[2, 2]))
    psi = jnp.arctan2(m[0, 1], m[0, 0])
    psi = jnp.where(psi < 0.0, psi + 2.0 * math.pi, psi)
    psi = jnp.where(lock, 0.0, psi)
    return phi, tht, psi


def quat_euler_trig(q):
    """Euler angles with the sines/cosines FGQuaternion caches (sin(theta) = -T13)."""
    T = quat_T(q)
    phi, tht, psi = euler_from_mat(T)
    return T, (phi, tht, psi), (jnp.sin(phi), -T[0, 2], jnp.sin(psi)), (jnp.cos(phi), jnp.cos(tht), jnp.cos(psi))


# ----------------------------------------------------------------------------------------------
# Earth (FGLocation, FGInertial)

def _sign(x):
    return jnp.where(x >= 0.0, 1.0, -1.0)


def location(r):
    """FGLocation::ComputeDerivedUnconditional for ECEF r (ft)."""
    x, y, z = r[0], r[1], r[2]
    radius = jnp.sqrt(x * x + y * y + z * z)
    rxy = jnp.sqrt(x * x + y * y)
    rxy_s = jnp.where(rxy == 0.0, 1.0, rxy)
    sinLon = jnp.where(rxy == 0.0, 0.0, y / rxy_s)
    cosLon = jnp.where(rxy == 0.0, 1.0, x / rxy_s)
    lon = jnp.where(rxy == 0.0, 0.0, jnp.arctan2(y, x))
    lat_gc = jnp.arctan2(z, rxy)
    s0 = jnp.abs(z)
    zc = EC * s0
    c0 = EC * rxy
    c02 = c0 * c0
    s02 = s0 * s0
    a02 = c02 + s02
    a0 = jnp.sqrt(a02)
    a03 = a02 * a0
    s1 = zc * a03 + CC * s02 * s0
    c1 = rxy * a03 - CC * c02 * c0
    cs0c0 = CC * c0 * s0
    b0 = 1.5 * cs0c0 * ((rxy * s0 - zc * c0) * a0 - cs0c0)
    s1 = s1 * a03 - b0 * s0
    cc = EC * (c1 * a03 - b0 * c0)
    geod_lat = _sign(z) * jnp.arctan(s1 / cc)
    s12 = s1 * s1
    cc2 = cc * cc
    norm = jnp.sqrt(s12 + cc2)
    cosLat = cc / norm
    sinLat = _sign(z) * s1 / norm
    geod_alt = (rxy * cc + s0 * s1 - A_E * jnp.sqrt(EC2 * s12 + cc2)) / norm
    Tec2l = jnp.array([[-cosLon * sinLat, -sinLon * sinLat, cosLat],
                       [-sinLon, cosLon, 0.0],
                       [-cosLon * cosLat, -sinLon * cosLat, -sinLat]])
    cgc = jnp.cos(lat_gc)
    slr = A_E * EC / jnp.sqrt(1.0 - E2 * cgc * cgc)
    return {"radius": radius, "lon": lon, "lat_gc": lat_gc, "geod_lat": geod_lat, "geod_alt": geod_alt,
            "Tec2l": Tec2l, "sea_level_radius": slr}


def gravity_j2(r, loc):
    rad = loc["radius"]
    sinLat = jnp.sin(loc["lat_gc"])
    adivr = A_E / rad
    pre = 1.5 * C.J2 * adivr * adivr
    xy = 1.0 - 5.0 * (sinLat * sinLat)
    zz = 3.0 - 5.0 * (sinLat * sinLat)
    g = C.GM / (rad * rad)
    return jnp.stack([-g * ((1.0 + pre * xy) * r[0] / rad),
                      -g * ((1.0 + pre * xy) * r[1] / rad),
                      -g * ((1.0 + pre * zz) * r[2] / rad)])


def ic_position(lon_deg, lat_geod_deg, h_sl_ft):
    """FGInitialCondition::SetAltitudeASLFtIC with lastLatitudeSet == setgeod (the HHMARL reset order):
    the point of geodetic latitude lat whose |r| - sea-level-radius(geocentric lat) == h_sl_ft.
    The fixed-point iteration stops like JSBSim's (|n - prev_n| <= 1e-15 or 10 iterations)."""
    lon = jnp.radians(lon_deg)
    geod = jnp.radians(lat_geod_deg)
    alt = jnp.asarray(h_sl_ft, dtype=jnp.float64)
    a, b = A_E, B_E
    e2 = 1.0 - b * b / (a * a)
    cosG, sinG = jnp.cos(geod), jnp.sin(geod)
    N = a / jnp.sqrt(1 - e2 * sinG * sinG)
    use_tan = cosG > jnp.abs(sinG)
    # tan branch
    tanG = sinG / cosG
    x0 = N * e2 * cosG
    n, prev_n, x = jnp.asarray(e2), jnp.asarray(1.0), jnp.asarray(0.0)
    for _ in range(10):
        act = jnp.abs(n - prev_n) > 1E-15
        tanLat = (1 - n) * tanG
        cos2Lat = 1. / (1. + tanLat * tanLat)
        slr = b / jnp.sqrt(1. - e2 * cos2Lat)
        xn = (slr + alt) * jnp.sqrt(cos2Lat)
        x = jnp.where(act, xn, x)
        prev_n, n = jnp.where(act, n, prev_n), jnp.where(act, x0 / jnp.where(act, xn, 1.0), n)
    alt_tan = x / cosG - N
    # cotan branch
    sinG_s = jnp.where(sinG == 0.0, 1.0, sinG)
    cotG = cosG / sinG_s
    z0 = N * e2 * sinG
    n, prev_n, z = jnp.asarray(e2), jnp.asarray(1.0), jnp.asarray(0.0)
    for _ in range(10):
        act = jnp.abs(n - prev_n) > 1E-15
        cotLat = cotG / (1 - n)
        sin2Lat = 1. / (1. + cotLat * cotLat)
        cos2Lat = 1. - sin2Lat
        slr = b / jnp.sqrt(1. - e2 * cos2Lat)
        zn = (slr + alt) * jnp.where(cotLat >= 0.0, 1.0, -1.0) * jnp.sqrt(sin2Lat)
        z = jnp.where(act, zn, z)
        prev_n, n = jnp.where(act, n, prev_n), jnp.where(act, z0 / jnp.where(act, z0 + zn, 1.0), n)
    alt_cot = z / sinG_s - N * (1 - e2)
    geod_alt = jnp.where(use_tan, alt_tan, alt_cot)
    slat, clat = jnp.sin(geod), jnp.cos(geod)
    RN = A_E / jnp.sqrt(1.0 - E2 * slat * slat)
    return jnp.stack([(RN + geod_alt) * clat * jnp.cos(lon), (RN + geod_alt) * clat * jnp.sin(lon),
                      ((1 - E2) * RN + geod_alt) * slat])


# ----------------------------------------------------------------------------------------------
# Standard atmosphere (FGStandardAtmosphere with no bias/gradient/humidity)

class Atmosphere:
    def __init__(self):
        alt = np.array(C.STD_ATM_ALT)
        T = np.array(C.STD_ATM_T)
        self.alt, self.T = alt, T
        n = len(alt)
        self.lapse = np.array([(T[b + 1] - T[b]) / (alt[b + 1] - alt[b]) for b in range(n - 1)])
        pb = [C.StdDaySLpressure]
        for b in range(n - 1):
            Tmb = T[b]
            dH = alt[b + 1] - alt[b]
            L = self.lapse[b]
            if L != 0.0:
                pb.append(pb[b] * (Tmb / (Tmb + L * dH)) ** (C.g0 / (C.Rdry * L)))
            else:
                pb.append(pb[b] * math.exp(-C.g0 * dH / (C.Rdry * Tmb)))
        self.pb = np.array(pb)
        self.db = self.pb / (C.Rdry * T)
        self.ttab = make_table1(alt, T)
        self.sl_density = C.StdDaySLpressure / (C.Rdry * C.StdDaySLtemperature)

    @staticmethod
    def geopot(h):
        return (h * C.EarthRadiusAtm) / (C.EarthRadiusAtm + h)

    @staticmethod
    def geomet(hp):
        return (hp * C.EarthRadiusAtm) / (C.EarthRadiusAtm - hp)

    def temperature(self, h):
        hp = self.geopot(h)
        return jnp.where(hp >= 0.0, self.ttab(hp), self.T[0] + hp * self.lapse[0])

    def pressure(self, h):
        hp = self.geopot(h)
        n = len(self.alt)
        # base layer b: number of table altitudes alt[1..n-2] that are <= hp
        b = jnp.zeros((), dtype=jnp.int32)
        for k in range(n - 2):
            b = jnp.where(hp >= self.alt[k + 1], k + 1, b)
        base_alt = jnp.asarray(self.alt)[b]
        Tmb = self.temperature(self.geomet(base_alt))
        dH = hp - base_alt
        L = jnp.asarray(self.lapse)[b]
        PB = jnp.asarray(self.pb)[b]
        Ls = jnp.where(L == 0.0, 1.0, L)
        p_lapse = PB * jnp.power(Tmb / (Tmb + L * dH), C.g0 / (C.Rdry * Ls))
        p_iso = PB * jnp.exp(-C.g0 * dH / (C.Rdry * Tmb))
        return jnp.where(L != 0.0, p_lapse, p_iso)

    def density_altitude(self, rho):
        n = len(self.db)
        # first b in [0, n-3] with rho >= db[b+1], else n-2
        b = jnp.full((), n - 2, dtype=jnp.int32)
        for k in reversed(range(n - 2)):
            b = jnp.where(rho >= self.db[k + 1], k, b)
        Tmb = jnp.asarray(self.T)[b]
        Hb = jnp.asarray(self.alt)[b]
        L = jnp.asarray(self.lapse)[b]
        pb = jnp.asarray(self.db)[b]
        Ls = jnp.where(L == 0.0, 1.0, L)
        h_lapse = Hb + (Tmb / Ls) * (jnp.power(rho / pb, -1.0 / (1.0 + C.g0 / (C.Rdry * Ls))) - 1.0)
        h_iso = Hb + (-C.Rdry * Tmb / C.g0) * jnp.log(rho / pb)
        return self.geomet(jnp.where(L != 0.0, h_lapse, h_iso))

    def __call__(self, h):
        T = self.temperature(h)
        P = self.pressure(h)
        rho = P / (C.Rdry * T)
        a = jnp.sqrt(C.SHRatio * C.Rdry * T)
        return {"T": T, "P": P, "rho": rho, "a": a, "rho_ratio": rho / self.sl_density,
                "density_alt": self.density_altitude(rho)}


# ----------------------------------------------------------------------------------------------
# Auxiliary airspeed functions (FGAuxiliary)

_SH = C.SHRatio


def pitot_total_pressure(mach, p):
    a = (_SH - 1.0) / 2.0
    b = _SH / (_SH - 1.0)
    c = 2.0 * b
    d = 1.0 / (_SH - 1.0)
    coeff = (0.5 * (_SH + 1.0)) ** b * ((_SH + 1.0) / (_SH - 1.0)) ** d
    sub = p * jnp.power(1.0 + a * mach * mach, b)
    sup = p * coeff * jnp.power(mach, c) / jnp.power(jnp.maximum(c * mach * mach - 1.0, 1e-300), d)
    return jnp.where(mach < 0.0, p, jnp.where(mach < 1.0, sub, sup))


def mach_from_impact_pressure(qc, p):
    a = 2.0 / (_SH - 1.0)
    b = (_SH - 1.0) / _SH
    c = 2.0 / b
    d = 0.5 * a
    coeff = (0.5 * (_SH + 1.0)) ** (-0.25 * c) * (0.5 * (_SH + 1.0) / _SH) ** (-0.5 * d)
    A = qc / p + 1.0
    M = jnp.sqrt(a * (jnp.power(A, b) - 1.0))
    Ms = M
    for _ in range(10):
        Ms = coeff * jnp.sqrt(A * jnp.power(1.0 - 1.0 / (c * Ms * Ms), d))
    return jnp.where(M > 1.0, Ms, M)


def vcal_from_mach(mach, p):
    qc = pitot_total_pressure(mach, p) - p
    return C.StdDaySLsoundspeed * mach_from_impact_pressure(qc, C.StdDaySLpressure)


# ----------------------------------------------------------------------------------------------
# FCS components (FGSummer, FGGain, FGSwitch, FGKinemat, FGPID, FGFCSFunction)

_LINKED = ("left-aileron", "right-aileron", "elevator", "rudder", "flap", "speedbrake", "spoiler")


def set_prop(P, name, v):
    """Write a property; FGFCS-tied position triads keep rad/deg/mag in sync (FGFCS::SetDxPos)."""
    P[name] = v
    if name.startswith("fcs/"):
        for base in _LINKED:
            if name == f"fcs/{base}-pos-rad":
                P[f"fcs/{base}-pos-deg"] = v * C.radtodeg
                P[f"fcs/mag-{base}-pos-rad"] = jnp.abs(v)
            elif name == f"fcs/{base}-pos-deg":
                rad = v * C.degtorad
                P[f"fcs/{base}-pos-rad"] = rad
                P[f"fcs/mag-{base}-pos-rad"] = jnp.abs(rad)


def _value(P, s):
    try:
        return jnp.asarray(float(s))
    except ValueError:
        return -P[s[1:]] if s.startswith("-") else P[s]


def _prop_name(name):
    if "/" in name:
        return name
    out = []
    for ch in name:
        if ch.isupper():
            out.append(ch.lower())
        elif ch.isspace():
            out.append("-")
        else:
            out.append(ch)
    return "fcs/" + "".join(out)


_CMP = {"!=": "ne", "<": "lt", "<=": "le", "==": "eq", ">": "gt", ">=": "ge", "EQ": "eq", "GE": "ge",
        "GT": "gt", "LE": "le", "LT": "lt", "NE": "ne", "eq": "eq", "ge": "ge", "gt": "gt", "le": "le",
        "lt": "lt", "ne": "ne"}


def _eval_condition(P, cond):
    res = []
    for c in cond["conds"]:
        if c[0] == "sub":
            res.append(_eval_condition(P, c[1]))
            continue
        _, p1, op, v2 = c
        a, b = _value(P, p1), _value(P, v2)
        op = _CMP[op]
        res.append({"lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b, "eq": a == b, "ne": a != b}[op])
    out = res[0]
    for r in res[1:]:
        out = (out & r) if cond["logic"] == "AND" else (out | r)
    return out


def _clip(P, comp, out):
    if "clip" not in comp:
        return out
    lo, hi = _value(P, comp["clip"][0]), _value(P, comp["clip"][1])
    if comp.get("clip_cyclic"):
        raise NotImplementedError("cyclic clip")
    return jnp.where(hi - lo < 0.0, out, jnp.clip(out, lo, hi))


def _equal_roundoff(a, b):
    eps = 2.0 * np.finfo(np.float64).eps
    return jnp.abs(a - b) <= eps * jnp.maximum(jnp.abs(a), jnp.abs(b))


def build_component(comp):
    """Compile one FCS component to f(P, dt) that updates P in place (P is a per-frame dict copy)."""
    t = comp["type"]
    name = _prop_name(comp["name"])
    outs = list(comp["outputs"]) + [name]
    ins = comp["inputs"]

    def emit(P, v):
        for o in outs:
            set_prop(P, o, v)

    if t == "summer":
        def f(P, dt):
            out = jnp.asarray(0.0)
            for i in ins:
                out = out + _value(P, i)
            out = out + comp["bias"]
            emit(P, _clip(P, comp, out))
    elif t == "pure_gain":
        def f(P, dt):
            emit(P, _clip(P, comp, _value(P, comp["gain"]) * _value(P, ins[0])))
    elif t == "scheduled_gain":
        tab = comp["table"]
        assert tab["kind"] == "table1"
        tf = make_table1(tab["x"], tab["y"])
        row = tab["row"]

        def f(P, dt):
            emit(P, _clip(P, comp, _value(P, comp["gain"]) * tf(P[row]) * _value(P, ins[0])))
    elif t == "aerosurface_scale":
        inmin, inmax = comp["domain"]
        outmin, outmax = comp["range"]

        def f(P, dt):
            x = _value(P, ins[0])
            if comp["zero_centered"]:
                y = jnp.where(x == 0.0, 0.0, jnp.where(x > 0.0, (x / inmax) * outmax, (x / inmin) * outmin))
            else:
                y = outmin + ((x - inmin) / (inmax - inmin)) * (outmax - outmin)
            emit(P, _clip(P, comp, y * _value(P, comp["gain"])))
    elif t == "switch":
        tests = comp["tests"]

        def f(P, dt):
            default = jnp.asarray(0.0)
            out = None
            passed = jnp.asarray(False)
            for te in tests:
                if te["default"]:
                    default = _value(P, te["value"])
                    continue
                p = _eval_condition(P, te["cond"]) & ~passed
                v = _value(P, te["value"])
                out = jnp.where(p, v, out if out is not None else default)
                passed = passed | p
            # tests are checked in order; the default (read when reached) applies if none passed
            res = default if out is None else jnp.where(passed, out, default)
            emit(P, _clip(P, comp, res))
    elif t == "kinematic":
        det = list(comp["detents"])
        tim = list(comp["times"])
        n = len(det)

        def f(P, dt):
            x = _value(P, ins[0])
            if not comp["noscale"]:
                x = x * det[-1]
            out = P[outs[0]]
            x = jnp.clip(x, det[0], det[-1])
            dt0 = jnp.asarray(dt)
            det_a = jnp.asarray(det)
            tim_a = jnp.asarray(tim)
            done = jnp.asarray(False)
            for _ in range(n + 1):
                active = (~done) & (dt0 > 0.0) & (~_equal_roundoff(x, out))
                down = x < out
                # first ind >= 1 with det[ind] >= out (moving down) or det[ind] > out (moving up)
                ind = jnp.asarray(n - 1)
                for k in reversed(range(1, n)):
                    hit = jnp.where(down, det[k] >= out, det[k] > out)
                    ind = jnp.where(hit, k, ind)
                T = tim_a[ind]
                instant = T <= 0.0
                rate = (det_a[ind] - det_a[ind - 1]) / jnp.where(instant, 1.0, T)
                this_in = jnp.clip(x, det_a[ind - 1], det_a[ind])
                this_dt = jnp.abs((this_in - out) / rate)
                partial = dt0 < this_dt
                moved = jnp.where(partial, jnp.where(out < x, out + dt0 * rate, out - dt0 * rate), this_in)
                new_out = jnp.where(instant, x, moved)
                new_dt0 = jnp.where(instant, dt0, dt0 - jnp.where(partial, dt0, this_dt))
                out = jnp.where(active, new_out, out)
                dt0 = jnp.where(active, new_dt0, dt0)
                done = done | (active & instant)
            emit(P, _clip(P, comp, out))
    elif t == "pid":
        key = f"_pid/{name}"
        it = comp["int_type"]

        def f(P, dt):
            x = _value(P, ins[0])
            prev, prev2, itot = P[key + "/in_prev"], P[key + "/in_prev2"], P[key + "/itotal"]
            dval = (x - prev) / dt
            test = P[comp["trigger"]] if comp["trigger"] else jnp.asarray(0.0)
            integrate = jnp.abs(test) < 0.000001
            delta = {"rect": x, "trap": 0.5 * (x + prev), "ab2": 1.5 * x - 0.5 * prev,
                     "ab3": (23.0 * x - 16.0 * prev + 5.0 * prev2) / 12.0, "none": jnp.asarray(0.0)}[it]
            delta = jnp.where(integrate, delta, 0.0)
            itot = jnp.where(test < 0.0, 0.0, itot)
            itot = itot + _value(P, comp["ki"]) * dt * delta
            kp, kd = _value(P, comp["kp"]), _value(P, comp["kd"])
            if comp["standard"]:
                out = kp * (x + itot + kd * dval)
            else:
                out = kp * x + itot + kd * dval
            P[key + "/in_prev2"] = jnp.where(test < 0.0, 0.0, prev)
            P[key + "/in_prev"] = x
            P[key + "/itotal"] = itot
            emit(P, _clip(P, comp, out))
    elif t == "fcs_function":
        fn, _ = compile_function(comp["function"])

        def f(P, dt):
            emit(P, _clip(P, comp, fn(P)))
    else:
        raise NotImplementedError(t)
    f.outputs = outs
    f.ctype = t
    f.pid_key = f"_pid/{name}" if t == "pid" else None
    return f


# ----------------------------------------------------------------------------------------------

class Aircraft:
    """JSBSim aircraft as pure JAX functions.

    initial_state(lon_deg, lat_geod_deg, h_sl_ft, psi_deg, u_fps) reproduces HHMARL's AircraftSim.reload
    (reset properties, run_ic, engine init_running, propulsion steady state); step(state, cmd) is one
    JSBSim frame of 0.01 s followed by HHMARL's refill of tank 0.
    """

    def __init__(self, model, jsbsim_root, dt=0.01, refill_lbs=1500.0):
        ac = parse_aircraft(jsbsim_root, model)
        self.model, self.ac, self.dt, self.refill_lbs = model, ac, dt, refill_lbs
        self.atm = Atmosphere()
        self.S, self.span, self.cbar = ac["wingarea"], ac["wingspan"], ac["chord"]
        # mass balance
        I = ac["inertia"]
        if ac["inertia_negated"]:
            self.baseJ = np.array([[I["ixx"], -I["ixy"], I["ixz"]],
                                   [-I["ixy"], I["iyy"], -I["iyz"]],
                                   [I["ixz"], -I["iyz"], I["izz"]]])
        else:
            self.baseJ = np.array([[I["ixx"], I["ixy"], -I["ixz"]],
                                   [I["ixy"], I["iyy"], I["iyz"]],
                                   [-I["ixz"], I["iyz"], I["izz"]]])
        self.empty_w = ac["emptywt"]
        self.base_cg = np.array(ac["cg"])
        self.gr = GroundReactions(jsbsim_root, model, self.empty_w)       # contact points (ground reactions)
        self.pm_w = np.array([p["weight"] for p in ac["pointmasses"]])
        self.pm_loc = np.array([p["loc"] for p in ac["pointmasses"]]).reshape(-1, 3)
        self.tank_loc = np.array([t["loc"] for t in ac["tanks"]])
        self.tank_cap = np.array([t["capacity"] for t in ac["tanks"]])
        self.tank_init = np.array([t["contents"] for t in ac["tanks"]])
        assert all(t["priority"] == 1 for t in ac["tanks"])
        self.aerorp, self.eyepoint = np.array(ac["aerorp"]), np.array(ac["eyepoint"])
        # engine
        e = ac["engine"]
        self.eng = e
        self.feeds = np.array(e["feeds"])
        self.thr_loc = np.array(e["thruster_loc"])
        self.idle_ff = e["milthrust"] ** 0.2 * 107.0
        self.n1_factor = e["maxn1"] - e["idlen1"]
        self.n2_factor = e["maxn2"] - e["idlen2"]
        bpr = e["bypassratio"]
        self.spool = {"n1up": 1.0 * 90.0 / (bpr + 3.0), "n1down": 2.4 * 90.0 / (bpr + 3.0),
                      "n2up": 1.0 * 90.0 / (bpr + 3.0), "n2down": 3.0 * 90.0 / (bpr + 3.0)}
        ef = e["functions"]
        self.f_idle = compile_function(ef["IdleThrust"])[0]
        self.f_mil = compile_function(ef["MilThrust"])[0]
        self.f_aug = compile_function(ef["AugThrust"])[0] if "AugThrust" in ef else None
        if e["augmented"] and e["augmethod"] != 2:
            raise NotImplementedError("only augmethod 2 (throttle > 1) is supported")
        # aerodynamics
        self.aero_pre = [(n, compile_function(t)[0]) for n, t in ac["aero_functions"]]
        self.aero_axes = {k: [(n, compile_function(t)[0]) for n, t in v] for k, v in ac["aero_axes"].items()}
        # FCS
        self.fcs = [build_component(c) for ch in ac["fcs"] for c in ch["components"]]
        self.P0 = self._initial_properties()

    # ------------------------------------------------------------------ properties
    def _initial_properties(self):
        names = set()
        for f in self.fcs:
            names.update(f.outputs)
            if f.pid_key:
                names.update({f.pid_key + "/in_prev", f.pid_key + "/in_prev2", f.pid_key + "/itotal"})
        for base in _LINKED:
            names.update({f"fcs/{base}-pos-rad", f"fcs/{base}-pos-deg", f"fcs/{base}-pos-norm",
                          f"fcs/mag-{base}-pos-rad"})
        names.update({
            "fcs/aileron-cmd-norm", "fcs/elevator-cmd-norm", "fcs/rudder-cmd-norm", "fcs/throttle-cmd-norm",
            "fcs/throttle-pos-norm", "fcs/pitch-trim-cmd-norm", "fcs/roll-trim-cmd-norm", "fcs/yaw-trim-cmd-norm",
            "fcs/speedbrake-cmd-norm", "fcs/flap-cmd-norm", "fcs/spoiler-cmd-norm", "fcs/steer-cmd-norm",
            "gear/gear-cmd-norm", "gear/gear-pos-norm", "gear/unit[0]/WOW", "gear/unit[1]/WOW", "gear/unit[2]/WOW",
            "fcs/fbw-override", "fcs/alpha-norm", "fcs/hook-engage", "fcs/canopy-engage",
            # auxiliary / propagate outputs read by the FCS and the aerodynamics
            "aero/alpha-rad", "aero/alpha-deg", "aero/beta-rad", "aero/beta-deg", "aero/qbar-psf",
            "aero/alphadot-rad_sec", "aero/betadot-rad_sec", "aero/bi2vel", "aero/ci2vel", "aero/h_b-mac-ft",
            "aero/cl-squared", "velocities/mach", "velocities/vc-kts", "velocities/vc-fps", "velocities/ve-kts",
            "velocities/vg-fps", "velocities/vt-fps", "velocities/p-aero-rad_sec", "velocities/q-aero-rad_sec",
            "velocities/r-aero-rad_sec", "accelerations/n-pilot-x-norm", "accelerations/n-pilot-y-norm",
            "accelerations/n-pilot-z-norm", "attitude/pitch-rad", "attitude/roll-rad", "attitude/heading-true-rad",
            "velocities/u-fps", "velocities/v-fps", "velocities/w-fps", "velocities/p-rad_sec",
            "velocities/q-rad_sec", "velocities/r-rad_sec", "velocities/v-north-fps", "velocities/v-east-fps",
            "velocities/v-down-fps", "position/h-sl-ft", "position/lat-geod-deg", "position/long-gc-deg",
            "position/geod-alt-ft", "velocities/eci-velocity-mag-fps", "atmosphere/density-altitude",
            "metrics/Sw-sqft", "metrics/bw-ft", "metrics/cbarw-ft", "propulsion/engine/thrust-lbs",
        })
        for n, _ in self.aero_pre:
            names.add(n)
        for fl in self.aero_axes.values():
            for n, _ in fl:
                names.add(n)
        names.update(self.gr.wow_props)
        P = {n: 0.0 for n in sorted(names)}
        P["gear/gear-pos-norm"] = 1.0        # FGFCS::GearPos default (gear down)
        P["metrics/Sw-sqft"] = self.S
        P["metrics/bw-ft"] = self.span
        P["metrics/cbarw-ft"] = self.cbar
        return P

    # ------------------------------------------------------------------ mass balance
    def _s2b(self, r_in, cg):
        """FGMassBalance::StructuralToBody (inches -> body ft relative to the CG)."""
        return C.inchtoft * jnp.stack([cg[0] - r_in[0], r_in[1] - cg[1], cg[2] - r_in[2]])

    def _pm_inertia(self, mass_sl, r_in, cg):
        v = self._s2b(r_in, cg)
        sv = mass_sl * v
        xx, yy, zz = sv[0] * v[0], sv[1] * v[1], sv[2] * v[2]
        xy, xz, yz = -sv[0] * v[1], -sv[0] * v[2], -sv[1] * v[2]
        return jnp.array([[yy + zz, xy, xz], [xy, xx + zz, yz], [xz, yz, xx + yy]])

    def mass_balance(self, tanks, cg_prev):
        tw = jnp.sum(tanks)
        weight = self.empty_w + tw + float(np.sum(self.pm_w))
        mass = C.lbtoslug * weight
        moment = self.empty_w * jnp.asarray(self.base_cg)
        for w, loc in zip(self.pm_w, self.pm_loc):
            moment = moment + w * jnp.asarray(loc)
        tank_moment = jnp.zeros(3)
        for i in range(len(self.tank_loc)):
            tank_moment = tank_moment + jnp.asarray(self.tank_loc[i]) * tanks[i]
        cg = (moment + tank_moment) / weight
        J = jnp.asarray(self.baseJ) + self._pm_inertia(C.lbtoslug * self.empty_w, self.base_cg, cg)
        for w, loc in zip(self.pm_w, self.pm_loc):
            J = J + self._pm_inertia(C.lbtoslug * w, loc, cg)
        for i in range(len(self.tank_loc)):        # FGPropulsion::CalculateTankInertias (previous CG)
            J = J + self._pm_inertia(C.lbtoslug * tanks[i], self.tank_loc[i], cg_prev)
        Ixx, Iyy, Izz = J[0, 0], J[1, 1], J[2, 2]
        Ixy, Ixz, Iyz = -J[0, 1], -J[0, 2], -J[1, 2]
        k1 = Iyy * Izz - Iyz * Iyz
        k2 = Iyz * Ixz + Ixy * Izz
        k3 = Ixy * Iyz + Iyy * Ixz
        denom = 1.0 / (Ixx * k1 - Ixy * k2 - Ixz * k3)
        k1, k2, k3 = k1 * denom, k2 * denom, k3 * denom
        k4 = (Izz * Ixx - Ixz * Ixz) * denom
        k5 = (Ixy * Ixz + Iyz * Ixx) * denom
        k6 = (Ixx * Iyy - Ixy * Ixy) * denom
        Jinv = jnp.array([[k1, k2, k3], [k2, k4, k5], [k3, k5, k6]])
        return {"weight": weight, "mass": mass, "cg": cg, "J": J, "Jinv": Jinv}

    # ------------------------------------------------------------------ engine (FGTurbine)
    def _seek(self, v, target, accel, decel, dt):
        down = v - dt * decel
        up = v + dt * accel
        return jnp.where(v > target, jnp.maximum(down, target), jnp.where(v < target, jnp.minimum(up, target), v))

    def engine(self, es, throttle_pos, P, atm, dt):
        """FGTurbine::Calculate for a running engine; dt == 0 -> Trim()."""
        e = self.eng
        tp = throttle_pos
        aug_cmd = jnp.where(tp > 1.0, tp - 1.0, 0.0)
        tp = jnp.where(tp > 1.0, 1.0, tp)
        idle = e["milthrust"] * self.f_idle(P)
        mil = (e["milthrust"] - idle) * self.f_mil(P)
        aug_thr = e["maxthrust"] * self.f_aug(P) if self.f_aug is not None else None
        bleed = e["bleed"]
        if dt == 0.0:   # tpTrim
            n2norm_t = tp
            thrust = (idle + mil * n2norm_t * n2norm_t) * (1.0 - bleed)
            if e["augmethod"] == 2:
                thrust = jnp.where(aug_cmd > 0.0, thrust + (aug_thr - thrust) * jnp.minimum(aug_cmd, 1.0), thrust)
            return es, thrust
        n2, n1, n2norm_old, ff, aug = es["n2"], es["n1"], es["n2norm"], es["ff"], es["aug"]

        def spool(delay):
            n = jnp.minimum(1.0, n2norm_old + 0.1)
            return delay / (1.0 + 3.0 * (1.0 - n) ** 3 + (1.0 - atm["rho_ratio"]))
        n2 = self._seek(n2, e["idlen2"] + tp * self.n2_factor, spool(self.spool["n2up"]), spool(self.spool["n2down"]), dt)
        n1 = self._seek(n1, e["idlen1"] + tp * self.n1_factor, spool(self.spool["n1up"]), spool(self.spool["n1down"]), dt)
        n2norm = (n2 - e["idlen2"]) / self.n2_factor
        thrust = idle + mil * n2norm * n2norm
        tsfc = e["tsfc"] * jnp.sqrt(atm["T"] / 389.7) * (0.84 + (1.0 - n2norm) * (1.0 - n2norm))
        not_aug = aug < 0.5
        ff_dry = self._seek(ff, thrust * tsfc, 1000.0, 10000.0, dt)
        ff_dry = jnp.where(ff_dry < self.idle_ff, self.idle_ff, ff_dry)
        ff = jnp.where(not_aug, ff_dry, ff)
        thrust = jnp.where(not_aug, thrust * (1.0 - bleed), thrust)
        if e["augmethod"] == 2:
            on = aug_cmd > 0.0
            thr_aug = thrust + (aug_thr - thrust) * jnp.minimum(aug_cmd, 1.0)
            ff_aug = self._seek(ff, thr_aug * e["atsfc"], 5000.0, 10000.0, dt)
            thrust = jnp.where(on, thr_aug, thrust)
            ff = jnp.where(on, ff_aug, ff)
            aug = jnp.where(on, 1.0, 0.0)
        return {"n1": n1, "n2": n2, "n2norm": n2norm, "ff": ff, "aug": aug}, thrust

    # ------------------------------------------------------------------ one frame
    def frame(self, s, dt, fcs_dt=FCS_DT, ground=True):
        """FGFDMExec::Run. `dt` is the integration step (0 during RunIC), `fcs_dt` the FCS channel dt.
        ground=False skips the ground reactions (exact while every contact point is above the ground, e.g. for an
        aircraft that is crashed at a minimum altitude far above it)."""
        P = dict(s["P"])
        t = s["t"] + dt
        # ---- Propagate
        q_i, w_i, r_i, v_i = s["q_i"], s["w_i"], s["r_i"], s["v_i"]
        hist_v, hist_a = s["hist_v"], s["hist_a"]
        if dt > 0.0:
            q_i = quat_normalize(q_i + dt * s["qdot"])
            w_i = w_i + dt * s["pqridot"]
            r_i = r_i + (1.0 / 12.0) * dt * (23.0 * v_i - 16.0 * hist_v[0] + 5.0 * hist_v[1])
            hist_v = jnp.stack([v_i, hist_v[0]])
            a_new = s["uvwidot"]
            v_i = v_i + dt * (1.5 * a_new - 0.5 * hist_a)
            hist_a = a_new
        epa = s["epa"] + C.OMEGA_EARTH * dt
        ce, se = jnp.cos(epa), jnp.sin(epa)
        Ti2ec = jnp.array([[ce, se, 0.0], [-se, ce, 0.0], [0.0, 0.0, 1.0]])
        Tec2i = Ti2ec.T
        r_ec = Ti2ec @ r_i
        loc = location(r_ec)
        Tec2l = loc["Tec2l"]
        Ti2l = Tec2l @ Ti2ec
        Tl2i = Ti2l.T
        Ti2b = quat_T(q_i)
        Tb2i = Ti2b.T
        Tl2b = Ti2b @ Tl2i
        Tb2l = Tl2b.T
        Tec2b = Ti2b @ Tec2i
        omega = jnp.asarray(OMEGA)
        uvw = Ti2b @ (v_i - jnp.cross(omega, r_i))
        pqr = w_i - Ti2b @ omega
        qdot = quat_qdot(q_i, w_i)
        q_loc = quat_from_mat(Tl2b)
        _, (phi, tht, psi), (sphi, stht, spsi), (cphi, ctht, cpsi) = quat_euler_trig(q_loc)
        vel = Tb2l @ uvw
        h_sl = loc["radius"] - loc["sea_level_radius"]
        P["attitude/roll-rad"], P["attitude/pitch-rad"], P["attitude/heading-true-rad"] = phi, tht, psi
        P["velocities/u-fps"], P["velocities/v-fps"], P["velocities/w-fps"] = uvw[0], uvw[1], uvw[2]
        P["velocities/p-rad_sec"], P["velocities/q-rad_sec"], P["velocities/r-rad_sec"] = pqr[0], pqr[1], pqr[2]
        P["velocities/v-north-fps"], P["velocities/v-east-fps"], P["velocities/v-down-fps"] = vel[0], vel[1], vel[2]
        P["position/h-sl-ft"] = h_sl
        P["position/lat-geod-deg"] = loc["geod_lat"] * C.radtodeg
        P["position/long-gc-deg"] = loc["lon"] * C.radtodeg
        P["position/geod-alt-ft"] = loc["geod_alt"]
        P["velocities/eci-velocity-mag-fps"] = jnp.sqrt(jnp.sum(v_i * v_i))
        # ---- Inertial, Atmosphere
        grav = gravity_j2(r_ec, loc)
        atm = self.atm(h_sl)
        P["atmosphere/density-altitude"] = atm["density_alt"]
        # ---- Systems (FCS)
        P["fcs/throttle-pos-norm"] = P["fcs/throttle-cmd-norm"]
        for comp in self.fcs:
            comp(P, fcs_dt)
        # ---- MassBalance
        tanks = s["tanks"]
        mb = self.mass_balance(tanks, s["cg_prev"])
        cg = mb["cg"]
        # ---- Auxiliary
        u, v, w = uvw[0], uvw[1], uvw[2]
        udot = s["uvwdot"]
        u2, v2, w2 = u * u, v * v, w * w
        mUW = u2 + w2
        Vt2 = mUW + v2
        Vt = jnp.sqrt(Vt2)
        ok = Vt > 0.001
        ok2 = ok & (mUW >= 1E-6)
        sq_uw = jnp.sqrt(mUW)
        beta = jnp.where(ok, jnp.arctan2(v, sq_uw), 0.0)
        alpha = jnp.where(ok2, jnp.arctan2(w, u), 0.0)
        Vt_s = jnp.where(ok, Vt, 1.0)
        mUW_s = jnp.where(ok2, mUW, 1.0)
        Vtdot = (u * udot[0] + v * udot[1] + w * udot[2]) / Vt_s
        adot = jnp.where(ok2, (u * udot[2] - w * udot[0]) / mUW_s, 0.0)
        bdot = jnp.where(ok2, (udot[1] * Vt_s - v * Vtdot) / (Vt_s * jnp.sqrt(mUW_s)), 0.0)
        qbar = 0.5 * atm["rho"] * Vt2
        mach = Vt / atm["a"]
        vg = jnp.sqrt(vel[0] * vel[0] + vel[1] * vel[1])
        vcas = jnp.where(jnp.abs(mach) > 0.0, vcal_from_mach(mach, atm["P"]), 0.0)
        veas = jnp.where(jnp.abs(mach) > 0.0, jnp.sqrt(2.0 * qbar / C.StdDaySLdensity), 0.0)
        to_eye = self._s2b(self.eyepoint, cg)
        w_dot_i = s["pqridot"]
        acc_pilot = s["body_accel"] + jnp.cross(w_dot_i, to_eye) + jnp.cross(w_i, jnp.cross(w_i, to_eye))
        n_pilot = acc_pilot / C.StandardGravity
        rp_body = self._s2b(self.aerorp, cg)
        vmac = Tb2l @ rp_body
        h_b_mac = (loc["geod_alt"] - vmac[2]) / self.span
        P["aero/alpha-rad"], P["aero/alpha-deg"] = alpha, alpha * C.radtodeg
        P["aero/beta-rad"], P["aero/beta-deg"] = beta, beta * C.radtodeg
        P["aero/alphadot-rad_sec"], P["aero/betadot-rad_sec"] = adot, bdot
        P["aero/qbar-psf"] = qbar
        P["velocities/mach"], P["velocities/vt-fps"] = mach, Vt
        P["velocities/vc-fps"], P["velocities/vc-kts"] = vcas, vcas * C.fpstokts
        P["velocities/ve-kts"] = veas * C.fpstokts
        P["velocities/vg-fps"] = vg
        P["velocities/p-aero-rad_sec"], P["velocities/q-aero-rad_sec"], P["velocities/r-aero-rad_sec"] = pqr[0], pqr[1], pqr[2]
        P["accelerations/n-pilot-x-norm"] = n_pilot[0]
        P["accelerations/n-pilot-y-norm"] = n_pilot[1]
        P["accelerations/n-pilot-z-norm"] = n_pilot[2]
        P["aero/h_b-mac-ft"] = h_b_mac
        ca, sa, cb, sb = jnp.cos(alpha), jnp.sin(alpha), jnp.cos(beta), jnp.sin(beta)
        Tw2b = jnp.array([[ca * cb, -ca * sb, -sa], [sb, cb, 0.0], [sa * cb, -sa * sb, ca]])
        Tb2w = Tw2b.T
        # ---- Propulsion
        es = {k: s["eng"][k] for k in ("n1", "n2", "n2norm", "ff", "aug")}
        es, thrust = self.engine(es, P["fcs/throttle-pos-norm"], P, atm, dt)
        F_prop = jnp.stack([thrust, 0.0, 0.0])
        M_prop = jnp.cross(self._s2b(self.thr_loc, cg), F_prop)
        if dt > 0.0:
            burn = es["ff"] / 3600.0 * dt
            has = jnp.zeros(len(self.tank_cap), dtype=bool)
            for i in self.feeds:
                has = has.at[i].set(tanks[i] > 0.0)
            nfuel = jnp.sum(has)
            per = burn / jnp.maximum(nfuel, 1)
            drained = jnp.where(tanks - per >= 0.0, tanks - per, 0.0)
            tanks = jnp.where(has, drained, tanks)
        P["propulsion/engine/thrust-lbs"] = thrust
        # ---- Aerodynamics
        clsq = jnp.where(qbar > 1.0, (s["fw_lift"] / (self.S * qbar)) ** 2, P["aero/cl-squared"])
        P["aero/cl-squared"] = clsq
        twovel = 2.0 * Vt
        P["aero/bi2vel"] = jnp.where(twovel != 0.0, self.span / jnp.where(twovel != 0.0, twovel, 1.0), P["aero/bi2vel"])
        P["aero/ci2vel"] = jnp.where(twovel != 0.0, self.cbar / jnp.where(twovel != 0.0, twovel, 1.0), P["aero/ci2vel"])
        for name, fn in self.aero_pre:
            P[name] = fn(P)
        Fn = []
        for ax in ("DRAG", "SIDE", "LIFT"):
            tot = jnp.asarray(0.0)
            for name, fn in self.aero_axes.get(ax, []):
                val = fn(P)
                P[name] = val
                tot = tot + val
            Fn.append(tot)
        Mn = []
        for ax in ("ROLL", "PITCH", "YAW"):
            tot = jnp.asarray(0.0)
            for name, fn in self.aero_axes.get(ax, []):
                val = fn(P)
                P[name] = val
                tot = tot + val
            Mn.append(tot)
        F_aero = Tw2b @ jnp.stack([-Fn[0], Fn[1], -Fn[2]])
        M_aero = jnp.stack(Mn) + jnp.cross(rp_body, F_aero)
        fw = Tb2w @ F_aero
        fw_lift = -fw[2]
        # ---- GroundReactions (contact points below the ground; the FCS reads the gear WOW of this frame next frame)
        F = F_aero + F_prop
        M = M_aero + M_prop
        if ground:
            Fg, Mg, wow, mult, slip = self.gr.forces(s["gr"], location, cg, r_ec, Tb2l, Tec2l, Tec2b, pqr, uvw, dt,
                                                     P["gear/gear-pos-norm"])
            for i, name in enumerate(self.gr.wow_props):
                P[name] = jnp.where(wow[i], 1.0, 0.0).astype(jnp.float64)
            contact = jnp.any(wow)
            F = jnp.where(contact, F + Fg, F)          # in the air: the sum without ground forces
            M = jnp.where(contact, M + Mg, M)
        # ---- Aircraft + Accelerations
        J, Jinv = mb["J"], mb["Jinv"]
        pqridot = Jinv @ (M - jnp.cross(w_i, J @ w_i))
        body_accel = F / mb["mass"]
        w_earth_b = Ti2b @ omega
        uvwdot = body_accel - jnp.cross(pqr + 2.0 * w_earth_b, uvw)
        uvwdot = uvwdot - Ti2b @ jnp.cross(omega, jnp.cross(omega, r_i))
        uvwdot = uvwdot + Tec2b @ grav
        uvwidot = Tb2i @ body_accel + Tec2i @ grav
        gr = s["gr"]
        if ground:  # friction of the contacts (FGAccelerations::CalculateFrictionForces; none without a contact)
            pqrdot = pqridot + jnp.cross(w_i, w_earth_b)                   # vPQRdot
            acc_f, wdot_f, lm_val = self.gr.friction(mult, mb["mass"], Jinv, uvwdot, pqrdot, uvw, pqr, dt)
            fric = jnp.any(mult["active"])
            body_accel = jnp.where(fric, body_accel + acc_f, body_accel)
            uvwdot = jnp.where(fric, uvwdot + acc_f, uvwdot)
            uvwidot = jnp.where(fric, uvwidot + Tb2i @ acc_f, uvwidot)
            pqridot = jnp.where(fric, pqridot + wdot_f, pqridot)
            gr = {"lm": self.gr.new_multipliers(s["gr"], mult, lm_val), "slip": slip}
        return {"t": t, "epa": epa, "q_i": q_i, "w_i": w_i, "r_i": r_i, "v_i": v_i, "qdot": qdot,
                "hist_v": hist_v, "hist_a": hist_a,
                "pqridot": pqridot, "uvwidot": uvwidot, "uvwdot": uvwdot, "body_accel": body_accel,
                "P": P, "eng": es, "tanks": tanks, "cg_prev": cg, "fw_lift": fw_lift, "gr": gr}

    # ------------------------------------------------------------------ reset
    def initial_state(self, lon_deg, lat_geod_deg, h_sl_ft, psi_deg, u_fps):
        """HHMARL AircraftSim.reload(): reset properties, IC, run_ic (2 frames with dt = 0),
        engine init_running and propulsion steady state (at throttle 0)."""
        r_ec = ic_position(lon_deg, lat_geod_deg, h_sl_ft)
        epa = jnp.asarray(0.0)
        r_i = r_ec        # epa = 0: ECI == ECEF
        loc = location(r_ec)
        Ti2l = loc["Tec2l"]
        q_loc = quat_from_euler(0.0, 0.0, jnp.radians(jnp.asarray(psi_deg, dtype=jnp.float64)))
        q_i = quat_mul(quat_from_mat(Ti2l), q_loc)
        Tl2b_ic = quat_T(q_loc)
        uvw_ned = Tl2b_ic.T @ jnp.stack([jnp.asarray(u_fps, dtype=jnp.float64), 0.0, 0.0])  # IC vUVW_NED
        Ti2b = quat_T(q_i)
        uvw = Tl2b_ic @ uvw_ned                                       # FGInitialCondition::GetUVWFpsIC
        omega = jnp.asarray(OMEGA)
        w_i = jnp.zeros(3) + Ti2b @ omega
        v_i = Ti2b.T @ uvw + jnp.cross(omega, r_i)
        qdot = quat_qdot(q_i, w_i)
        tanks = jnp.asarray(self.tank_init, dtype=jnp.float64).at[0].set(self.refill_lbs)
        P = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in self.P0.items()}
        z3 = jnp.zeros(3)
        s = {"t": jnp.asarray(0.0), "epa": epa, "q_i": q_i, "w_i": w_i, "r_i": r_i, "v_i": v_i, "qdot": qdot,
             "hist_v": jnp.stack([v_i, v_i]), "hist_a": z3,
             "pqridot": z3, "uvwidot": z3, "uvwdot": z3, "body_accel": z3,
             "P": P, "eng": {"n1": jnp.asarray(0.0), "n2": jnp.asarray(0.0), "n2norm": jnp.asarray(0.0),
                             "ff": jnp.asarray(0.0), "aug": jnp.asarray(0.0)},
             "tanks": tanks, "cg_prev": jnp.zeros(3), "fw_lift": jnp.asarray(0.0), "gr": self.gr.initial_state()}
        # (the IC frames run without ground reactions: every env spawns thousands of feet up)
        s1 = self.frame(s, 0.0, ground=False)   # FGFDMExec::Initialize -> Run()
        s2 = self.frame(s1, 0.0, ground=False)  # RunIC -> Run()
        # Propagate::InitializeDerivatives: histories hold the inputs loaded at the 2nd RunIC frame
        s2["hist_a"] = s1["uvwidot"]
        s2["hist_v"] = jnp.stack([s2["v_i"], s2["v_i"]])
        # FGTurbine::InitRunning + FGPropulsion::GetSteadyState at the throttle of the last frame (0)
        e = self.eng
        tp = s2["P"]["fcs/throttle-pos-norm"]
        P2 = dict(s2["P"])
        atm = self.atm(P2["position/h-sl-ft"])
        idle = e["milthrust"] * self.f_idle(P2)
        T = atm["T"]
        thrust_idle = idle           # N2norm = 0 at idle; no bleed inside Run() before the FF seek
        tsfc0 = e["tsfc"] * jnp.sqrt(T / 389.7) * (0.84 + 1.0)
        ff = jnp.maximum(thrust_idle * tsfc0, self.idle_ff)
        s2["eng"] = {"n1": jnp.asarray(e["idlen1"]) + tp * self.n1_factor,
                     "n2": jnp.asarray(e["idlen2"]) + tp * self.n2_factor,
                     "n2norm": jnp.asarray(0.0) + tp, "ff": ff, "aug": jnp.asarray(0.0)}
        return s2

    def set_controls(self, s, aileron, elevator, rudder, throttle):
        """HHMARL set_property_values: commands clipped to the catalog bounds."""
        P = dict(s["P"])
        P["fcs/aileron-cmd-norm"] = jnp.clip(aileron, -1.0, 1.0)
        P["fcs/elevator-cmd-norm"] = jnp.clip(elevator, -1.0, 1.0)
        P["fcs/rudder-cmd-norm"] = jnp.clip(rudder, -1.0, 1.0)
        P["fcs/throttle-cmd-norm"] = jnp.clip(throttle, 0.0, 0.9)
        out = dict(s)
        out["P"] = P
        return out

    def step(self, s, ground=True):
        """One physics step (JSBSim Run at dt) followed by HHMARL's unlimited-fuel refill of tank 0.
        ground=False: without the ground reactions (see frame)."""
        s = self.frame(s, self.dt, ground=ground)
        s["tanks"] = s["tanks"].at[0].set(self.refill_lbs)
        return s

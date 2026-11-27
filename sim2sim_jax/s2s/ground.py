"""JSBSim 1.3.0 ground reactions in JAX: FGGroundReactions + FGLGear + the friction part of FGAccelerations.

HHMARL's low-level env does not end the opponent's flight at low altitude, so an opponent can fly into the ground.
JSBSim then pushes it back through the contact points of its model (the gear stays down in HHMARL) and the
aircraft bounces on, alive; without this the JAX aircraft would fall through the Earth. In the air every contact
point is above the ground: no force, no friction, and the frame is bit-identical to one without this module.

Covers what the F-16 and A-4 models use (anything else raises when the model is parsed): BOGEY and STRUCTURE
contacts with linear spring and damping (rebound damping = compression damping unless given), no <orientation>, no
<strut_force>, no CORNERING_COEFF table, no castering; steering and brake commands are 0 (HHMARL never sets them);
the default ground of FGDefaultGroundCallback (WGS84 ellipsoid at sea level, terrain at rest) with the defaults of
FGSurface (no bumps, static and rolling friction factors 1, solid, no force limit).
Friction (FGAccelerations::CalculateFrictionForces): Lagrange multipliers solved by projected Gauss-Seidel (at most
50 sweeps, stop when the sum of changes < 1e-5), warm-started from the previous frame's values as in FGLGear.
"""
import os
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
import numpy as np

from . import consts as C

STIFFNESS, SHAPE, CURVATURE = 0.06, 2.8, 1.03          # FGLGear's Pacejka terms (Peak = static friction)


def _value(el, tag, units=(None, "")):
    e = el.find(tag)
    if e is None:
        return None
    if e.get("unit") not in units:
        raise NotImplementedError(f"contact <{tag}> unit {e.get('unit')!r}")
    return float(e.text.strip())


def parse_contacts(jsbsim_root, model, empty_weight):
    """<ground_reactions> contacts of a JSBSim model with FGLGear's defaults, as numpy arrays (contact order)."""
    root = ET.parse(os.path.join(jsbsim_root, "aircraft", model, f"{model}.xml")).getroot()
    out = {k: [] for k in ("loc", "bogey", "k", "b", "b_reb", "mu_s", "mu_d", "mu_r")}
    for c in root.find("ground_reactions").findall("contact"):
        bogey = c.get("type") == "BOGEY"          # unknown types are STRUCTURE, as in FGLGear
        for tag in ("strut_force", "table", "castered"):
            if c.find(tag) is not None:
                raise NotImplementedError(f"contact <{tag}>")
        if bogey and c.find("orientation") is not None:
            raise NotImplementedError("contact <orientation>")
        for tag in ("damping_coeff", "damping_coeff_rebound"):
            if c.find(tag) is not None and c.find(tag).get("type") == "SQUARE":
                raise NotImplementedError("square-law damping")
        k = b = b_reb = mu_s = mu_d = mu_r = 0.0
        if not bogey:                              # structural defaults
            k = b = empty_weight
            b_reb = 10.0 * k
            mu_s = mu_d = 1.0
        v = _value(c, "spring_coeff", (None, "", "LBS/FT"))
        k = k if v is None else v
        v = _value(c, "damping_coeff", (None, "", "LBS/FT/SEC"))
        b = b if v is None else v
        v = _value(c, "damping_coeff_rebound", (None, "", "LBS/FT/SEC"))
        b_reb = b if v is None else v              # FGLGear: no rebound coefficient -> the compression one
        v = _value(c, "dynamic_friction")
        mu_d = mu_d if v is None else v
        v = _value(c, "static_friction")
        mu_s = mu_s if v is None else v
        v = _value(c, "rolling_friction")
        mu_r = mu_r if v is None else v
        steer = _value(c, "max_steer", (None, "", "DEG"))
        if steer is not None and steer == 360.0:
            raise NotImplementedError("castered contact")
        loc = c.find("location")
        to_in = {"IN": 1.0, "FT": 12.0, "M": 12.0 / 0.3048}[(loc.get("unit") or "IN").upper()]
        out["loc"].append([float(loc.find(a).text.strip()) * to_in for a in ("x", "y", "z")])
        out["bogey"].append(bogey)
        for key, val in (("k", k), ("b", b), ("b_reb", b_reb), ("mu_s", mu_s), ("mu_d", mu_d), ("mu_r", mu_r)):
            out[key].append(val)
    return {k: np.asarray(v, dtype=bool if k == "bogey" else np.float64) for k, v in out.items()}


def _normalize(v):
    """FGColumnVector3::Normalize: multiply by 1/|v| unless |v| == 0."""
    mag = jnp.sqrt(jnp.sum(v * v, axis=-1, keepdims=True))
    return jnp.where(mag != 0.0, v * (1.0 / jnp.where(mag != 0.0, mag, 1.0)), v)


def _constrain(lo, x, hi):
    """FGJSBBase::Constrain."""
    return jnp.where(x < lo, lo, jnp.where(x > hi, hi, x))


class GroundReactions:
    def __init__(self, jsbsim_root, model, empty_weight):
        c = parse_contacts(jsbsim_root, model, empty_weight)
        self.n = len(c["bogey"])
        self.loc = c["loc"]
        self.bogey = c["bogey"]
        self.k, self.b, self.b_reb = c["k"], c["b"], c["b_reb"]
        self.mu_s, self.mu_d, self.mu_r = c["mu_s"], c["mu_d"], c["mu_r"]
        # JSBSim's WOW properties: gear/unit[i]/WOW for BOGEY contacts (the F-16 FCS reads units 1 and 2),
        # contact/unit[i]/WOW for STRUCTURE ones (i = index among all contacts)
        self.wow_props = [f"{'gear' if self.bogey[i] else 'contact'}/unit[{i}]/WOW" for i in range(self.n)]

    def initial_state(self):
        """Per contact: the multipliers' values (roll, side, dynamic) and the wheel slip (deg)."""
        return {"lm": jnp.zeros((self.n, 3)), "slip": jnp.zeros(self.n)}

    # ------------------------------------------------------------------ FGGroundReactions::Run
    def forces(self, gs, location, cg, r_ec, Tb2l, Tec2l, Tec2b, pqr, uvw, dt, gear_pos):
        """Normal forces / moments of all contacts (body frame, lbs / ft-lbs), the WOW flags, the friction multipliers
        (two slots per contact in registration order: roll or dynamic, then side) and the new slip.
        location: fdm.location (FGLocation for an ECEF position); cg in structural inches; dt = 0 during RunIC;
        gear_pos: gear/gear-pos-norm of this frame's FCS. The gear of both models is retractable and only acts when
        down (> 0.99); HHMARL commands it up at reset, so in its flights only the STRUCTURE contacts touch the ground."""
        n = self.n
        loc_in = jnp.asarray(self.loc)
        bogey = jnp.asarray(self.bogey)
        down = ~bogey | (gear_pos > 0.99)                # FGLGear: retractable gear up -> the contact is skipped
        # contact point relative to the CG (Ts2b), its location and the ground below it (FGDefaultGroundCallback)
        d_in = loc_in - cg[None, :]
        whl_body = jnp.stack([-C.inchtoft * d_in[:, 0], C.inchtoft * d_in[:, 1], -C.inchtoft * d_in[:, 2]], 1)
        local = whl_body @ Tb2l.T
        gear_ec = r_ec[None, :] + local @ Tec2l          # FGLocation::LocalToLocation: Tl2ec * lvec + location
        g = jax.vmap(location)(gear_ec)
        height = g["geod_alt"]
        cos_lat = jnp.cos(g["geod_lat"])
        normal = jnp.stack([cos_lat * jnp.cos(g["lon"]), cos_lat * jnp.sin(g["lon"]), jnp.sin(g["geod_lat"])], 1)
        wow = down & (height < 0.0)
        n_body = normal @ Tec2b.T                        # vGroundNormal
        normal_z = (normal @ Tec2l.T)[:, 2]
        proj = -n_body[:, 2]                             # LGearProj (gear axis = body z)
        cl_bogey = jnp.where(proj > 0.0, height * normal_z / jnp.where(proj > 0.0, proj, 1.0), 0.0)
        cl_struct = height * normal_z / jnp.sum(normal * normal, axis=1)
        cl = jnp.where(bogey, cl_bogey, cl_struct)
        displ = jnp.where(bogey[:, None], jnp.stack([jnp.zeros(n), jnp.zeros(n), -cl], 1), cl[:, None] * n_body)
        contact = whl_body + displ                       # vWhlContactVec
        inv = 1.0 / C.inchtoft
        acting = loc_in + jnp.stack([-inv * displ[:, 0], inv * displ[:, 1], -inv * displ[:, 2]], 1)
        vel = jnp.cross(pqr[None, :], contact) + uvw[None, :]          # vBodyWhlVel (terrain at rest)
        # ground frame (FGLGear::ComputeGroundFrame, steering angle 0): roll, side, normal
        roll0 = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0]), (n, 3))
        side = _normalize(jnp.cross(n_body, roll0))
        roll = _normalize(roll0 - jnp.sum(roll0 * n_body, axis=1, keepdims=True) * n_body)
        gvel = jnp.stack([jnp.sum(roll * vel, 1), jnp.sum(side * vel, 1), jnp.sum(n_body * vel, 1)], 1)
        # compression speed (limited to what the current step allows) and strut force
        if dt > 0.0:
            cs = -gvel[:, 2]
            cs = jnp.where(bogey, cs / proj, cs)          # IEEE division as in C++ (proj = 0 -> inf / nan)
            cs_max = cl / dt
            cs = jnp.where(jnp.abs(cs) > cs_max, jnp.where(cs >= 0.0, 1.0, -1.0) * cs_max, cs)
        else:
            cs = jnp.zeros(n)
        spring = -cl * jnp.asarray(self.k)
        damp = jnp.where(cs >= 0.0, -cs * jnp.asarray(self.b), -cs * jnp.asarray(self.b_reb))
        strut = jnp.minimum(spring + damp, 0.0)
        fz = jnp.where(bogey, strut / n_body[:, 2], -strut)
        fz = jnp.where(wow, fz, 0.0)
        fb = roll * 0.0 + side * 0.0 + n_body * fz[:, None]          # mT * (0, 0, Fz)
        arm = C.inchtoft * jnp.stack([cg[0] - acting[:, 0], acting[:, 1] - cg[1], cg[2] - acting[:, 2]], 1)
        mom = jnp.cross(arm, fb)
        F = jnp.zeros(3)
        M = jnp.zeros(3)
        for i in range(n):                                            # vForces += ..., in contact order
            F = F + jnp.where(wow[i], fb[i], 0.0)
            M = M + jnp.where(wow[i], mom[i], 0.0)
        # friction coefficients and the Lagrange multipliers (FGLGear::ComputeJacobian)
        hmag = jnp.sqrt(gvel[:, 0] * gvel[:, 0] + gvel[:, 1] * gvel[:, 1])
        slip = jnp.where(wow & bogey, jnp.where(hmag > 1e-3, -jnp.arctan2(gvel[:, 1], jnp.abs(gvel[:, 0])) * C.radtodeg,
                                                gs["slip"]), jnp.where(down, 0.0, gs["slip"]))
        ss = STIFFNESS * slip
        f_side = jnp.asarray(self.mu_s) * jnp.sin(SHAPE * jnp.arctan(ss - CURVATURE * (ss - jnp.arctan(ss))))
        moving = (~bogey) & (hmag > 1e-3)                             # STRUCTURE sliding: dynamic friction
        vdir = _normalize(jnp.stack([gvel[:, 0], gvel[:, 1], jnp.zeros(n)], 1))
        u_dyn = roll * vdir[:, 0:1] + side * vdir[:, 1:2] + n_body * vdir[:, 2:3]
        max_roll = jnp.where(bogey, jnp.abs(jnp.asarray(self.mu_r) * fz), jnp.abs(jnp.asarray(self.mu_s) * fz))
        max_side = jnp.where(bogey, jnp.abs(f_side * fz), jnp.abs(jnp.asarray(self.mu_s) * fz))
        lm = gs["lm"]
        u0 = jnp.where(moving[:, None], u_dyn, roll)
        lo0 = jnp.where(moving, -jnp.abs(jnp.asarray(self.mu_d) * fz), -max_roll)
        hi0 = jnp.where(moving, 0.0, max_roll)
        v0 = jnp.where(moving, _constrain(lo0, lm[:, 2], hi0), _constrain(lo0, lm[:, 0], hi0))
        v1 = _constrain(-max_side, lm[:, 1], max_side)
        act0 = wow
        act1 = wow & ~moving
        z3 = jnp.zeros((n, 3))
        mult = {"U": jnp.stack([jnp.where(act0[:, None], u0, z3), jnp.where(act1[:, None], side, z3)], 1).reshape(2 * n, 3),
                "r": jnp.stack([jnp.where(act0[:, None], contact, z3), jnp.where(act1[:, None], contact, z3)], 1).reshape(2 * n, 3),
                "lo": jnp.stack([jnp.where(act0, lo0, 0.0), jnp.where(act1, -max_side, 0.0)], 1).reshape(2 * n),
                "hi": jnp.stack([jnp.where(act0, hi0, 0.0), jnp.where(act1, max_side, 0.0)], 1).reshape(2 * n),
                "val": jnp.stack([jnp.where(act0, v0, 0.0), jnp.where(act1, v1, 0.0)], 1).reshape(2 * n),
                "active": jnp.stack([act0, act1], 1).reshape(2 * n), "moving": moving, "wow": wow, "down": down}
        return F, M, wow, mult, slip

    # ------------------------------------------------------------------ FGAccelerations::CalculateFrictionForces
    def friction(self, mult, mass, Jinv, uvwdot, pqrdot, uvw, pqr, dt):
        """Friction forces of the contacts through the Lagrange multipliers: returns the body acceleration and the
        angular acceleration to add, and the solved multiplier values (2 per contact)."""
        U, r, lo, hi, val, act = mult["U"], mult["r"], mult["lo"], mult["hi"], mult["val"], mult["active"]
        m = U.shape[0]
        v1 = U * (1.0 / mass)
        v2 = jnp.cross(r, U) @ Jinv.T                                   # Jinv * (r x U)
        # a[i, j] = U_j . (v1_i + v2_i x r_j) for j >= i, mirrored below the diagonal
        full = jnp.einsum("jk,ijk->ij", U, v1[:, None, :] + jnp.cross(v2[:, None, :], r[None, :, :]))
        iu = jnp.triu(jnp.ones((m, m), bool))
        a = jnp.where(iu, full, full.T)
        vdot = uvwdot + (uvw * (1.0 / dt) if dt > 0.0 else 0.0)
        wdot = pqrdot + (pqr * (1.0 / dt) if dt > 0.0 else 0.0)
        d = jnp.diagonal(a)
        d = jnp.where(act, d, 1.0)
        rhs = -jnp.sum(U * (vdot[None, :] + jnp.cross(wdot[None, :], r)), axis=1) / d
        a = a / d[:, None]

        def sweep(carry):
            val, it, _ = carry

            def one(i, c):
                val, norm = c
                lam0 = val[i]
                lam = _constrain(lo[i], lam0 + (rhs[i] - jnp.dot(a[i], val)), hi[i])
                lam = jnp.where(act[i], lam, lam0)
                return val.at[i].set(lam), norm + jnp.abs(lam - lam0)
            val, norm = jax.lax.fori_loop(0, m, one, (val, jnp.asarray(0.0)))
            return val, it + 1, norm < 1e-5

        # no registered multiplier (in the air): no sweep at all
        val, _, _ = jax.lax.while_loop(lambda c: (c[1] < 50) & ~c[2], sweep, (val, jnp.asarray(0), ~jnp.any(act)))
        Ff = jnp.zeros(3)
        Mf = jnp.zeros(3)
        for i in range(m):
            Fi = val[i] * U[i]
            Ff = Ff + Fi
            Mf = Mf + jnp.cross(r[i], Fi)
        return Ff * (1.0 / mass), Jinv @ Mf, val

    def new_multipliers(self, gs, mult, val):
        """FGLGear's stored multiplier values after the solve (gear down and not in contact: reset to 0; retracted
        gear: unchanged)."""
        lm = gs["lm"]
        v = val.reshape(self.n, 2)
        moving, wow = mult["moving"], mult["wow"]
        roll = jnp.where(wow & ~moving, v[:, 0], lm[:, 0])
        side = jnp.where(wow & ~moving, v[:, 1], lm[:, 1])
        dyn = jnp.where(wow & moving, v[:, 0], lm[:, 2])
        new = jnp.stack([roll, side, dyn], 1)
        return jnp.where(wow[:, None], new, jnp.where(mult["down"][:, None], 0.0, lm))


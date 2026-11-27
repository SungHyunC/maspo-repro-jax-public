"""HHMARL geometry (env/utils.py) in JAX: LLA -> NEU, AO / TA / range, and the clipped metric reads of
env/catalog.py (ExtraCatalog properties are written back into JSBSim after clipping to their bounds)."""
import jax.numpy as jnp

WGS84_A = 6378137.0
WGS84_B = 6356752.31424518


def geodetic2ecef(lat_deg, lon_deg, alt):
    lat = jnp.radians(lat_deg)
    lon = jnp.radians(lon_deg)
    clat, slat = jnp.cos(lat), jnp.sin(lat)
    N = WGS84_A ** 2 / jnp.hypot(WGS84_A * clat, WGS84_B * slat)
    return ((N + alt) * clat * jnp.cos(lon), (N + alt) * clat * jnp.sin(lon),
            (N * (WGS84_B / WGS84_A) ** 2 + alt) * slat)


def lla2neu(lon, lat, alt, lon0=0.0, lat0=0.0, alt0=0.0):
    x1, y1, z1 = geodetic2ecef(lat, lon, alt)
    x2, y2, z2 = geodetic2ecef(lat0, lon0, alt0)
    u, v, w = x1 - x2, y1 - y2, z1 - z2
    la0, lo0 = jnp.radians(lat0), jnp.radians(lon0)
    t = jnp.cos(lo0) * u + jnp.sin(lo0) * v
    east = -jnp.sin(lo0) * u + jnp.cos(lo0) * v
    up = jnp.cos(la0) * t + jnp.sin(la0) * w
    north = -jnp.sin(la0) * t + jnp.cos(la0) * w
    return jnp.stack([north, east, up])


def ao_ta_r(ego, enm):
    """get_AO_TA_R with return_side=True for features (n, e, u, vn, ve, vu)."""
    ego_v = jnp.sqrt(ego[3] * ego[3] + ego[4] * ego[4] + ego[5] * ego[5])
    enm_v = jnp.sqrt(enm[3] * enm[3] + enm[4] * enm[4] + enm[5] * enm[5])
    dx, dy, dz = enm[0] - ego[0], enm[1] - ego[1], enm[2] - ego[2]
    R = jnp.sqrt(dx * dx + dy * dy + dz * dz)
    proj = dx * ego[3] + dy * ego[4] + dz * ego[5]
    ao = jnp.arccos(jnp.clip(proj / (R * ego_v + 1e-8), -1.0, 1.0))
    proj = dx * enm[3] + dy * enm[4] + dz * enm[5]
    ta = jnp.arccos(jnp.clip(proj / (R * enm_v + 1e-8), -1.0, 1.0))
    cross = ego[3] * dy - ego[4] * dx
    side = jnp.where(cross > 0, 1.0, 0.0) - jnp.where(cross < 0, 1.0, 0.0)
    return ao, ta, R, side


def ao_2d_side(ego, enm):
    """TrackModel.set_delta_value geometry: horizontal AO with its side sign (np.sign of the 2D cross)."""
    ego_v = jnp.sqrt(ego[3] * ego[3] + ego[4] * ego[4])
    dx, dy = enm[0] - ego[0], enm[1] - ego[1]
    R = jnp.sqrt(dx * dx + dy * dy)
    proj = dx * ego[3] + dy * ego[4]
    ao = jnp.arccos(jnp.clip(proj / (R * ego_v + 1e-8), -1.0, 1.0))
    cross = ego[3] * dy - ego[4] * dx
    return ao * jnp.sign(cross)


def in_range_rad(a):
    a = jnp.mod(a, 2 * jnp.pi)
    return jnp.where(a > jnp.pi, a - 2 * jnp.pi, a)


def metric_reads(P):
    """The values HHMARL reads through env/catalog.py, with the ExtraCatalog clipping."""
    ft = 0.3048
    return {
        "lon": P["position/long-gc-deg"],
        "lat": P["position/lat-geod-deg"],
        "h_m": jnp.clip(P["position/h-sl-ft"] * ft, -500.0, 26000.0),
        "vn": jnp.clip(P["velocities/v-north-fps"] * ft, -670.0, 670.0),
        "ve": jnp.clip(P["velocities/v-east-fps"] * ft, -670.0, 670.0),
        "vu": jnp.clip(P["velocities/v-down-fps"] * -ft, -700.0, 700.0),
        "vc": jnp.clip(P["velocities/vc-fps"] * ft, 0.0, 1400.0),
        "u": jnp.clip(P["velocities/u-fps"] * ft, -700.0, 700.0),
        "v": jnp.clip(P["velocities/v-fps"] * ft, -700.0, 700.0),
        "w": jnp.clip(P["velocities/w-fps"] * ft, -700.0, 700.0),
        "alpha": P["aero/alpha-rad"], "beta": P["aero/beta-rad"],
        "p": P["velocities/p-rad_sec"], "q": P["velocities/q-rad_sec"], "r": P["velocities/r-rad_sec"],
        "phi": P["attitude/roll-rad"], "theta": P["attitude/pitch-rad"], "psi": P["attitude/heading-true-rad"],
    }


def features(m):
    """(north, east, up, vn, ve, vu) as the HHMARL obs / rewards / cannon use them (origin 0, 0, 0)."""
    neu = lla2neu(m["lon"], m["lat"], m["h_m"])
    return jnp.stack([neu[0], neu[1], neu[2], m["vn"], m["ve"], m["vu"]])

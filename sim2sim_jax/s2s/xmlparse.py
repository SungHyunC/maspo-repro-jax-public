"""Parse a JSBSim aircraft (and its turbine engine) XML into a plain-Python description.

Only the parts that matter in flight are read: metrics, mass balance, tanks, the turbine engine and
its thruster, the flight-control channels and the aerodynamics. <system> files (pushback, hook) are ignored;
the ground reactions (contact points) are read by s2s.ground.
Units follow FGXMLElement: a value without a unit attribute is taken as already in the target unit.
"""
import os
import xml.etree.ElementTree as ET

_LEN = {"IN": 1.0 / 12.0, "FT": 1.0, "M": 1.0 / 0.3048}          # -> FT
_AREA = {"FT2": 1.0, "M2": 1.0 / (0.3048 ** 2)}                    # -> FT2
_WEIGHT = {"LBS": 1.0, "KG": 2.20462}                               # -> LBS
_INERTIA = {"SLUG*FT2": 1.0, "KG*M2": 1.0 / 1.35594}               # -> SLUG*FT2
_ANGLE = {"RAD": 1.0, "DEG": 3.14159265358979323846 / 180.0}       # -> RAD


def _num(el):
    return float(el.text.strip())


def _conv(el, table, target_unit_name):
    """Value of `el` converted to the unit of `table` (FindElementValueAsNumberConvertTo)."""
    unit = el.get("unit")
    v = _num(el)
    if unit is None or unit == "":
        return v
    unit = unit.upper()
    if unit not in table:
        raise ValueError(f"unsupported unit {unit} for {target_unit_name}")
    return v * table[unit]


def _triplet_in(el):
    """FindElementTripletConvertTo("IN") for a <location>: returns inches."""
    unit = (el.get("unit") or "IN").upper()
    to_ft = _LEN[unit]
    return [float(el.find(a).text.strip()) * to_ft * 12.0 for a in ("x", "y", "z")]


def _table(el):
    """<table> -> dict(kind, vars, data) with JSBSim's row/column layout."""
    ivars = el.findall("independentVar")
    names, lookups = [], []
    for iv in ivars:
        names.append(iv.text.strip())
        lookups.append(iv.get("lookup", "row"))
    tds = el.findall("tableData")
    if len(tds) != 1 or tds[0].get("breakPoint") is not None:
        raise NotImplementedError("3D tables are not used by the F-16 / A-4 models")
    rows = [[float(x) for x in line.split()] for line in tds[0].text.strip().splitlines() if line.strip()]
    if len(ivars) == 1:
        return {"kind": "table1", "row": names[0], "x": [r[0] for r in rows], "y": [r[1] for r in rows]}
    order = dict(zip(lookups, names))
    cols = rows[0]
    body = rows[1:]
    return {"kind": "table2", "row": order["row"], "col": order["column"], "x": [r[0] for r in body],
            "c": cols, "z": [r[1:] for r in body]}


def parse_function_node(el):
    """A JSBSim function sub-tree -> nested tuples ('op', args...)."""
    tag = el.tag
    if tag == "property":
        s = el.text.strip()
        sign = 1.0
        if s.startswith("-"):
            sign, s = -1.0, s[1:]
        return ("property", s, sign)
    if tag == "value":
        return ("value", _num(el))
    if tag == "table":
        return _table(el) | {"op": "table"}
    if tag in ("product", "sum", "difference", "quotient", "abs", "sin", "cos", "tan", "pow", "exp", "sqrt",
               "min", "max", "integer", "lt", "le", "gt", "ge", "eq", "ne", "and", "or", "not", "ifthen",
               "atan2", "asin", "acos", "atan", "sign", "avg", "fraction", "mod", "toradians", "todegrees"):
        return (tag, [parse_function_node(c) for c in el if c.tag not in ("description",)])
    raise NotImplementedError(f"function element <{tag}> not supported")


def _function(el):
    """<function name=...> -> (name, tree)."""
    kids = [c for c in el if c.tag != "description"]
    assert len(kids) == 1, f"function {el.get('name')} must have one root"
    return el.get("name"), parse_function_node(kids[0])


def _condition(el):
    """<test logic=AND|OR value=...> lines 'prop op value' (FGCondition), possibly nested <test>."""
    logic = (el.get("logic") or "AND").upper()
    conds = []
    for line in (el.text or "").strip().splitlines():
        parts = line.split()
        if not parts:
            continue
        assert len(parts) == 3, f"bad condition line {line!r}"
        conds.append(("cmp", parts[0], parts[1], parts[2]))
    for sub in el.findall("test"):
        conds.append(("sub", _condition(sub)))
    return {"logic": logic, "conds": conds}


def _component(el):
    """An FCS component -> dict with type-specific parameters."""
    t = el.tag
    c = {"type": t, "name": el.get("name"),
         "inputs": [i.text.strip() for i in el.findall("input")],
         "outputs": [o.text.strip() for o in el.findall("output")]}
    clip = el.find("clipto")
    if clip is not None:
        c["clip"] = (clip.find("min").text.strip(), clip.find("max").text.strip())
        c["clip_cyclic"] = clip.get("type") == "cyclic"
    if el.find("delay") is not None:
        raise NotImplementedError("FCS delay not used by the F-16 / A-4 models")
    if t == "pure_gain":
        c["gain"] = el.find("gain").text.strip()
    elif t == "scheduled_gain":
        g = el.find("gain")
        c["gain"] = g.text.strip() if g is not None else "1.0"
        c["table"] = _table(el.find("table"))
    elif t == "aerosurface_scale":
        g = el.find("gain")
        c["gain"] = g.text.strip() if g is not None else "1.0"
        dom = el.find("domain")
        c["domain"] = (float(dom.find("min").text), float(dom.find("max").text)) if dom is not None else (-1.0, 1.0)
        rng = el.find("range")
        c["range"] = (float(rng.find("min").text), float(rng.find("max").text))
        zc = el.find("zero_centered")
        c["zero_centered"] = not (zc is not None and zc.text.strip() in ("0", "false"))
    elif t == "summer":
        b = el.find("bias")
        c["bias"] = float(b.text) if b is not None else 0.0
    elif t == "switch":
        tests = []
        d = el.find("default")
        if d is not None:
            tests.append({"default": True, "value": d.get("value")})
        for te in el.findall("test"):
            tests.append({"default": False, "value": te.get("value"), "cond": _condition(te)})
        c["tests"] = tests
    elif t == "kinematic":
        trav = el.find("traverse")
        c["detents"] = [float(s.find("position").text) for s in trav.findall("setting")]
        c["times"] = [float(s.find("time").text) for s in trav.findall("setting")]
        c["noscale"] = el.find("noscale") is not None
    elif t == "pid":
        def p(tag, default="0.0"):
            e = el.find(tag)
            return e.text.strip() if e is not None else default
        c["kp"], c["ki"], c["kd"] = p("kp"), p("ki"), p("kd")
        ki = el.find("ki")
        itype = (ki.get("type") if ki is not None else None) or ""
        c["int_type"] = {"rect": "rect", "trap": "trap", "ab2": "ab2", "ab3": "ab3"}.get(itype, "ab2" if ki is not None else "none")
        trig = el.find("trigger")
        c["trigger"] = trig.text.strip() if trig is not None else None
        c["standard"] = el.get("type") == "standard"
        if el.find("pvdot") is not None:
            raise NotImplementedError("PID pvdot not used")
    elif t == "fcs_function":
        c["function"] = parse_function_node([k for k in el.find("function") if k.tag != "description"][0])
    else:
        raise NotImplementedError(f"FCS component <{t}> not supported")
    return c


def parse_engine(path):
    root = ET.parse(path).getroot()
    assert root.tag == "turbine_engine", "only turbine engines are supported"

    def f(tag, default):
        e = root.find(tag)
        return float(e.text.strip()) if e is not None else default
    eng = {
        "name": root.get("name"),
        "milthrust": f("milthrust", 10000.0), "maxthrust": f("maxthrust", 10000.0),
        "bypassratio": f("bypassratio", 0.0), "bleed": f("bleed", 0.0),
        "tsfc": f("tsfc", 0.8), "atsfc": f("atsfc", 1.7),
        "idlen1": f("idlen1", 30.0), "idlen2": f("idlen2", 60.0),
        "maxn1": f("maxn1", 100.0), "maxn2": f("maxn2", 100.0),
        "augmented": int(f("augmented", 0)), "augmethod": int(f("augmethod", 0)),
        "injected": int(f("injected", 0)),
        "functions": {},
    }
    for fe in root.findall("function"):
        name, tree = _function(fe)
        eng["functions"][name] = tree
    if eng["injected"]:
        raise NotImplementedError("water injection not supported")
    return eng


def parse_aircraft(jsbsim_root, model):
    path = os.path.join(jsbsim_root, "aircraft", model, f"{model}.xml")
    root = ET.parse(path).getroot()
    ac = {"name": model}

    m = root.find("metrics")
    ac["wingarea"] = _conv(m.find("wingarea"), _AREA, "FT2")
    ac["wingspan"] = _conv(m.find("wingspan"), _LEN, "FT")
    ac["chord"] = _conv(m.find("chord"), _LEN, "FT")
    wi = m.find("wing_incidence")
    ac["wing_incidence"] = _conv(wi, _ANGLE, "RAD") if wi is not None else 0.0
    locs = {}
    for loc in m.findall("location"):
        locs[loc.get("name")] = _triplet_in(loc)
    ac["aerorp"] = locs.get("AERORP", [0.0, 0.0, 0.0])
    ac["eyepoint"] = locs.get("EYEPOINT", [0.0, 0.0, 0.0])
    ac["vrp"] = locs.get("VRP", [0.0, 0.0, 0.0])

    mb = root.find("mass_balance")
    I = {k: (_conv(mb.find(k), _INERTIA, "SLUG*FT2") if mb.find(k) is not None else 0.0)
         for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")}
    ac["inertia"] = I
    ac["inertia_negated"] = mb.get("negated_crossproduct_inertia") != "false"
    ac["emptywt"] = _conv(mb.find("emptywt"), _WEIGHT, "LBS")
    ac["cg"] = [l for l in (_triplet_in(x) for x in mb.findall("location") if x.get("name") == "CG")][0]
    ac["pointmasses"] = []
    for pm in mb.findall("pointmass"):
        if pm.find("form") is not None or any(pm.find(k) is not None for k in ("ixx", "iyy", "izz")):
            raise NotImplementedError("shaped point masses not supported")
        ac["pointmasses"].append({"name": pm.get("name"), "weight": _conv(pm.find("weight"), _WEIGHT, "LBS"),
                                  "loc": _triplet_in(pm.find("location"))})

    prop = root.find("propulsion")
    tanks = []
    for t in prop.findall("tank"):
        assert t.get("type") == "FUEL"
        if t.find("radius") is not None or t.find("drain_location") is not None or t.find("grain_config") is not None:
            raise NotImplementedError("tank radius / drain location / grains not supported")
        if t.find("unusable-volume") is not None or t.find("standpipe") is not None:
            raise NotImplementedError("unusable fuel / standpipe not supported")
        pr = t.find("priority")
        tanks.append({"loc": _triplet_in(t.find("location")),
                      "capacity": _conv(t.find("capacity"), _WEIGHT, "LBS"),
                      "contents": _conv(t.find("contents"), _WEIGHT, "LBS") if t.find("contents") is not None else 0.0,
                      "priority": int(float(pr.text)) if pr is not None else 1})
    ac["tanks"] = tanks
    engines = prop.findall("engine")
    assert len(engines) == 1, "single-engine models only"
    e = engines[0]
    ac["engine"] = parse_engine(os.path.join(jsbsim_root, "engine", e.get("file") + ".xml"))
    ac["engine"]["feeds"] = [int(float(f.text)) for f in e.findall("feed")]
    th = e.find("thruster")
    assert th.get("file") == "direct"
    ac["engine"]["thruster_loc"] = _triplet_in(th.find("location"))
    orient = th.find("orient")
    if orient is not None:
        ang = [_conv(orient.find(a), _ANGLE, "RAD") if orient.find(a) is not None else 0.0
               for a in ("roll", "pitch", "yaw")]
        assert all(abs(a) < 1e-12 for a in ang), "thruster orientation must be zero"

    fc = root.find("flight_control")
    channels = []
    for ch in fc.findall("channel"):
        if ch.get("execrate") not in (None, "1") or ch.find("property") is not None and False:
            raise NotImplementedError("channel execrate")
        channels.append({"name": ch.get("name"), "components": [_component(c) for c in ch]})
    ac["fcs"] = channels
    ac["fcs_declared"] = [p.text.strip() for p in fc.findall("property")]

    aero = root.find("aerodynamics")
    ac["aero_functions"] = []
    ac["aero_axes"] = {}
    for child in aero:
        if child.tag == "function":
            ac["aero_functions"].append(_function(child))
        elif child.tag == "axis":
            if child.get("frame") not in (None, "", "BODY"):
                raise NotImplementedError("aero axis frames other than BODY")
            ac["aero_axes"][child.get("name")] = [_function(f) for f in child.findall("function")]
        elif child.tag in ("alphalimits", "hysteresis_limits", "aero_ref_pt_shift_x"):
            raise NotImplementedError(f"aerodynamics <{child.tag}> not supported")
    return ac

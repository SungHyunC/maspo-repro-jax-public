"""JSBSim <function> / <table> semantics in JAX (FGFunction.cpp, FGTable.cpp of JSBSim 1.3.0).

A compiled function is a Python callable f(P) -> jnp scalar, where P maps property names to jnp
scalars (one aircraft; batch with vmap). Tables never extrapolate:
  1D: key <= x[0] -> y[0]; key >= x[-1] -> y[-1]; else linear between the bracketing rows.
  2D: row and column factors are clamped to [0, 1] inside the first/last interval (FGTable::GetValue).
"""
import jax.numpy as jnp
import numpy as np


def _seg_index(xs, key):
    """Index r (1..n-1) of the first breakpoint >= key, clamped to the interior intervals."""
    n = xs.shape[0]
    r = jnp.searchsorted(xs, key, side="left", method="compare_all")
    return jnp.clip(r, 1, n - 1)


def make_table1(x, y):
    xs = jnp.asarray(np.asarray(x, dtype=np.float64))
    ys = jnp.asarray(np.asarray(y, dtype=np.float64))

    def f(key):
        r = _seg_index(xs, key)
        x0 = xs[r - 1]
        span = xs[r] - x0
        factor = (key - x0) / span
        y0 = ys[r - 1]
        val = factor * (ys[r] - y0) + y0
        val = jnp.where(key <= xs[0], ys[0], val)
        return jnp.where(key >= xs[-1], ys[-1], val)
    return f


def make_table2(x_rows, c_cols, z):
    xr = jnp.asarray(np.asarray(x_rows, dtype=np.float64))
    xc = jnp.asarray(np.asarray(c_cols, dtype=np.float64))
    zz = jnp.asarray(np.asarray(z, dtype=np.float64))   # (nrows, ncols)
    nrows, ncols = zz.shape

    def f(row_key, col_key):
        # columns: c = 2 .. ncols (1-based) -> interval [c-1, c]; JSBSim stops at c == ncols
        c = jnp.clip(jnp.searchsorted(xc, col_key, side="left", method="compare_all"), 1, ncols - 1)
        x0 = xc[c - 1]
        span = xc[c] - x0
        cf = jnp.clip((col_key - x0) / span, 0.0, 1.0)
        if nrows == 1:
            y0 = zz[0, c - 1]
            return cf * (zz[0, c] - y0) + y0
        r = jnp.clip(jnp.searchsorted(xr, row_key, side="left", method="compare_all"), 1, nrows - 1)
        r0 = xr[r - 1]
        rspan = xr[r] - r0
        rf = jnp.clip((row_key - r0) / rspan, 0.0, 1.0)
        col1 = rf * zz[r, c - 1] + (1.0 - rf) * zz[r - 1, c - 1]
        col2 = rf * zz[r, c] + (1.0 - rf) * zz[r - 1, c]
        return cf * (col2 - col1) + col1
    return f


def compile_table(t):
    if t["kind"] == "table1":
        f1 = make_table1(t["x"], t["y"])
        row = t["row"]
        return (lambda P: f1(read(P, row))), [row]
    f2 = make_table2(t["x"], t["c"], t["z"])
    row, col = t["row"], t["col"]
    return (lambda P: f2(read(P, row), read(P, col))), [row, col]


def read(P, name):
    """Read a property (with an optional leading '-' sign) or a numeric literal."""
    try:
        return jnp.asarray(float(name))
    except ValueError:
        pass
    if name.startswith("-"):
        return -P[name[1:]]
    return P[name]


def compile_function(tree):
    """Function tree (xmlparse.parse_function_node) -> (callable(P), list of properties read)."""
    if isinstance(tree, dict):          # a table
        return compile_table(tree)
    op = tree[0]
    if op == "property":
        _, name, sign = tree
        if sign == 1.0:
            return (lambda P: P[name]), [name]
        return (lambda P: -P[name]), [name]
    if op == "value":
        v = float(tree[1])
        return (lambda P: jnp.asarray(v)), []
    args = [compile_function(a) for a in tree[1]]
    fs = [a[0] for a in args]
    deps = sorted({d for a in args for d in a[1]})
    if op == "product":
        def f(P):
            out = fs[0](P)
            for g in fs[1:]:
                out = out * g(P)
            return out
        return f, deps
    if op == "sum":
        def f(P):
            out = fs[0](P)
            for g in fs[1:]:
                out = out + g(P)
            return out
        return f, deps
    if op == "difference":
        def f(P):
            out = fs[0](P)
            for g in fs[1:]:
                out = out - g(P)
            return out
        return f, deps
    if op == "quotient":
        assert len(fs) == 2
        return (lambda P: fs[0](P) / fs[1](P)), deps
    unary = {"abs": jnp.abs, "sin": jnp.sin, "cos": jnp.cos, "tan": jnp.tan, "exp": jnp.exp, "sqrt": jnp.sqrt,
             "asin": jnp.arcsin, "acos": jnp.arccos, "atan": jnp.arctan,
             "toradians": lambda x: x * (np.pi / 180.0), "todegrees": lambda x: x * (180.0 / np.pi)}
    if op in unary:
        assert len(fs) == 1
        u = unary[op]
        return (lambda P: u(fs[0](P))), deps
    if op == "pow":
        return (lambda P: jnp.power(fs[0](P), fs[1](P))), deps
    if op == "atan2":
        return (lambda P: jnp.arctan2(fs[0](P), fs[1](P))), deps
    if op == "min":
        def f(P):
            out = fs[0](P)
            for g in fs[1:]:
                out = jnp.minimum(out, g(P))
            return out
        return f, deps
    if op == "max":
        def f(P):
            out = fs[0](P)
            for g in fs[1:]:
                out = jnp.maximum(out, g(P))
            return out
        return f, deps
    raise NotImplementedError(f"function op {op}")

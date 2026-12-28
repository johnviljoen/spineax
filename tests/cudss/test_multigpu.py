"""cuDSS multi-GPU (MG) mode: one process, several GPUs of one node.

Most tests run MG mode on one GPU (``devices=(0,)``) and on two; the cases that
need more GPUs than there are skip. Each MG result is checked against a dense
reference or against the single-GPU path. Run them with
XLA_PYTHON_CLIENT_PREALLOCATE=false so JAX leaves memory for cuDSS on the
other GPUs (the conftest-free default here sets it before JAX starts).
"""

import os
import warnings

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
import scipy.sparse as sp

jax.config.update("jax_enable_x64", True)

from spineax import cudss


def _ngpu():
    try:
        return len(jax.devices("gpu"))
    except RuntimeError:
        return 0


pytestmark = pytest.mark.skipif(_ngpu() < 1, reason="needs a GPU")
needs_2_gpus = pytest.mark.skipif(_ngpu() < 2, reason="needs >= 2 GPUs")


def _csr(A, view):
    """CSR arrays of scipy matrix A ("upper" -> upper triangle only)."""
    M = sp.triu(A, format="csr") if view == "upper" else sp.csr_matrix(A)
    M.sort_indices()
    return (
        jnp.asarray(M.data),
        jnp.asarray(M.indptr, jnp.int32),
        jnp.asarray(M.indices, jnp.int32),
    )


def _laplacian(k, shift=0.0):
    """5-point 2D Laplacian on a k x k grid (SPD; indefinite with a shift)."""
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(k, k))
    I = sp.identity(k)
    return (sp.kron(T, I) + sp.kron(I, T) - shift * sp.identity(k * k)).tocsr()


def _general(n, seed=0):
    rng = np.random.default_rng(seed)
    A = sp.random(n, n, density=5.0 / n, random_state=rng, format="csr")
    return (A + sp.diags(np.full(n, 10.0))).tocsr()


def _gpus(*idx):
    """CUDA ordinals of JAX's GPUs (they differ when JAX only sees some)."""
    g = jax.devices("gpu")
    return tuple(g[i].local_hardware_id for i in idx)


@pytest.fixture(params=[1, 2], ids=["1gpu", "2gpus"])
def mg(request):
    """The ``devices`` of an MG factorization on one and on two GPUs."""
    if _ngpu() < request.param:
        pytest.skip(f"needs >= {request.param} GPUs")
    return _gpus(*range(request.param))


def _solve_chain(A, b, view, mtype, **kw):
    v, o, c = _csr(A, view)
    t = cudss.analyze(v, o, c, mtype_id=mtype, mview_id=view, **kw)
    t = cudss.factorize(t, v)
    return t, cudss.solve(t, b)


@pytest.mark.parametrize("ngpu", [1, 2, "all"])
@pytest.mark.parametrize(
    "mtype,view,make",
    [
        ("spd", "upper", lambda: _laplacian(40)),
        ("symmetric", "upper", lambda: _laplacian(40, shift=0.5)),
        ("general", "full", lambda: _general(1500)),
    ],
)
def test_mg_solve_matches_single_gpu(ngpu, mtype, view, make):
    k = _ngpu() if ngpu == "all" else ngpu
    if _ngpu() < k:
        pytest.skip(f"needs >= {k} GPUs")
    A = make()
    b = jnp.asarray(np.random.default_rng(1).standard_normal(A.shape[0]))
    t1, x1 = _solve_chain(A, b, view, mtype)
    tm, xm = _solve_chain(A, b, view, mtype, devices=_gpus(*range(k)))
    assert t1.devices == () and tm.devices == _gpus(*range(k))
    x_ref = np.linalg.solve(A.toarray(), np.asarray(b))
    np.testing.assert_allclose(np.asarray(xm), x_ref, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(np.asarray(xm), np.asarray(x1), rtol=1e-6, atol=1e-8)


def test_mg_inertia_matches_single_gpu(mg):
    A = _laplacian(30, shift=1.0)
    b = jnp.ones(A.shape[0])
    kw = {"pivoting": "diagonal"}
    t1, _ = _solve_chain(A, b, "upper", "symmetric", **kw)
    tm, _ = _solve_chain(A, b, "upper", "symmetric", devices=mg, **kw)
    ev = np.linalg.eigvalsh(A.toarray())
    expect = [int((ev > 0).sum()), int((ev < 0).sum())]
    np.testing.assert_array_equal(np.asarray(cudss.inertia(cudss.query(t1))), expect)
    dm = cudss.query(tm)
    np.testing.assert_array_equal(np.asarray(cudss.inertia(dm)), expect)
    np.testing.assert_array_equal(np.asarray(dm["inertia"]), expect)


def test_mg_refactorize_and_multirhs(mg):
    A = _laplacian(30)
    v, o, c = _csr(A, "upper")
    t = cudss.factorize(cudss.analyze(v, o, c, mtype_id="spd", devices=mg), v)
    v2 = v * 2.0
    t = cudss.refactorize(t, v2)
    B = jnp.asarray(np.random.default_rng(2).standard_normal((3, A.shape[0])))
    X = cudss.solve(t, B)
    ref = np.linalg.solve(2.0 * A.toarray(), np.asarray(B).T).T
    np.testing.assert_allclose(np.asarray(X), ref, rtol=1e-8, atol=1e-8)


def test_mg_vmap_batch_and_jit(mg):
    A = _laplacian(20)
    v, o, c = _csr(A, "upper")
    scales = jnp.asarray([1.0, 2.0, 3.0])
    vals = scales[:, None] * v[None, :]
    b = jnp.ones((3, A.shape[0]))

    @jax.jit
    def run(vals, b):
        def one(vv, bb):
            t = cudss.analyze(vv, o, c, mtype_id="spd", devices=mg)
            return cudss.solve(cudss.factorize(t, vv), bb)

        return jax.vmap(one)(vals, b)

    X = run(vals, b)
    for i, s in enumerate([1.0, 2.0, 3.0]):
        ref = np.linalg.solve(s * A.toarray(), np.ones(A.shape[0]))
        np.testing.assert_allclose(np.asarray(X[i]), ref, rtol=1e-8)


def test_mg_release_then_self_heal(mg):
    A = _laplacian(25)
    b = jnp.ones(A.shape[0])
    t, x0 = _solve_chain(A, b, "upper", "spd", devices=mg)
    before = cudss.rebuild_count()
    assert cudss.release(t)
    x1 = cudss.solve(t, b)  # rebuilds the MG entry from the token's arrays
    assert cudss.rebuild_count() == before + 1
    np.testing.assert_allclose(np.asarray(x1), np.asarray(x0), rtol=1e-10)


def test_mg_grad_matches_single_gpu(mg):
    A = _laplacian(15)
    v, o, c = _csr(A, "upper")
    b = jnp.ones(A.shape[0])

    def loss(vals, devices):
        t = cudss.analyze(vals, o, c, mtype_id="spd", devices=devices)
        return jnp.sum(cudss.solve(cudss.factorize(t, vals), b) ** 2)

    g1 = jax.grad(loss)(v, None)
    gm = jax.grad(loss)(v, mg)
    np.testing.assert_allclose(np.asarray(gm), np.asarray(g1), rtol=1e-8)


def test_mg_general_grad_uses_mg_transpose(mg):
    A = _general(400, seed=3)
    v, o, c = _csr(A, "full")
    b = jnp.ones(A.shape[0])

    def loss(vals, devices):
        t = cudss.analyze(
            vals, o, c, mtype_id="general", mview_id="full", devices=devices
        )
        return jnp.sum(cudss.solve(cudss.factorize(t, vals), b) ** 2)

    g1 = jax.grad(loss)(v, None)
    gm = jax.grad(loss)(v, mg)
    np.testing.assert_allclose(np.asarray(gm), np.asarray(g1), rtol=1e-7, atol=1e-10)


def _complex_general(n, seed=1):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    return sp.csr_matrix(A + n * np.eye(n))


def _rel(A, x, b):
    A = A.toarray() if sp.issparse(A) else A
    x = np.asarray(x)
    return np.linalg.norm(A @ x - b) / np.linalg.norm(b)


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"emulation_bits": 55},
        {"downcast_factors": "diagonal"},
        {"downcast_factors": "block_diagonal"},
        {"solve_only": True},
    ],
)
def test_mg_cudss1_settings_and_transpose(settings, mg):
    """cuDSS 1.0 features on an MG handle: native transpose/conjugate solves
    (CUDSS_CONFIG_SOLVE_MODE) and the precision/solve-only settings."""
    A = _complex_general(60)
    v, o, c = _csr(A, "full")
    b = np.arange(1, A.shape[0] + 1).astype(np.complex128)
    solver = cudss.CuDSS(devices=mg, **settings)
    op = cudss.CSROperator(v, o, c)
    token = solver.init(op, {})
    assert token.devices == mg
    solve = jax.jit(lambda t, rhs: solver.solve(t, rhs, ir_nsteps=3))
    Ad = A.toarray()
    assert _rel(Ad, solve(token, b), b) < 1e-10
    transposed, _ = solver.transpose(token, {})
    assert _rel(Ad.T, solve(transposed, b), b) < 1e-10
    conjugated, _ = solver.conj(token, {})
    assert _rel(Ad.conj(), solve(conjugated, b), b) < 1e-10
    adjoint, _ = solver.transpose(conjugated, {})
    assert _rel(Ad.conj().T, solve(adjoint, b), b) < 1e-10
    if not settings.get("solve_only"):
        updated = solver.refactorize(token, cudss.CSROperator(2 * v, o, c))
        assert _rel(2 * Ad, solve(updated, b), b) < 1e-10
        cudss.release(updated)
    cudss.release(token)


def test_mg_lineax_adapter(mg):
    A = _laplacian(20)
    v, o, c = _csr(A, "full")
    op = cudss.CSROperator(
        v, o, c, tags=frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
    )
    b = jnp.ones(A.shape[0])
    ref = np.linalg.solve(A.toarray(), np.ones(A.shape[0]))
    sol = lx.linear_solve(op, b, solver=cudss.CuDSS(devices=mg))
    np.testing.assert_allclose(np.asarray(sol.value), ref, rtol=1e-8)


@pytest.mark.skipif(_ngpu() < 4, reason="needs >= 4 GPUs")
def test_mg_noncontiguous_device_list():
    # cuDSS < 1.0 failed for device lists other than 0..k-1 (CUDSS-1167)
    A = _laplacian(30)
    b = jnp.ones(A.shape[0])
    t, x = _solve_chain(A, b, "upper", "spd", devices=_gpus(0, 3))
    assert t.devices == _gpus(0, 3)
    ref = np.linalg.solve(A.toarray(), np.ones(A.shape[0]))
    np.testing.assert_allclose(np.asarray(x), ref, rtol=1e-8)


@needs_2_gpus
def test_mg_warns_about_amd_and_none():
    A = _laplacian(5)
    v, o, c = _csr(A, "upper")
    for reordering in ("amd", "none", 3, 5):
        with pytest.warns(UserWarning, match="solution can be wrong"):
            cudss.analyze(v, o, c, devices=_gpus(0, 1), reordering=reordering)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for reordering in ("default", "nested_dissection"):
            cudss.analyze(v, o, c, devices=_gpus(0, 1), reordering=reordering)
        for devices in (None, _gpus(0)):
            cudss.analyze(v, o, c, devices=devices, reordering="amd")


def test_mg_rejects_bad_configs():
    A = _laplacian(5)
    v, o, c = _csr(A, "upper")
    with pytest.raises(ValueError, match="colamd"):
        cudss.analyze(v, o, c, devices=_gpus(0), reordering="colamd")
    with pytest.raises(ValueError, match="twice"):
        cudss.analyze(v, o, c, devices=_gpus(0, 0))
    with pytest.raises(TypeError, match="GPU numbers"):
        cudss.analyze(v, o, c, devices=tuple(jax.devices("gpu")))
    with pytest.raises(ValueError, match="names no GPU"):
        cudss.analyze(v, o, c, devices=())
    # checked in the handler, which knows the GPUs of the process
    with pytest.raises(Exception, match="do all GPUs in devices exist"):
        jax.block_until_ready(cudss.analyze(v, o, c, devices=(*_gpus(0), 99)))


@needs_2_gpus
def test_mg_device_list_includes_the_arrays_gpu_in_any_order():
    A = _laplacian(5)
    v, o, c = _csr(A, "upper")
    with pytest.raises(Exception, match="which holds the arrays"):
        jax.block_until_ready(cudss.analyze(v, o, c, devices=_gpus(1)))
    assert cudss.analyze(v, o, c, devices=_gpus(1, 0)).devices == _gpus(0, 1)


def test_devices_use_cuda_ordinals():
    """devices holds CUDA ordinals, i.e. jax.Device.local_hardware_id, also
    when JAX only sees some GPUs (to test that, run this file with e.g.
    JAX_CUDA_VISIBLE_DEVICES=1)."""
    A = _laplacian(10)
    last = jax.devices("gpu")[-1]
    v, o, c = (jax.device_put(a, last) for a in _csr(A, "upper"))
    b = jax.device_put(jnp.ones(A.shape[0]), last)
    t = cudss.analyze(v, o, c, mtype_id="spd", devices=_gpus(-1))
    x = cudss.solve(cudss.factorize(t, v), b)
    assert x.devices() == {last}
    np.testing.assert_allclose(
        np.asarray(x), np.linalg.solve(A.toarray(), np.ones(A.shape[0])), rtol=1e-10
    )


@needs_2_gpus
def test_mg_with_arrays_on_another_gpu():
    """The calling GPU need not be the first one: arrays on GPU 1 with
    devices=(0, 1) drive the factorization from GPU 1."""
    A = _laplacian(30)
    gpu1 = jax.devices("gpu")[1]
    v, o, c = (jax.device_put(a, gpu1) for a in _csr(A, "upper"))
    b = jax.device_put(jnp.ones(A.shape[0]), gpu1)
    t = cudss.analyze(v, o, c, mtype_id="spd", devices=_gpus(0, 1))
    x = cudss.solve(cudss.factorize(t, v), b)
    assert x.devices() == {gpu1}
    ref = np.linalg.solve(A.toarray(), np.ones(A.shape[0]))
    np.testing.assert_allclose(np.asarray(x), ref, rtol=1e-8)

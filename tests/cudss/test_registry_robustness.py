"""Regression tests for the token registry's error, eviction and heal paths.

The fixed races depend on thread timing, so these tests cannot force the
bad interleaving every run. They drive the paths hard from several threads
and check the invariants the fixes guarantee: correct results, no hang,
the cache bound, and no needless eviction.
"""

import dataclasses
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

jax.config.update("jax_enable_x64", True)

from spineax import cudss


def _require_gpu():
    if not jax.devices("gpu"):
        pytest.skip("CUDA device required for cuDSS tests")


def _system(n=60, seed=0):
    """Diagonally dominant symmetric matrix, upper-triangle CSR + dense."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    A = A + A.T + n * np.eye(n)
    mask = np.triu(np.ones((n, n), dtype=bool))
    columns = jnp.asarray(np.nonzero(mask)[1].astype(np.int32))
    offsets = jnp.asarray(
        np.concatenate([[0], np.cumsum(mask.sum(1))]).astype(np.int32)
    )
    return jnp.asarray(A[mask]), offsets, columns, A


def _run_threads(fns, timeout=120):
    """Run fns concurrently (released together); re-raise the first error."""
    errors = []
    start = threading.Barrier(len(fns))

    def wrap(fn):
        def run():
            try:
                start.wait()
                fn()
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        return run

    threads = [threading.Thread(target=wrap(fn)) for fn in fns]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout)
    assert not any(t.is_alive() for t in threads), "threads hung"
    if errors:
        raise errors[0]


def test_error_mid_phase_keeps_entry_usable():
    """A phase that fails halfway (here: a CSR pattern that does not match the
    analyzed one) must release the entry: the next phases run and are correct."""
    _require_gpu()
    values, offsets, columns, A = _system()
    token = cudss.factorize(cudss.analyze(values, offsets, columns), values)
    # same shapes, different pattern content: fingerprint mismatch
    bad = dataclasses.replace(token, columns=jnp.roll(token.columns, 1))
    b = jnp.arange(1.0, A.shape[0] + 1)
    for _ in range(20):
        with pytest.raises(Exception, match="fingerprint"):
            cudss.solve(bad, b).block_until_ready()
        x = cudss.solve(token, b)
        np.testing.assert_allclose(A @ np.asarray(x), b, rtol=1e-10)
    token = cudss.refactorize(token, 2 * values)
    np.testing.assert_allclose(2 * A @ np.asarray(cudss.solve(token, b)), b, rtol=1e-10)


@pytest.mark.parametrize("devices", [None, "mg"])
def test_failed_refactorize_drops_the_factors(devices):
    """refactorize overwrites the factors in place. When cuDSS fails there, the
    old token must rebuild its own state, not solve with what is left. The
    failure here: cuDSS refuses to refactorize a solve_only factorization."""
    _require_gpu()
    if devices == "mg":
        devices = (jax.devices("gpu")[0].local_hardware_id,)
    values, offsets, columns, A = _system()
    b = jnp.arange(1.0, A.shape[0] + 1)
    token = cudss.analyze(values, offsets, columns, solve_only=True, devices=devices)
    token = cudss.factorize(token, values)
    cudss.solve(token, b).block_until_ready()
    # The Python check would refuse too; go past it to reach cuDSS.
    unchecked = dataclasses.replace(token, solve_only=False)
    with pytest.raises(Exception, match="factorization failed"):
        jax.block_until_ready(cudss.refactorize(unchecked, 2 * values))
    before = cudss.rebuild_count()
    x = np.asarray(cudss.solve(token, b))
    np.testing.assert_allclose(A @ x, b, rtol=1e-10)
    assert cudss.rebuild_count() == before + 1
    cudss.release(token)


@pytest.mark.parametrize("devices", [None, "mg"])
def test_failed_solve_drops_the_factors(devices):
    """cuDSS must not be called again on the same data after a failure, so the
    next solve rebuilds. The failure here: a solve without a factorization."""
    _require_gpu()
    if devices == "mg":
        devices = (jax.devices("gpu")[0].local_hardware_id,)
    values, offsets, columns, A = _system()
    b = jnp.arange(1.0, A.shape[0] + 1)
    token = cudss.analyze(values, offsets, columns, devices=devices)
    # The Python check would refuse too; go past it to reach cuDSS.
    unchecked = dataclasses.replace(token, phase="factorized")
    with pytest.raises(Exception, match="solve failed"):
        cudss.solve(unchecked, b).block_until_ready()
    before = cudss.rebuild_count()
    x = np.asarray(cudss.solve(unchecked, b))
    np.testing.assert_allclose(A @ x, b, rtol=1e-10)
    assert cudss.rebuild_count() == before + 1
    cudss.release(unchecked)


@pytest.mark.parametrize("devices", [None, "mg"])
@pytest.mark.parametrize("matching", ["auto", "max_diag_product", "none"])
def test_pattern_buffers_may_go_away(matching, devices):
    """offsets and columns can sit at another address in every call (NumPy
    arrays, vmap, copies between GPUs). For general matrices with matching
    and scaling, cuDSS 1.0 factorizes from the columns it saw at analysis, so
    those must not be freed memory."""
    _require_gpu()
    if devices == "mg":
        devices = (jax.devices("gpu")[0].local_hardware_id,)
    n = 400
    A = sp.random(n, n, 0.02, random_state=0, format="csr") + 5 * sp.identity(n)
    A = sp.csr_matrix(A)
    A.sort_indices()
    values, b = jnp.asarray(A.data), jnp.arange(1.0, n + 1)
    offsets, columns = A.indptr.astype(np.int32), A.indices.astype(np.int32)

    def move_pattern(token):
        old = token.offsets, token.columns
        new = [jax.block_until_ready(jnp.array(np.asarray(a))) for a in old]
        for a in old:
            shape, dtype = a.shape, a.dtype
            a.delete()
            keep.append(jax.block_until_ready(jnp.full(shape, 7, dtype)))
        return dataclasses.replace(token, offsets=new[0], columns=new[1])

    for _ in range(5):
        keep = []
        token = cudss.analyze(
            values,
            jnp.array(offsets),
            jnp.array(columns),
            matching=matching,
            devices=devices,
            mtype_id="general",
            mview_id="full",
        )
        jax.block_until_ready(token.id)
        token = move_pattern(token)
        for scale in (1.0, 2.0):
            step = cudss.factorize if scale == 1.0 else cudss.refactorize
            token = step(token, scale * values)
            jax.block_until_ready(token.id)
            token = move_pattern(token)
            x = np.asarray(cudss.solve(token, b))
            np.testing.assert_allclose(scale * A @ x, b, rtol=1e-9)
        cudss.release(token)


def test_concurrent_eviction(monkeypatch):
    """Threads that keep evicting each other's entries (cache of 1) while
    their GPU work is in flight: evicted entries are destroyed outside the
    registry lock, so nothing hangs, every result is right, and the cache
    stays within its bound, also when an entry is evicted while it is being
    refactorized."""
    _require_gpu()
    monkeypatch.setenv("SPINEAX_FACTOR_CACHE", "1")
    assert cudss.cache_capacity() == 1
    systems = [_system(n=200, seed=s) for s in range(4)]

    def worker(values, offsets, columns, A):
        def run():
            b = jnp.ones(A.shape[0])
            for k in range(10):
                t = cudss.analyze(values, offsets, columns)
                t = cudss.factorize(t, (k + 1) * values)
                x = np.asarray(cudss.solve(t, b))
                np.testing.assert_allclose((k + 1) * A @ x, b, rtol=1e-9)
                t = cudss.refactorize(t, (k + 2) * values)
                assert cudss.registry_size() <= 1
                x = np.asarray(cudss.solve(t, b))
                np.testing.assert_allclose((k + 2) * A @ x, b, rtol=1e-9)

        return run

    _run_threads([worker(*s) for s in systems])
    assert cudss.registry_size() <= 1


def test_concurrent_heal_does_not_evict_others(monkeypatch):
    """Several threads heal the same released id at once. They must not
    insert it twice and so evict another resident entry for nothing."""
    _require_gpu()
    monkeypatch.setenv("SPINEAX_FACTOR_CACHE", "2")
    values, offsets, columns, A = _system(seed=1)
    other_v, other_o, other_c, other_A = _system(seed=2)
    b = jnp.ones(A.shape[0])
    for _ in range(10):
        other = cudss.factorize(cudss.analyze(other_v, other_o, other_c), other_v)
        token = cudss.factorize(cudss.analyze(values, offsets, columns), values)
        cudss.solve(other, b).block_until_ready()  # both resident
        cudss.release(token)

        def heal():
            x = np.asarray(cudss.solve(token, b))
            np.testing.assert_allclose(A @ x, b, rtol=1e-10)

        _run_threads([heal] * 4)
        before = cudss.rebuild_count()
        x = np.asarray(cudss.solve(other, b))  # still resident: no rebuild
        np.testing.assert_allclose(other_A @ x, b, rtol=1e-10)
        assert cudss.rebuild_count() == before
        cudss.release(token)
        cudss.release(other)


def test_concurrent_heal_waits_for_rebuild():
    """The first thread to heal an id publishes the rebuilt entry while it
    still factorizes it. Other threads that find it must wait, not solve
    against a half-built factorization: every solve is correct."""
    _require_gpu()
    values, offsets, columns, A = _system(n=300, seed=3)
    rhs = [
        jnp.asarray(np.random.default_rng(i).standard_normal(A.shape[0]))
        for i in range(6)
    ]
    for _ in range(10):
        token = cudss.factorize(cudss.analyze(values, offsets, columns), values)
        cudss.release(token)

        def solve(b):
            def run():
                x = np.asarray(cudss.solve(token, b))
                np.testing.assert_allclose(A @ x, b, rtol=1e-9, atol=1e-12)

            return run

        _run_threads([solve(b) for b in rhs])
        cudss.release(token)


@pytest.mark.parametrize("ngpu", [1, 2])
def test_solve_while_another_thread_runs_jax(ngpu):
    """The CUDA driver can drop a cudaStreamWaitEvent on XLA's stream while
    another thread launches an XLA command buffer on it
    (https://github.com/openxla/xla/issues/52488). A solve that relied on such
    a wait gave silently wrong results in 1 to 2% of the refined solves here."""
    _require_gpu()
    gpus = jax.devices("gpu")
    if len(gpus) < ngpu:
        pytest.skip(f"needs {ngpu} GPUs")
    devices = (
        {}
        if ngpu == 1
        else {"devices": tuple(g.local_hardware_id for g in gpus[:ngpu])}
    )
    # A sparse general matrix: with the symmetric one the timing hid the bug.
    rng = np.random.default_rng(0)
    n = 80
    A = rng.standard_normal((n, n)) * (rng.random((n, n)) < 0.3) + n * np.eye(n)
    S = sp.csr_matrix(A)
    values = jnp.asarray(S.data)
    offsets, columns = jnp.asarray(S.indptr), jnp.asarray(S.indices)
    token = cudss.analyze(
        values, offsets, columns, mtype_id="general", mview_id="full", **devices
    )
    token = cudss.factorize(token, values)
    # Alternate right-hand sides, so a stale solution is never right by luck.
    rhs = jnp.asarray(rng.standard_normal((8, n)))
    rhs = [(b, np.asarray(b)) for b in rhs]
    refined = jax.jit(lambda t, b: cudss.solve(t, b, ir_nsteps=1))

    @jax.jit
    def command_buffer(x):
        for _ in range(6):
            x = jnp.tanh(x @ x.T) * 0.5 + x * 0.5
        return x

    end = time.monotonic() + 10
    wrong = []

    def solves():
        while time.monotonic() < end:
            for b, b_np in rhs:
                x = np.asarray(refined(token, b))
                if not np.linalg.norm(A @ x - b_np) < 1e-10 * np.linalg.norm(b_np):
                    wrong.append(x)

    def other_jax_work():
        x = jnp.full((32, 32), 0.01)
        while time.monotonic() < end:
            command_buffer(x).block_until_ready()

    _run_threads([solves, other_jax_work])
    assert not wrong, f"{len(wrong)} wrong solves"

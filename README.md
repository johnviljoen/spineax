# Spineax (SParse lINear Solvers in JAX)

This repo integrates existing sparse linear solvers into JAX. I currently 
feature a single GPU-based linear solver (with plans to implement more):
- cuDSS

For those that need sparsity pattern detection for jax jacobians/hessians I also offer this [package](https://github.com/johnviljoen/jax2sympy).

I built this repo as part of a project to GPU-batch solve many IPOPT optimizations in [jaxipm](https://github.com/johnviljoen/jaxipm).

## cuDSS

I expose ***most*** features of cuDSS to JAX with ***zero-copy arrays*** and ***full FFI jit/vmap integration*** including custom batching functionality to expose more information than cuDSS currently supports.

This currently supports:
- ***zero-copies between JAX and cuDSS***
- ***full FFI jit/vmap/grad integration*** ([example](examples/cudss/composability.py))
- ***all*** cuDSS ***datatypes*** (F32, F64, C64, C128) ([example](examples/cudss/datatypes.py))
- ***all*** cuDSS ***solvers*** (general, symmetric, symmetric positive defnite, hermitian, hermitian positive definite) ([example](examples/cudss/solver_types.py))
- ***all*** cuDSS ***outputs*** ([example](examples/cudss/outputs.py), even in the batched case!)
- Batches of ***heterogeneous sparsity patterns***, and even ***heterogeneous sizes***! ([example](examples/cudss/heterogeneous_batch.py))
- ***multi-GPU*** factorizations within one node via cuDSS MG mode ([usage](#multi-gpu))

We have also added a ***new Lineax-based API***, which is now the recommended method of interfacing with spineax ([example](examples/cudss/lineax_solver.py)).

## Multi-GPU

One factorization can be spread over several GPUs of a node (cuDSS MG mode), to solve systems that do not fit on one GPU. List the GPUs with `devices`:

```python
from spineax import cudss

token = cudss.analyze(values, offsets, columns, devices=(0, 3))
token = cudss.factorize(token, values)
x = cudss.solve(token, b)

solver = cudss.CuDSS(devices=(0, 3))  # the same through Lineax
```

- The matrix, right-hand side and solution stay on the GPU they are on, which must be in `devices`. cuDSS spreads the factors and the work.
- `devices=(0,)` runs MG mode on a single GPU, to try the code on a one-GPU machine. Leaving out `devices` does not mean all GPUs: it selects the plain single-GPU mode, on the GPU that holds the arrays.
- Set `XLA_PYTHON_CLIENT_PREALLOCATE=false`, otherwise JAX reserves most of the memory on every GPU and leaves little for cuDSS.
- The `colamd` and `btf_colamd` reorderings are not supported. With `amd` and `none` on several GPUs, the solution can be wrong when another GPU in `devices` is busy, so spineax gives a warning. The default reordering avoids this for normal systems.

# Installation

Requirements:
* An NVIDIA GPU of **Turing generation (compute capability 7.5) or newer**
* **CUDA 13**
* **cuDSS 1.0 or newer**
* **Python 3.12 or newer**
* Linux x86-64 only

pip:
```bash
pip install spineax
```

uv:
```bash
uv pip install spineax
```

> Using a uv-managed project instead? Just `uv add spineax`.


# Citation

```
@article{viljoen2026scaling,
  title={Scaling Nonlinear Optimization: Many Problems One GPU},
  author={Viljoen, John and Haffner, Johanna and Tomizuka, Masayoshi and Mehr, Negar},
  journal={arXiv preprint arXiv:2606.26341},
  year={2026}
}
```




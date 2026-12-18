# JAX in one page, and where it bites

A companion to the talk *From NumPy to a model you can serve*.

- **New to JAX?** Read parts 1–4. They explain everything the notebook uses.
- **Already use JAX?** Skip to part 5 (pitfalls) and part 7 (beyond one laptop).

Every code example here was run on JAX 0.12.1 (CPU). Outputs shown are what that version printed.

---

## 1. What JAX is

JAX is **NumPy, plus functions that transform your functions.**

```python
import jax, jax.numpy as jnp

jnp.sin(jnp.arange(3.0))          # looks and acts like NumPy
```

The NumPy part runs on CPU, GPU or TPU without code changes. The transformations are what
make it worth learning:

| Transformation | What you give it | What you get back |
|---|---|---|
| `jax.grad(f)` | a function returning a number | a function returning its gradient |
| `jax.jit(f)` | a function | the same function, compiled for speed |
| `jax.vmap(f)` | a function for **one** example | the same function for a **batch** |

They compose: `jax.jit(jax.vmap(jax.grad(f)))` is ordinary JAX code.

**The one rule:** write *pure functions*. Same inputs, same outputs, no hidden state, no
changing things outside the function. In return, JAX can safely trace, compile, batch and
differentiate them. Most JAX surprises (part 5) come from breaking this rule without noticing.

---

## 2. `jit`: compile once, run fast

### What happens when you call a jitted function

```
first call with a new shape ──▶ trace ──▶ jaxpr ──▶ XLA compiles ──▶ run   (slow, once)
later calls, same shape     ──────────────────────────────────────▶ run   (fast)
```

1. **Trace.** JAX runs your Python once with stand-in values called *tracers*. Tracers
   know the shape and dtype but not the actual numbers. Every operation gets recorded.
2. **jaxpr.** The record becomes a small program. You can look at it:
   ```python
   jax.make_jaxpr(lambda x: jnp.sin(x) * 2)(1.0)
   # { lambda ; a:f32[]. let b:f32[] = sin a; c:f32[] = mul b 2.0:f32[] in (c,) }
   ```
3. **Compile.** XLA turns that program into fast machine code, fusing operations
   together.
4. **Cache.** The compiled version is stored under the input **shapes, dtypes and static
   arguments**. A new shape means a new trace and compile.

### What it buys you

- **No Python overhead per operation.** The whole function runs as one compiled program.
- **Fusion.** `relu(x @ W + b)` becomes one pass over memory instead of three.

In the notebook, `train_step` is jitted. That's most of the speed-up from 1.53 s down to
176 ms in the README results.

### What it costs

- **Compile time**, once per new input shape. Time it separately from the work (section 5 of the notebook).
- **Rules about what can be traced.** See part 5.

### Jit the big thing, not the small things

Jit the whole training step or the whole forward pass. Jitting tiny helpers one by one
still pays a dispatch cost per call. Functions called *inside* a jitted function are
compiled together with it automatically.

### Static arguments

Some arguments decide the *shape* of the work, like "repeat n times". They must be known at
compile time. Mark them as static:

```python
from functools import partial

@partial(jax.jit, static_argnames="n")
def repeat(x, n):
    return jnp.tile(x, n)

repeat(jnp.ones(2), n=3).shape      # (6,)
```

Each new value of a static argument triggers a new compile, so keep them to a few values.

---

## 3. `vmap`: write it for one, run it for many

Write the function for a **single** example, then let `vmap` add the batch dimension:

```python
def loss_one(p, x, y):                       # x: one document, y: one label
    h = jax.nn.relu(x @ p["W1"] + p["b1"])
    return -jax.nn.log_softmax(h @ p["W2"] + p["b2"])[y]

batch_loss = jax.vmap(loss_one, in_axes=(None, 0, 0))   # same p, batch of x and y
```

`in_axes` says, for each argument, which axis is the batch. `None` means "don't batch this
one, share it". That's how the notebook trains: the loss is written for one document, and
`vmap` makes it work on 64 at once.

**Why not just write the batched version by hand?** Often you can. `vmap` matters when
batching by hand is awkward or error-prone:

- **Per-example gradients:** `jax.vmap(jax.grad(loss_one), in_axes=(None, 0, 0))`
  gives one gradient per document. That's hard to write by hand. (Exercise 7.)
- **Many models at once:** `vmap` over the *parameters* trains an ensemble in one call.
  (Exercise 9.)
- **Nesting:** `vmap(vmap(f))` batches over two axes without index gymnastics.

`vmap` doesn't use a Python loop. It rewrites the function to work on whole arrays, so it's
as fast as hand-written batched code.

---

## 4. The other pieces the notebook uses

### `grad`, `value_and_grad`, `has_aux`

```python
jax.grad(f)                          # gradient only
jax.value_and_grad(f)                # (loss, gradient) in one pass; usually what you want
jax.value_and_grad(f, has_aux=True)  # f returns (loss, extras); extras pass through untouched
```

By default the gradient is with respect to the first argument. Change that with `argnums=`.

### Pytrees: parameters as plain dicts

JAX works on nested dicts, lists and tuples of arrays, called **pytrees**. That's why the
notebook's model is a plain `dict` and needs no framework:

```python
grads = jax.grad(batch_loss)(params, xb, yb)    # same dict shape as params
params = jax.tree_util.tree_map(lambda w, g: w - lr * g, params, grads)
```

### Random numbers: explicit keys

JAX has no hidden global random state. You pass a key and split it:

```python
key = jax.random.key(0)
k1, k2 = jax.random.split(key)
w = jax.random.normal(k1, (4096, 64))
```

The same key always gives the same numbers. That's what makes runs reproducible, and it's
pitfall 9 if you forget to split.

### Loops and branches inside `jit`

| You want | In plain Python | Inside `jit` |
|---|---|---|
| if/else on a **value** | `if x > 0:` | `jax.lax.cond(x > 0, f, g, x)` or `jnp.where(x > 0, a, b)` |
| fixed-count loop | `for i in range(n):` | `jax.lax.fori_loop(0, n, body, init)` |
| loop that carries state and collects outputs | `for batch in batches:` | `jax.lax.scan(step, init, xs)` |
| loop until a condition | `while cond:` | `jax.lax.while_loop(cond, body, init)` |

A Python `if` or `for` on **shapes or static values** is fine inside `jit`. It only
breaks when it depends on the *values* inside arrays (pitfall 4).

---

## 5. Pitfalls

Each one: what you see, why it happens, and the fix.

### Timing and performance

**1. Your JAX timings look impossibly fast.**
JAX dispatches work asynchronously, so the call returns before the work is done.
Fix: `jax.block_until_ready(result)` before stopping the clock. The notebook's `timeit`
does this for every measurement.

**2. The first call is slow, so JAX looks slow.**
That first call includes tracing and compiling.
Fix: run once to warm up, then time. Report compile time separately, as section 5 does.

**3. It keeps recompiling.**
Every new input shape is a new compile. Feeding batches of 1, 2, 3… 10 documents
compiles 10 times.
Fix: pad to a few fixed sizes. The notebook's `classify()` always pads to batches of 256.
To check, use `with jax.log_compiles():`, which logs every compile. (Exercise 5.)

**4. Pulling results out one at a time is slow.**
`[int(i) for i in jax_array]` copies from the device once per element.
Fix: `np.asarray(jax_array)` once, then loop over the NumPy array. In testing, this change
(together with pitfall 3's fix) took the notebook's tool from 0.68 s to 0.15 s for 5,000
documents.

**5. A Python loop inside `jit` takes forever to compile.**
`jit` unrolls Python loops: 1,000 iterations become 1,000 copies of the code.
Fix: `jax.lax.fori_loop` or `jax.lax.scan`. (Exercise 6.)

### Tracing rules

**6. `TracerBoolConversionError` on an `if`.**
```python
@jax.jit
def f(x):
    if x > 0:        # x is a tracer: its value isn't known while tracing
        return x
    return -x
f(1.0)               # TracerBoolConversionError
```
Fix: `jnp.where(x > 0, x, -x)` or `jax.lax.cond`. Or, if the condition really is fixed,
make that argument static.

**7. `print` inside `jit` prints a tracer, and only once.**
```python
@jax.jit
def g(x):
    print("python print:", x)              # runs at trace time only: JitTracer(~float32[])
    jax.debug.print("debug.print: {}", x)  # runs every call, with real values
    return x * 2
```
Python side effects (printing, appending to a list, writing a file) happen **while
tracing**, not on every call. Fix: `jax.debug.print` for printing, and keep other side
effects outside jitted functions.

**8. A global variable changes, but the jitted function doesn't notice.**
```python
scale = 2.0
@jax.jit
def k(x): return x * scale
k(1.0)          # 2.0
scale = 10.0
k(1.0)          # still 2.0: scale was baked in as a constant when it compiled
```
Fix: pass it as an argument. Pure functions, again.

**9. `TypeError` when a number decides a shape.**
`jax.jit(lambda x, n: jnp.tile(x, n))(x, 3)` fails because `n` is a tracer.
Fix: `static_argnames="n"` (part 2).

**10. `TracerArrayConversionError` from NumPy inside `jit`.**
`np.asarray(x)` or other plain-NumPy calls on a tracer fail.
Fix: use `jnp` inside jitted code, and NumPy only outside it.

### Arrays and numbers

**11. `x[0] = 1` raises `TypeError`.**
JAX arrays can't be changed in place.
Fix: `x = x.at[0].set(1)`, or `.add()`, `.mul()` and so on. Each returns a new array. Under
`jit`, XLA usually turns this into an in-place update anyway.

**12. Out-of-range indexing doesn't raise an error.**
```python
x = jnp.arange(5.0)
x[10]                 # 4.0: clamped to the last element, no error
x.at[10].set(99.0)    # [0. 1. 2. 3. 4.]: the update is silently dropped
```
Fix: check your indices yourself, especially in hand-written data code.

**13. Everything is `float32`.**
JAX uses 32-bit floats by default, even if you pass in a `float64` NumPy array.
That's usually what you want on GPUs and TPUs. If you need 64-bit, run
`jax.config.update("jax_enable_x64", True)` at startup, before creating any arrays.

**14. Reusing a random key.**
`jax.random.normal(key)` twice with the same key gives the **same** number twice.
Fix: `jax.random.split` and use each key once.

### Hardware

**15. JAX takes most of your GPU memory as soon as it starts.**
The JAX docs say that <q>JAX will preallocate 75% of the total GPU memory when the first
JAX operation is run.</q> That's a surprise if you share the GPU with another process.
Fix: set `XLA_PYTHON_CLIENT_PREALLOCATE=false` before importing JAX, or set
`XLA_PYTHON_CLIENT_MEM_FRACTION` to a smaller fraction.
[GPU memory allocation docs](https://docs.jax.dev/en/latest/gpu_memory_allocation.html)

---

## 6. Debugging toolkit

| Tool | Use it when |
|---|---|
| `jax.debug.print("{}", x)` | you need real values from inside `jit` |
| `with jax.disable_jit():` | you want ordinary Python, a debugger and normal prints |
| `jax.make_jaxpr(f)(x)` | you want to see what JAX actually traced |
| `with jax.log_compiles():` | you suspect recompiling |
| `jax.config.update("jax_debug_nans", True)` | a NaN appears and you want the line that made it (it raises `FloatingPointError`) |
| `jax.block_until_ready(x)` | you're timing anything |

---

## 7. Beyond one laptop (for those who already use JAX)

The talk stays on one machine on purpose, but the same code scales up. Pointers:

- **Ahead-of-time compile:** `jax.jit(f).lower(x).compile()` compiles without running.
  `.cost_analysis()` on the result gives XLA's estimate of flops and bytes accessed. That's
  useful for capacity planning before you deploy.
- **Buffer donation:** `jax.jit(f, donate_argnums=0)` lets XLA reuse an input's memory
  for the output. This matters for big parameters on GPU and TPU.
- **Memory for big models:** `jax.checkpoint` (also called remat) recomputes activations
  in the backward pass instead of storing them, trading compute for memory.
- **Several devices:** `jax.make_mesh` and `jax.sharding.NamedSharding` spread arrays across
  devices. `jit` then compiles one program that runs across all of them. The model code
  barely changes.
- **Custom kernels:** when XLA's fusion isn't enough, Pallas lets you write your own
  GPU and TPU kernels from Python.

---

## 8. When JAX is the wrong tool

- **Tiny, one-off work.** If it runs once in milliseconds, compile time is pure overhead.
  NumPy is fine.
- **Shapes that change on every call**, and you can't pad or bucket them. You'll recompile
  constantly.
- **Lots of Python-side logic per step**, like dynamic data structures or string handling.
  Keep that outside JAX and hand JAX the arrays.
- **You need a big pre-built model ecosystem today.** PyTorch has more of it. JAX shines
  when you own the math and want it fast and transformable.

And from the talk itself: if you need reasoning, writing or judgement, call Gemini. If you
need the same narrow decision thousands of times a day, that's where a small JAX model pays
off.

---

**Further reading:** the official docs at [docs.jax.dev](https://docs.jax.dev), especially
the page titled "🔪 JAX - The Sharp Bits 🔪", which goes deeper on part 5.

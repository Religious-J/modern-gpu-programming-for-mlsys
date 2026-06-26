# Modern GPU Programming For MLSys

This book teaches modern GPU kernel programming as a progression: **understand the
GPU hardware → learn to program it → write state-of-the-art kernels.** It treats
the Blackwell-class GPU — its memory hierarchy and Tensor Memory, its tensor-core and
asynchronous data-movement engines, warpgroups and clusters — as the real subject. The
vehicle is **TIRx** (Tensor IR neXt), a Python DSL for writing GPU kernels at the IR level.

📖 **Read it online: <https://mlc.ai/modern-gpu-programming-for-mlsys/>**

> **中文版**：本书提供中英双语。中文版位于 <https://mlc.ai/modern-gpu-programming-for-mlsys/zh/>，
> 页面右上角的语言切换按钮可在中英文之间跳转。中文翻译保留 GEMM、TMA、MMA、TMEM、warp、CTA
> 等技术术语的英文原文。源文件在 `zh/` 目录下，与英文版镜像并存。

## What's inside

- **Part I — Understanding the GPU.** Execution and memory model, the performance model
  (roofline, overlap), a deep dive into data layout, the memory and compute engines (TMA,
  Tensor Memory, Tensor Cores), asynchronous coordination, and advanced scheduling (CLC).
- **Part II — Programming a GPU with TIRx.** An introduction to TIRx through one runnable
  single-MMA GEMM — scope, layout, and dispatch, and how compilation works — plus the tensor
  layout model (`TileLayout`, named axes, swizzle).
- **Part III — GEMM: Tiled to SOTA.** A tiled GEMM built up through TMA pipelining,
  persistent scheduling, warp specialization, and 2-CTA clusters.
- **Part IV — Flash Attention 4.** A complete attention kernel built from the Part III techniques:
  two MMAs with softmax between them, online-softmax rescaling, causal masking, and GQA.
- **Reference.** TIRx language reference and compiler internals.

## Build the book locally

The book is a [Sphinx](https://www.sphinx-doc.org/) site (Markdown/MyST + reStructuredText)
published in two editions — English at the site root and Chinese under `zh/`. Both share the
same `conf.py`, `static/`, `_extra/`, and `img/`; the Chinese sources live in `zh/` and mirror
the English tree so every relative asset path resolves identically.

```bash
pip install -r requirements-docs.txt

# English edition → _build/en (serves at /)
sphinx-build -b html -c . . _build/en

# Chinese edition → _build/zh (serves at /zh/)
sphinx-build -b html -c . zh/ _build/zh
```

Add `-W --keep-going` to treat warnings as errors (as CI does). `zh/` is excluded from the
English build via `exclude_patterns` in `conf.py`, so the two builds are independent.

### Preview

Merge the two editions into one site tree, then serve it:

```bash
mkdir -p _build/site/zh
cp -r _build/en/. _build/site/
cp -r _build/zh/. _build/site/zh/
python -m http.server -d _build/site 8000
```

Open <http://localhost:8000> for English and <http://localhost:8000/zh/> for Chinese. The
language-switch button in the page header toggles between the two. On a remote machine the
server runs there, so forward the port — `ssh -L 8000:localhost:8000 user@your-server` — then
open the URL locally. (VS Code Remote SSH auto-forwards it.)

## Running the kernels (requires a Blackwell GPU)

The kernels in this book target Blackwell (`sm_100a`), so running them needs a Blackwell GPU
(such as a B200), the TIRx compiler, and a CUDA build of PyTorch.

**1. Install the TIRx compiler.** It ships as the `tvm.tirx` module of the Apache TVM wheel:

```bash
pip install apache-tvm
```

Verify:

```bash
python -c "import tvm, tvm.tirx; print(tvm.__version__)"
```

**2. Install PyTorch** with a CUDA build matching your GPU (used for the example inputs and the
reference checks) — see <https://pytorch.org>.

**3. (Optional) the reference kernels.** The full GEMM and Flash Attention 4 kernels live in the
companion `tirx-kernels` package (`pip install -e .` from a checkout); run them with, e.g.,
`python -m tirx_kernels.test --kernel fp16_bf16_gemm`.

TIRx parses kernel source via Python source inspection, so examples should live in a file
or notebook cell rather than inside `python -c`.

## Deployment

Every push to `main` is built and published automatically by GitHub Actions
(`.github/workflows/build_deploy.yaml`). The workflow builds both editions and merges them
into a single site — English at the root and Chinese under `zh/` — published to
<https://mlc.ai/modern-gpu-programming-for-mlsys/> (English) and
<https://mlc.ai/modern-gpu-programming-for-mlsys/zh/> (Chinese).

### Translating content

The Chinese edition is maintained as parallel source files under `zh/`, not via gettext, so
each page can be edited and reviewed directly. To translate a new or updated page:

1. Mirror the English path under `zh/` (e.g. `chapter_x/index.md` → `zh/chapter_x/index.md`).
2. Translate the prose, keeping all MyST/RST syntax, code, math, and asset paths
   (`../img/…`, `../demo/…`) byte-for-byte identical. GPU terms (GEMM, TMA, MMA, TMEM, warp,
   CTA, swizzle, …) stay in English.
3. If a heading is reached via a `(#slug)` link, add an explicit anchor
   (`(slug)=` above the heading) so the link survives the translated title.
4. Rebuild the Chinese edition with `-W --keep-going` to catch any RST/MyST regressions
   (RST inline markup next to CJK characters is the common pitfall — keep a space between
   `**…**` / `` ``…`` `` and adjacent CJK).

# Vendored source snapshot provenance

Snapshot date: 2026-11-24.

The repository root manages this source snapshot. All retained
third-party source trees are ordinary directories, including the local 310B1
compatibility changes. Upstream commit IDs below identify the base of this
snapshot; they are not submodule pointers and do not require separate clones.

Do not add Git metadata below `tilelang-ascend/`: `.git` directories, `.git`
files and `.gitmodules` are ignored by the outer repository.

## TileLang and direct Ascend dependencies

| Vendored path | Upstream | Base commit | Local state |
|---|---|---|---|
| `tilelang-ascend/` | https://github.com/tile-ai/tilelang-ascend.git | `ce41146309e43fdd2d8f492f33bc469ed2a2b6e2` | `ascendc_pto`; M300/CANN compiler, runtime and upstream example changes, single-repository build changes |
| `tilelang-ascend/3rdparty/tvm/` | https://github.com/TileLang/tvm.git | `c2921fdaf795b1103d21abc962e83a209c7258d7` | Dynamic-slice and backtrace fixes, plus explicit [`RTLD_LOCAL`](3rdparty/tvm/python/tvm/_ffi/base.py#L69) loading to keep TVM symbols out of CANN's global symbol lookup (`68718432`) |
| `tilelang-ascend/3rdparty/catlass/` | https://gitcode.com/cann/catlass.git | `6c0a3242b2effd861ac91aab1999f2226b643614` | Three clang-15 bisheng compatibility fixes already present |
| `tilelang-ascend/3rdparty/pto-isa/` | https://gitcode.com/cann/pto-isa.git | `682771db273272a5c34332c790c445106d34dbb6` | Unmodified base snapshot |
| `tilelang-ascend/3rdparty/shmem/` | https://gitcode.com/cann/shmem | `157eecf7d2102c7282269db55e54362e90dbac7b` | Unmodified base snapshot; not used by the verified example |

## TVM dependencies used by the build

| Vendored path | Upstream | Base commit |
|---|---|---|
| `tilelang-ascend/3rdparty/tvm/3rdparty/dlpack/` | https://github.com/dmlc/dlpack.git | `e2bdd3bee8cb6501558042633fa59144cc8b7f5f` |
| `tilelang-ascend/3rdparty/tvm/3rdparty/rang/` | https://github.com/agauniyal/rang.git | `cabe04d6d6b05356fa8f9741704924788f0dd762` |
| `tilelang-ascend/3rdparty/tvm/3rdparty/dmlc-core/` | https://github.com/dmlc/dmlc-core.git | `09511cf9fe5ff103900a5eafb50870dc84cc17c8` |
| `tilelang-ascend/3rdparty/tvm/3rdparty/libbacktrace/` | https://github.com/tlc-pack/libbacktrace.git | `08f7c7e69f8ea61a0c4151359bc8023be8e9217b` |

## catlass test dependency

| Vendored path | Upstream | Base commit |
|---|---|---|
| `tilelang-ascend/3rdparty/catlass/3rdparty/googletest/` | https://gitcode.com/GitHub_Trending/go/googletest.git | `f8d7d77c06936315286eb55f8de22cd23c188571` |

## Dependencies intentionally not fabricated

The following directories were empty in the original working tree. They remain
empty and are not part of this source commit. They are not needed for the
verified Ascend-only elementwise example; enabling the corresponding upstream
backend or catlass DSL test workflow may require them.

- `tilelang-ascend/3rdparty/cutlass/`: NVIDIA/cutlass, base pointer `afa1772203677c5118fcd82537a9c8fefbcc7008`.
- `tilelang-ascend/3rdparty/composable_kernel/`: ROCm/composable_kernel, base pointer `1c45ca35dd5c215e0c1db1f40f01556f467f52a8`.
- `tilelang-ascend/3rdparty/catlass/python/tla_dsl/3rdparty/AscendNPU-IR/`: https://gitcode.com/Ascend/AscendNPU-IR.git; large optional catlass DSL dependency.
- Other empty TVM optional-backend directories: `vta-hw`, `cutlass`, `OpenCL-Headers`, `cnpy`, `cutlass_fpA_intB_gemm`, `libflash_attn`, `flashinfer`, `composable_kernel`.

## Change provenance and updates

- The [310B1 adaptation notes](../ascend310b/docs/02-交付产物.md) list the compatibility edits. The [board directory](../ascend310b/README.md) contains the environment scripts, standalone examples and verification records.
- The [repository overview](../README.md) links to the Qwen inference tasks and their shared projection code under `models/`.
- `tilelang-ascend/3rdparty/patches/` retains the two TVM patches as historical
  provenance only. Build entry points no longer apply them: their changes are
  already in the vendored source.
- Source comparison against an upstream commit is possible with a separate
  upstream clone and `diff`; nested Git history is deliberately not included.
- To update a dependency, replace its source tree deliberately, merge the
  documented local changes, update this manifest, and run the relevant test.
  Do not run `git submodule update` against this single-repository snapshot.

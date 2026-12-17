# TVM source patches (provenance)

These patches record the two local changes on top of the TVM base commit listed
in `../../VENDORED_SOURCES.md`. **Both changes are already present in the
vendored `../tvm/` source.** They are documentation of the delta, not a build
step: `setup.py`, `install_ascend.sh`, and `build_wheel_ascend.sh` deliberately
do not apply them again.

## Patches

- **`tvm_slice_step_fix.patch`** — `Buffer.__getitem__` treats an explicit unit
  step (`a:b:1`) the same as no step, so a runtime-dynamic slice such as
  `buf[0, 0:idx]` takes the `BufferRegion` path instead of the `Ramp` path (whose
  `int(lanes)` requires a compile-time-constant length and crashes on a dynamic
  `idx`). The TVMScript evaluator auto-fills `step=1` for sliced call arguments,
  which is what triggers the crash without this fix. Fixes dynamic `T.tile.fill`
  (issue #1207). Upstream TVM fixed the same thing in a large refactor that cannot
  be cherry-picked into the pinned commit.
- **`tvm_backtrace_symbol_name_length.patch`** — `BacktraceSyminfoCallback`
  builds the demangling input from the NUL-terminated `symname` instead of
  `std::string(symname, symsize)`. libbacktrace's `symsize` is the size of the
  code symbol, not the length of its name, so the old code read past the name
  and could run off the end of the mapped string table, turning an expected
  `ICHECK` / `InternalError` into a SIGSEGV while its backtrace was being
  built. Upstream TVM's new FFI (apache/tvm #17920, now apache/tvm-ffi) no
  longer uses `symsize` here, but that code arrives only with the FFI migration
  and cannot be cherry-picked into the pinned commit.

## Updating vendored TVM

Update the source in `../tvm/` and the base commit in `../../VENDORED_SOURCES.md`
together. Compare against a separate clone of the exact upstream base commit to
regenerate these reference patches; do not initialize a nested Git repository
here or run `git submodule update`.

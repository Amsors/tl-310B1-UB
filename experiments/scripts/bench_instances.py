"""Cross weight copies with independently loaded copies of the same JIT binaries."""

from hashlib import sha256
from itertools import product
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from bench_ablation import (
    Switchboard,
    check_switches,
    main,
    measure_switches,
    natural_inputs,
    reference,
)
from common import Records, board

CASES = {"bert": ["full", "15/8"], "rn": ["dog1", "astronaut"]}
PLANS = {
    "bert": ["linear", "inplace", "inplace@5120"],
    "rn": ["linear", "inplace", "inplace@40960"],
}
# Each label encodes a policy, a weight copy and a library set. The echo is
# an exact alias of the baseline, included to measure back-to-back variation.
ARMS = {f"p{p}w{w}d{d}": (p, w, d) for p, w, d in product(range(3), range(2), range(3))}
ARMS["echo"] = (0, 0, 0)


def copy_libraries(kernel, folder, ordinal, records):
    adapter = kernel.adapter
    original = Path(adapter.lib._name)
    source = kernel.get_kernel_source()
    variants = [kernel]
    digests = [sha256(original.read_bytes()).hexdigest()]
    for idx in (1, 2):
        path = folder / f"kernel-{ordinal}-{idx}.so"
        shutil.copyfile(original, path)
        digests.append(sha256(path.read_bytes()).hexdigest())
        assert digests[0] == digests[-1]
        clone = type(kernel).from_database(
            func=kernel.prim_func,
            kernel_global_source=source,
            kernel_lib_path=str(path.resolve()),
            params=adapter.params,
            target=kernel.target,
            target_host=kernel.target_host,
            platform=kernel.platform,
            out_idx=list(adapter.result_idx),
            workspace_idx=list(adapter.workspace_idx),
            auto_gm_idx=list(adapter.auto_gm_idx),
            execution_backend=kernel.execution_backend,
            pass_configs=kernel.pass_configs,
            compile_flags=kernel.compile_flags,
        )
        assert source == clone.get_kernel_source()
        variants.append(clone)
    distinct = len({k.adapter.lib._handle for k in variants})
    assert distinct == 3
    records.add(
        "loads",
        source_sha256=sha256(source.encode()).hexdigest(),
        library_sha256=digests,
        distinct=distinct,
    )
    return variants


def resident_weights(model):
    import torch

    digest = sha256()
    addresses = set()
    stats = {"bytes": 0, "tensors": 0}

    def walk(item, name):
        if isinstance(item, torch.Tensor):
            assert item.device.type == "npu"
            addresses.add(item.untyped_storage().data_ptr())
            value = item.cpu().contiguous().numpy()
            digest.update(str((name, str(value.dtype), value.shape)).encode())
            digest.update(value.tobytes())
            stats["tensors"] += 1
            stats["bytes"] += value.nbytes
        elif isinstance(item, (tuple, list)):
            for i, v in enumerate(item):
                walk(v, f"{name}[{i}]")
        elif isinstance(item, dict):
            for i, v in item.items():
                walk(v, f"{name}[{i}]")
        elif type(item).__module__.startswith("ub_transfer."):
            for key, v in vars(item).items():
                walk(v, f"{name}.{key}")

    walk(model, "model")
    assert addresses and 0 not in addresses
    return dict(**stats, sha256=digest.hexdigest()), addresses


def run(args):
    import torch_npu  # noqa: F401

    from bench_transfer import ASSETS, bert_cases, resnet_cases

    arch = args.arch
    _, all_outputs, _ = reference(args.output.parent, arch)
    outputs = {name: all_outputs[name] for name in CASES[arch]}
    cases, build, _ = bert_cases(ASSETS) if arch == "bert" else resnet_cases(ASSETS, 8)
    inputs = {c.name: c.inputs for c in cases if c.name in outputs}
    if arch == "bert":
        inputs.update(natural_inputs(ASSETS, outputs))
    assert list(inputs) == CASES[arch]
    records = Records(args.output)
    records.add(
        "run",
        experiment="instances",
        arch=arch,
        plans=PLANS[arch],
        policies=list(ARMS),
        cases=list(inputs),
        repeats=args.repeats,
        warmups=args.warmups,
        seed=args.seed,
        **board(),
    )
    switches = Switchboard(arch, records, PLANS[arch])
    models = [build(switches) for _ in range(2)]
    a, ptrs = resident_weights(models[0])
    b, others = resident_weights(models[1])
    assert a == b and ptrs.isdisjoint(others)
    records.add("weights", copies=[a, b], disjoint=True)
    with TemporaryDirectory(dir=args.output.parent) as folder:
        cache = {}
        choices = []
        for slot, kernels, _ in switches.slots:
            for kernel in kernels:
                if id(kernel) not in cache:
                    cache[id(kernel)] = copy_libraries(kernel, Path(folder), len(cache), records)
            choices.append((slot, [cache[id(k)] for k in kernels]))

        def choose(arm):
            policy, weight, load = ARMS[arm]
            for slot, variants in choices:
                slot[0] = variants[policy][load]
            return models[weight]

        measure_switches(args, records, inputs, outputs, list(ARMS), choose)


def effects(times, cases, repeats, plans):
    """Pair within each round, matching all other factors and both inputs."""
    from audit_round2 import paired_ms

    def mean(policy, weight=None, load=None):
        labels = [
            k
            for k, (p, w, d) in ARMS.items()
            if k != "echo"
            and p == policy
            and (weight is None or w == weight)
            and (load is None or d == load)
        ]
        return {
            i: sum(times[i, c, label] for label in labels for c in cases)
            / (len(labels) * len(cases))
            for i in range(1, repeats + 1)
        }

    alias = {i: sum(times[i, c, "echo"] for c in cases) / len(cases) for i in range(1, repeats + 1)}
    results = {"echo": paired_ms(alias, mean(0, 0, 0)), "policies": {}}
    for i, plan in enumerate(plans):
        start = mean(i, load=0)
        results["policies"][plan] = dict(
            w1_vs_w0=paired_ms(mean(i, weight=1), mean(i, weight=0)),
            d1_vs_d0=paired_ms(mean(i, load=1), start),
            d2_vs_d0=paired_ms(mean(i, load=2), start),
            by_load=[paired_ms(mean(i, load=d), mean(max(0, i - 1), load=d)) for d in range(3)],
            vs_previous=paired_ms(mean(i), mean(max(0, i - 1))),
            vs_linear=paired_ms(mean(i), mean(0)),
        )
    return results


def check_copies(rows, expected):
    (weights,) = [r for r in rows if r["kind"] == "weights"]
    a, b = weights["copies"]
    assert weights["disjoint"] is True and a == b and a["tensors"] > 0 and a["bytes"] > 0
    assert re.fullmatch("[0-9a-f]{64}", a["sha256"])
    loads = [r for r in rows if r["kind"] == "loads"]
    sources = {r["source_sha256"] for r in expected}
    assert len(loads) == len(sources) and {r["source_sha256"] for r in loads} == sources
    for r in loads:
        x, y, z = r["library_sha256"]
        assert re.fullmatch("[0-9a-f]{64}", x) and x == y == z and r["distinct"] == 3
    return a, len(loads)


def summarize(root, rows):
    meta = rows[0]
    arch = meta["arch"]
    _, all_outputs, expected = reference(root, arch)
    assert meta["cases"] == CASES[arch] and meta["plans"] == PLANS[arch]
    outputs = {name: all_outputs[name] for name in CASES[arch]}
    expected = [r for r in expected if r["policy"] in PLANS[arch]]
    weights, loads = check_copies(rows, expected)
    standard = [r for r in rows if r["kind"] not in ("weights", "loads")]
    _, times = check_switches(standard, outputs, expected, list(ARMS), PLANS[arch])
    return dict(
        weights=weights,
        distinct_libraries=loads,
        checks=len(outputs) * len(ARMS),
        requests=len(outputs) * len(ARMS) * meta["repeats"],
        effects=effects(times, CASES[arch], meta["repeats"], PLANS[arch]),
    )


if __name__ == "__main__":
    main(run, __doc__)

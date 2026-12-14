"""Replay audit for ``convert --validate_level 3``: Macadam's ``scripts/replay_audit.py --fix`` without Macadam.

``replay_audit.c`` ports the simulator code that script runs. The system C compiler builds it on first use into a
shared library cached under ``$XDG_CACHE_HOME/123drive``.
"""

import ctypes
import functools
import hashlib
import json
import os
import pathlib
import subprocess
import tempfile

import joblib

from bin_factory import serialize
from bin_factory.log_context import log


KINDS = ("collision", "offroad", "red_light", "stop_sign", "removed_at_reset")
EGO_ID = 0
# A clean split drops the scenes whose ego has one of these events; ego stop-sign events stay, as in nuplan/val_clean
EGO_DROP_KINDS = ("collision", "offroad", "red_light")
MAX_FIX_PASSES = 10
_SOURCE = pathlib.Path(__file__).with_name("replay_audit.c")
# Macadam's float flags: no FMA contraction, so results match the simulator bit for bit
_CFLAGS = ("-O2", "-shared", "-fPIC", "-ffp-contract=off", "-fno-math-errno")


@functools.cache
def _library() -> ctypes.CDLL:
    source = _SOURCE.read_bytes()
    digest = hashlib.sha256(source + " ".join(_CFLAGS).encode()).hexdigest()[:16]
    cache_dir = pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache")) / "123drive"
    library_path = cache_dir / f"replay_audit-{digest}.so"
    if not library_path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache_dir) as build_dir:
            built = pathlib.Path(build_dir) / library_path.name
            compiler = os.environ.get("CC", "cc")
            subprocess.run([compiler, *_CFLAGS, "-o", str(built), str(_SOURCE), "-lm"], check=True)
            built.replace(library_path)
    library = ctypes.CDLL(str(library_path))
    library.audit_binary.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    library.audit_binary.restype = ctypes.c_int
    return library


def audit(path: str) -> dict:
    """Replay one binary and return its replayed agent count and each agent's first event of each kind.

    A binary whose ego is not valid at the first replayed step, or that has no vehicle with a route, replays no agent.
    """
    data = pathlib.Path(path).read_bytes()
    active = ctypes.c_int()
    capacity = 1024
    while True:
        events = (ctypes.c_int32 * (3 * capacity))()
        count = _library().audit_binary(data, len(data), events, capacity, ctypes.byref(active))
        if count == -2:
            raise ValueError(f"{path}: Macadam cannot load this binary")
        if count <= capacity:
            break
        capacity = count
    rows = [events[3 * index : 3 * index + 3] for index in range(max(count, 0))]
    return {
        "path": path,
        "active": active.value,
        "events": [{"id": agent_id, "kind": KINDS[kind], "step": step} for agent_id, kind, step in rows],
    }


def audit_and_fix(paths: list[str], workers: int) -> list[dict]:
    """Audit the binaries and clear the route of every non-ego offender until a pass finds none.

    The ego is never changed, only reported. Returns the last audit of each binary, in ``paths`` order.
    """
    _library()  # Build once here, not in every worker
    results: dict[str, dict] = {}
    pending = paths
    for fix_pass in range(MAX_FIX_PASSES):
        # The replay is deterministic, so only rewritten binaries need a new audit
        for result in joblib.Parallel(n_jobs=workers, backend="loky")(joblib.delayed(audit)(p) for p in pending):
            results[result["path"]] = result
        events = [(path, event) for path in paths for event in results[path]["events"]]
        replayed = sum(results[path]["active"] for path in paths)
        log.info("replay audit pass %d: %d scenes, %d replayed agents", fix_pass, len(paths), replayed)
        for kind in KINDS:
            of_kind = [event for _, event in events if event["kind"] == kind]
            ego = [event for event in of_kind if event["id"] == EGO_ID]
            ego_at_start = sum(event["step"] == 0 for event in ego)
            log.info("  %-17s agents %5d   ego %4d   ego at step 0 %3d", kind, len(of_kind), len(ego), ego_at_start)

        offenders: dict[str, set[int]] = {}
        for path, event in events:
            if event["id"] != EGO_ID:
                offenders.setdefault(path, set()).add(event["id"])
        if not offenders:
            break
        for path, agent_ids in offenders.items():
            binary_path = pathlib.Path(path)
            temporary_path = binary_path.with_name(f".{binary_path.name}.{os.getpid()}.tmp")
            temporary_path.write_bytes(serialize.clear_routes(binary_path.read_bytes(), agent_ids))
            temporary_path.replace(binary_path)
        pending = list(offenders)
        handed = sum(len(agent_ids) for agent_ids in offenders.values())
        log.info("  -> %d agents handed to log replay in %d scenes", handed, len(offenders))
    return [results[path] for path in paths]


def write_clean(paths: list[str], clean_dir: pathlib.Path, workers: int) -> None:
    """Write the clean split of the converted binaries ``paths`` into ``clean_dir``, leaving ``paths`` as converted.

    Each binary goes through the fix loop; then a scene whose ego has an ``EGO_DROP_KINDS`` event is dropped and listed
    in ``failures.jsonl``. ``replay_audit.json`` holds the last audit of every scene, dropped ones included.
    """
    clean_dir.mkdir(parents=True, exist_ok=True)
    clean_paths = []
    for path in paths:
        target = clean_dir / pathlib.Path(path).name
        target.unlink(missing_ok=True)
        # A hard link costs no disk: the fix replaces a binary instead of writing into it, so the source keeps its bytes
        os.link(path, target)
        clean_paths.append(str(target))

    results = audit_and_fix(clean_paths, workers)
    dropped = 0
    with (clean_dir / "failures.jsonl").open("w", encoding="utf-8") as failures:
        for result in results:
            kinds = sorted({e["kind"] for e in result["events"] if e["id"] == EGO_ID and e["kind"] in EGO_DROP_KINDS})
            if not kinds:
                continue
            path = pathlib.Path(result["path"])
            meta = serialize.binary_to_scenario(path.read_bytes(), str(path)).metadata
            reason = f"replay audit: ego {', '.join(kinds)}"
            row = {"ok": False, "dataset": meta.dataset, "log_name": meta.log_name, "scenario_id": meta.id}
            failures.write(json.dumps({**row, "error": reason}) + "\n")
            path.unlink()
            dropped += 1
    (clean_dir / "replay_audit.json").write_text(json.dumps(results))
    log.info("clean split: %d of %d scenes kept in %s", len(paths) - dropped, len(paths), clean_dir)

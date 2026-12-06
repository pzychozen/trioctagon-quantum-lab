"""Effective Linux capacity: host, cgroup ancestors, affinity and rlimits.

Detection is read-only. Estimates never reserve resources. Fixture roots permit
deterministic tests on Windows; actual Linux execution is separately identified.
"""

import os
import sys
from pathlib import Path


def _cpus(text):
    result = set()
    for part in text.strip().split(","):
        if not part:
            continue
        ends = part.split("-")
        a = int(ends[0])
        b = int(ends[-1])
        if not 0 <= a <= b <= 1048576:
            raise ValueError("Invalid cpuset range.")
        result.update(range(a, b + 1))
    return result


def linux_effective(
    host, filesystem="/", affinity=None, address_limit=None, virtual_bytes=None
):
    """Resolve process cgroups against mount roots, then inspect every ancestor."""
    base = Path(filesystem)

    def read(name):
        try:
            return (base / name.lstrip("/")).read_text(encoding="utf-8").strip()
        except OSError:
            return None

    total = host.get("total")
    available = host.get("available")
    constraints = []
    errors = []
    if affinity is None:
        try:
            affinity = sorted(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            affinity = list(range(os.cpu_count() or 1))
    allowed = set(affinity)
    cpu_limit = float(len(allowed))
    groups = []
    for line in (read("/proc/self/cgroup") or "").splitlines():
        _, controllers, location = line.split(":", 2)
        groups.append((set(controllers.split(",")) if controllers else set(), location))
    mounts = []
    for line in (read("/proc/self/mountinfo") or "").splitlines():
        try:
            left, right = line.split(" - ", 1)
            parts = left.split()
            fields = right.split()
            if fields[0] not in ("cgroup", "cgroup2"):
                continue
            mounts.append(
                (
                    fields[0],
                    parts[3].replace("\\040", " "),
                    parts[4].replace("\\040", " "),
                    set(fields[2].split(",")),
                )
            )
        except (ValueError, IndexError):
            errors.append("Unparsed cgroup mount record")
    seen = set()
    for controllers, location in groups:
        for kind, mount_root, mount_point, options in mounts:
            if (kind == "cgroup2") != (not controllers):
                continue
            if kind == "cgroup" and not controllers & options:
                continue
            loc = Path(location)
            mr = Path(mount_root)
            # Namespace-rooted membership '/' maps to the visible mount root.
            if location == "/":
                relative = Path(".")
            else:
                try:
                    relative = loc.relative_to(mr)
                except ValueError:
                    continue
            stop = Path(mount_point)
            current = stop / relative
            if ".." in current.parts or not current.is_relative_to(stop):
                continue
            while True:
                key = (kind, str(current))
                if key not in seen:
                    seen.add(key)

                    def value(name, current=current):
                        return read((current / name).as_posix())

                    mem_name = (
                        "memory.max" if kind == "cgroup2" else "memory.limit_in_bytes"
                    )
                    usage_name = (
                        "memory.current"
                        if kind == "cgroup2"
                        else "memory.usage_in_bytes"
                    )
                    limit = value(mem_name)
                    usage = value(usage_name)
                    if limit and limit != "max":
                        try:
                            cap = int(limit)
                            used = int(usage or "0")
                            if 0 < cap < 2**60:
                                total = min(total, cap) if total is not None else cap
                                remaining = max(0, cap - used)
                                available = (
                                    min(available, remaining)
                                    if available is not None
                                    else remaining
                                )
                                constraints.append(
                                    dict(
                                        kind="cgroup-memory",
                                        path=str(current),
                                        limit=cap,
                                        used=used,
                                        available=remaining,
                                        high=value("memory.high"),
                                    )
                                )
                        except ValueError:
                            errors.append("Invalid cgroup memory value")
                    raw = value("cpu.max") if kind == "cgroup2" else None
                    quota, period = (
                        raw.split()
                        if raw
                        else (value("cpu.cfs_quota_us"), value("cpu.cfs_period_us"))
                    )
                    if quota and quota != "max" and period:
                        try:
                            q = int(quota)
                            p = int(period)
                            if q > 0 and p > 0:
                                cpu_limit = min(cpu_limit, q / p)
                                constraints.append(
                                    dict(
                                        kind="cgroup-cpu",
                                        path=str(current),
                                        quota_cores=q / p,
                                    )
                                )
                        except ValueError:
                            errors.append("Invalid cgroup CPU value")
                    cpuset = (
                        value("cpuset.cpus.effective")
                        or value("cpuset.effective_cpus")
                        or value("cpuset.cpus")
                    )
                    if cpuset:
                        try:
                            allowed &= _cpus(cpuset)
                        except ValueError:
                            errors.append("Invalid cgroup cpuset")
                if current == stop:
                    break
                current = current.parent
    cpu_limit = min(cpu_limit, float(len(allowed)))
    if address_limit is None and filesystem == "/":
        try:
            import resource

            limits = [
                resource.getrlimit(resource.RLIMIT_AS)[0],
                resource.getrlimit(resource.RLIMIT_DATA)[0],
            ]
            finite = [x for x in limits if x >= 0 and x != resource.RLIM_INFINITY]
            address_limit = min(finite) if finite else None
        except (ImportError, ValueError, OSError):
            pass
    if virtual_bytes is None:
        for line in (read("/proc/self/status") or "").splitlines():
            if line.startswith("VmSize:"):
                virtual_bytes = int(line.split()[1]) * 1024
    if address_limit is not None:
        remaining = max(0, address_limit - (virtual_bytes or 0))
        total = min(total, address_limit) if total is not None else address_limit
        available = min(available, remaining) if available is not None else remaining
        constraints.append(
            dict(
                kind="rlimit-address/data-conservative",
                limit=address_limit,
                virtual_bytes=virtual_bytes,
                available=remaining,
            )
        )
    return dict(
        total=total,
        available=available,
        host_total=host.get("total"),
        host_available=host.get("available"),
        effective_cpu_cores=cpu_limit,
        affinity_cpus=sorted(allowed),
        constraints=constraints,
        detection_warnings=errors,
        scope="Read-only instantaneous effective capacity; not a reservation.",
    )


def effective(host):
    if sys.platform.startswith("linux"):
        return linux_effective(host)
    return {
        **host,
        "effective_cpu_cores": os.cpu_count() or 1,
        "scope": "Host memory snapshot; external competing workloads may change capacity.",
    }

"""Bounded classical optimization around the actual accepted session executor.

Continuous parameter fitting and discrete connection/routing searches are separate.
Every objective reconstructs a complete persistent sequence; no detached local states.
"""

import json
import math
import sqlite3
import time
from pathlib import Path

import numpy as np

from ..program import ProgramDocument, number
from ..research_learning import predict
from .data import Source, inspect_sources
from .encoding import encode_row
from .locking import single_controller
from .readout import Metrics, RidgeAccumulator
from .resources import Budget, ResourceError, estimate
from .runner import configuration, portable_configuration, source_identity
from .session import ScalableSession
from .storage import atomic_json, digest, read_json


def variables(document, spec):
    if not isinstance(spec, list) or not 1 <= len(spec) <= 16:
        raise ValueError("Select 1–16 adjustable continuous variables.")
    result = []
    seen = set()
    for s in spec:
        if set(s) != {"kind", "name", "min", "max", "initial"} or s["kind"] not in (
            "parameter",
            "input_scale",
            "input_offset",
        ):
            raise ValueError(
                "Variable supports parameter/input_scale/input_offset with explicit bounds."
            )
        key = (s["kind"], s["name"])
        if key in seen:
            raise ValueError("Duplicate adjustable variable.")
        seen.add(key)
        lo, hi, x = map(number, (s["min"], s["max"], s["initial"]))
        if not -1000 <= lo <= x <= hi <= 1000 or lo == hi:
            raise ValueError("Invalid variable bounds.")
        table = (
            document.parameters_bindings
            if s["kind"] == "parameter"
            else document.inputs
        )
        if s["name"] not in table:
            raise ValueError("Adjustable binding unavailable.")
        if s["kind"] == "parameter" and (
            lo < table[s["name"]]["min"] or hi > table[s["name"]]["max"]
        ):
            raise ValueError("Optimizer bounds exceed the accepted binding.")
        result.append({**s, "min": lo, "max": hi, "initial": x})
    return result


def configured(base, spec, x):
    c = configuration(base)
    c.setdefault("parameters", {})
    c.setdefault("input_transform", {})
    if len(spec) != len(x):
        raise ValueError("Parameter vector shape mismatch.")
    for s, value in zip(spec, x):
        value = number(float(value))
        if not s["min"] - 1e-12 <= value <= s["max"] + 1e-12:
            raise ValueError("Parameter outside declared bounds.")
        if s["kind"] == "parameter":
            c["parameters"][s["name"]] = value
        else:
            c["input_transform"].setdefault(s["name"], {})[
                "scale" if s["kind"] == "input_scale" else "offset"
            ] = value
    return c


def responses(document, source, config, root=".", overrides=None, cancel=None):
    """Yield selected responses while retaining only the current joint session."""
    source = source if isinstance(source, Source) else Source(source, root)
    session = None
    sid = None
    try:
        for index, raw in enumerate(source.rows()):
            if cancel and cancel.is_set():
                raise InterruptedError("Cancelled at a completed row boundary.")
            row = encode_row(raw, config)
            current = (
                row["sequence"]
                if config.get("mode", "Persistent") == "Persistent"
                else f"fresh-{index}"
            )
            if session is None or current != sid:
                if session:
                    session.close()
                if config.get("device") == "Disk":
                    raise ValueError(
                        "Kernel optimization supports CPU/GPU; disk state uses the explicit sequence runner."
                    )
                session = ScalableSession(
                    document, config, row["inputs"], config.get("parameters")
                )
                sid = current
            for repetition in range(config.get("repetitions", 1)):
                session.queue(row["inputs"], config.get("parameters"))
                if overrides:
                    for g in session.current["gates"]:
                        key = (index, repetition, g.operation_id.split("/", 1)[-1])
                        if key in overrides:
                            g.angle += overrides[key]
                while session.position < len(session.current["gates"]):
                    session.step()
            yield row, session.read(config.get("features", list(document.outputs)))
        source.unchanged()
    finally:
        if session:
            session.close()


def evaluate(
    document,
    source,
    config,
    root=".",
    readout=None,
    fit_readout=False,
    ridge=0.001,
    objective=None,
    cancel=None,
):
    source = source if isinstance(source, Source) else Source(source, root)
    b = Budget.parse(config.get("budget"))
    info = inspect_sources({"objective": source}, b)["objective"]
    estimate(document, info["rows"], config)
    features = config.get("features", list(document.outputs))
    targets = info["target_names"]
    if not targets:
        raise ValueError("An objective needs targets.")
    if fit_readout:
        acc = RidgeAccumulator(len(features), len(targets))
        for row, values in responses(document, source, config, root, cancel=cancel):
            if row["score"]:
                acc.add(
                    np.array([[values[n] for n in features]]),
                    np.array([[row["targets"][n] for n in targets]]),
                )
        readout = acc.model(ridge)
    if readout is None and (
        not objective
        or set(objective) != {"output", "target"}
        or objective["output"] not in features
        or objective["target"] not in targets
    ):
        raise ValueError("Declare an output/target objective or fit a readout.")
    metrics = Metrics()
    for row, values in responses(document, source, config, root, cancel=cancel):
        if not row["score"]:
            continue
        if readout is not None:
            predicted = predict(readout, np.array([[values[n] for n in features]]))[0]
            actual = [row["targets"][n] for n in targets]
        else:
            predicted = [values[objective["output"]]]
            actual = [row["targets"][objective["target"]]]
        metrics.add(actual, predicted)
    return dict(
        metrics=metrics.result(),
        readout=readout,
        rows=info["rows"],
        features=features,
        targets=targets,
        source_sha256=source.sha256,
    )


def finite_difference(fn, x, bounds, epsilon=1e-5):
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Finite-difference epsilon must be positive.")
    x = np.asarray(x, float)
    grad = np.zeros_like(x)
    for j, (lo, hi) in enumerate(bounds):
        a = x.copy()
        b = x.copy()
        a[j] = max(lo, x[j] - epsilon)
        b[j] = min(hi, x[j] + epsilon)
        grad[j] = (fn(b) - fn(a)) / (b[j] - a[j])
    return grad


def output_jacobian(document, source, config, spec, x, root=".", max_replays=256):
    """Occurrence-wise parameter shift for unitary angle-bound outputs only.

    Native angle units are pi. Shared parameters/repeated histories contribute
    one shifted pair per occurrence; shifting a shared binding once is incorrect.
    MSE uses a separate classical chain rule, not a shift of the nonlinear loss.
    """
    doc = ProgramDocument.from_network(document)
    spec = variables(doc, spec)
    c = configured(config, spec, x)
    src = Source(source, root)
    info = inspect_sources({"derivative": src}, Budget.parse(c["budget"]))["derivative"]
    plan = estimate(doc, info["rows"], c)
    if info["rows"] > 512:
        raise ValueError(
            "Diagnostic Jacobian retains at most 512 rows; production fitting streams objective values."
        )
    if any(
        g.kind in ("Measure", "Send", "Await") or g.condition_key for g in doc.gates
    ) or any(c.get("quantization", {}).values()):
        raise ValueError(
            "Analytic parameter shift excludes measurement-dependent paths and quantization."
        )
    features = c.get("features", list(doc.outputs))
    occurrences = []
    for j, s in enumerate(spec):
        table = doc.parameters_bindings if s["kind"] == "parameter" else doc.inputs
        targets = table[s["name"]]["targets"]
        if any(t["kind"] != "angle" for t in targets):
            raise ValueError(
                "Parameter shift currently supports angle bindings, not preparation bindings."
            )
        for row_index, row in enumerate(src.rows()):
            coefficient = (
                1.0 if s["kind"] != "input_scale" else row["inputs"][s["name"]]
            )
            for rep in range(c["repetitions"]):
                occurrences.extend(
                    (j, (row_index, rep, t["operation"]), coefficient) for t in targets
                )
    if (
        1 + 2 * len(occurrences) > max_replays
        or (1 + 2 * len(occurrences)) * plan["operations"]
        > Budget.parse(c["budget"]).max_operations
    ):
        raise ResourceError(
            "Occurrence-wise shift exceeds explicit replay/operation budget."
        )

    def values(overrides=None):
        return np.array(
            [
                [v[n] for n in features]
                for row, v in responses(doc, src, c, root, overrides)
            ]
        )

    value = values()
    jac = np.zeros(value.shape + (len(spec),))
    for j, key, coefficient in occurrences:
        jac[:, :, j] += (
            coefficient * math.pi / 2 * (values({key: 0.5}) - values({key: -0.5}))
        )
    return dict(
        values=value,
        jacobian=jac,
        occurrences=len(occurrences),
        evaluations=1 + 2 * len(occurrences),
        scope="Deterministic unitary outputs, occurrence chain rule, angle units pi; not a sampled or postselected gradient.",
    )


@single_controller
def optimize(
    document,
    sources,
    spec,
    output,
    config=None,
    root=".",
    options=None,
    cancel=None,
    resume=False,
    progress=None,
):
    doc = ProgramDocument.from_network(document)
    spec = variables(doc, spec)
    config = configuration(config)
    opt = {
        "method": "pattern",
        "iterations": 12,
        "max_evaluations": 32,
        "step": 0.2,
        "epsilon": 1e-5,
        "fit_readout": True,
        "ridge": 0.001,
        "objective": None,
        **(options or {}),
    }
    if set(opt) - {
        "method",
        "iterations",
        "max_evaluations",
        "step",
        "epsilon",
        "fit_readout",
        "ridge",
        "objective",
    } or opt["method"] not in ("pattern", "finite-difference"):
        raise ValueError("Unsupported bounded optimizer configuration.")
    if (
        type(opt["iterations"]) is not int
        or not 1 <= opt["iterations"] <= 10000
        or type(opt["max_evaluations"]) is not int
        or not 2 <= opt["max_evaluations"] <= 100000
    ):
        raise ValueError("Explicit positive iteration/evaluation budgets required.")
    if (
        not 0 < number(opt["step"]) <= 1000
        or not 0 < number(opt["epsilon"]) < 1
        or not 0 <= number(opt["ridge"]) <= 1e6
        or type(opt["fit_readout"]) is not bool
    ):
        raise ValueError("Invalid step, epsilon, ridge or readout choice.")
    if set(sources) != {"training", "validation", "held_out"}:
        raise ValueError(
            "Kernel fitting requires disjoint training, validation and held_out data."
        )
    out = Path(output).resolve()
    inputs = {n: Source(s, root) for n, s in sources.items()}
    info = inspect_sources(inputs, Budget.parse(config["budget"]))
    plan = estimate(
        doc,
        sum(i["rows"] for i in info.values()),
        config,
        candidates=opt["max_evaluations"],
    )
    per_eval = 2 if opt["fit_readout"] else 1
    if plan["operations"] * per_eval > Budget.parse(config["budget"]).max_operations:
        raise ResourceError(
            "Optimization evaluations exceed the aggregate operation budget."
        )
    identity = digest(
        dict(
            architecture=doc.external(),
            sources={n: s.sha256 for n, s in inputs.items()},
            spec=spec,
            configuration=portable_configuration(config),
            options=opt,
            software=source_identity(),
        )
    )
    if resume:
        state = read_json(out / "optimization.json")
        if state["identity"] != identity:
            raise ValueError("Optimization resume identity changed.")
    else:
        out.mkdir(parents=True, exist_ok=False)
        state = dict(
            schema="trioctagon-kernel-optimization/1",
            identity=identity,
            status="running",
            iteration=0,
            x=[s["initial"] for s in spec],
            step=opt["step"],
            best=None,
            evaluations=0,
            source_identity=source_identity(),
            options=opt,
            variables=spec,
        )
        atomic_json(out / "optimization.json", state)
    db = sqlite3.connect(out / "evaluations.sqlite3")
    db.execute(
        "CREATE TABLE IF NOT EXISTS evaluations (key TEXT PRIMARY KEY, parameters TEXT, result TEXT, seconds REAL)"
    )
    db.commit()
    state["evaluations"] = db.execute("SELECT count(*) FROM evaluations").fetchone()[0]
    bounds = [(s["min"], s["max"]) for s in spec]

    class Exhausted(Exception):
        pass

    def assessed(x):
        key = digest(list(map(float, x)))
        cached = db.execute(
            "SELECT result FROM evaluations WHERE key=?", (key,)
        ).fetchone()
        if cached:
            value = json.loads(cached[0])
            validation = value["validation"]["metrics"]["mse"]
            if state["best"] is None or validation < state["best"]["validation_mse"]:
                state["best"] = dict(
                    x=list(map(float, x)),
                    validation_mse=validation,
                    training_mse=value["training"]["metrics"]["mse"],
                    readout=value["training"]["readout"],
                )
                atomic_json(out / "optimization.json", state)
            return value
        if state["evaluations"] >= opt["max_evaluations"]:
            raise Exhausted()
        c = configured(config, spec, x)
        t = time.perf_counter()
        fit = evaluate(
            doc,
            inputs["training"],
            c,
            root,
            fit_readout=opt["fit_readout"],
            ridge=opt["ridge"],
            objective=opt["objective"],
            cancel=cancel,
        )
        validation = evaluate(
            doc,
            inputs["validation"],
            c,
            root,
            readout=fit["readout"],
            objective=opt["objective"],
            cancel=cancel,
        )
        result = dict(training=fit, validation=validation)
        db.execute(
            "INSERT INTO evaluations VALUES (?,?,?,?)",
            (
                key,
                json.dumps(list(map(float, x))),
                json.dumps(result, allow_nan=False),
                time.perf_counter() - t,
            ),
        )
        db.commit()
        state["evaluations"] += 1
        if (
            state["best"] is None
            or validation["metrics"]["mse"] < state["best"]["validation_mse"]
        ):
            state["best"] = dict(
                x=list(map(float, x)),
                validation_mse=validation["metrics"]["mse"],
                training_mse=fit["metrics"]["mse"],
                readout=fit["readout"],
            )
        atomic_json(out / "optimization.json", state)
        if progress:
            progress(
                dict(
                    kind="kernel_objective",
                    evaluations=state["evaluations"],
                    x=list(map(float, x)),
                    training=fit["metrics"],
                    validation=validation["metrics"],
                )
            )
        return result

    def loss(x):
        return assessed(x)["training"]["metrics"]["mse"]

    reason = "iteration budget reached"
    try:
        x = np.array(state["x"], float)
        current = loss(x)
        for iteration in range(state["iteration"], opt["iterations"]):
            if cancel and cancel.is_set():
                raise InterruptedError()
            candidate = x.copy()
            candidate_loss = current
            if opt["method"] == "finite-difference":
                grad = finite_difference(loss, x, bounds, opt["epsilon"])
                proposal = np.array(
                    [
                        np.clip(v - state["step"] * g, *bound)
                        for v, g, bound in zip(x, grad, bounds)
                    ]
                )
                score = loss(proposal)
                if score < candidate_loss:
                    candidate, candidate_loss = proposal, score
            else:
                for j, bound in enumerate(bounds):
                    for direction in (-1, 1):
                        proposal = x.copy()
                        proposal[j] = np.clip(x[j] + direction * state["step"], *bound)
                        score = loss(proposal)
                        if score < candidate_loss:
                            candidate, candidate_loss = proposal, score
            if candidate_loss >= current - 1e-14:
                state["step"] *= 0.5
            x, current = candidate, candidate_loss
            state.update(iteration=iteration + 1, x=x.tolist(), status="running")
            atomic_json(out / "optimization.json", state)
    except Exhausted:
        reason = "evaluation budget reached"
    except InterruptedError:
        state["status"] = "cancelled"
        atomic_json(out / "optimization.json", state)
        return state
    finally:
        db.close()
    best = state["best"]
    c = configured(config, spec, best["x"])
    try:
        held = evaluate(
            doc,
            inputs["held_out"],
            c,
            root,
            readout=best["readout"],
            objective=opt["objective"],
            cancel=cancel,
        )
    except InterruptedError:
        state["status"] = "cancelled"
        atomic_json(out / "optimization.json", state)
        return state
    if best["readout"] is not None:
        artifact = dict(
            schema="trioctagon-deployment-model",
            version=1,
            architecture=doc.external(),
            architecture_sha256=doc.identity(),
            parameters=c.get("parameters", {}),
            input_encoding=c.get("input_transform", {}),
            features=c.get("features", list(doc.outputs)),
            targets=info["training"]["target_names"],
            readout=best["readout"],
            configuration=portable_configuration(c),
            required_execution=dict(
                state="joint complex128 logical", device_overridable=True
            ),
            source_identity=source_identity(),
            training_metadata=dict(
                optimizer=opt,
                variables=spec,
                selected=best["x"],
                dataset_sha256={n: s.sha256 for n, s in inputs.items()},
                selection="Readout fit and objective on training; kernel selection on validation; held_out evaluated only after selection.",
            ),
        )
        atomic_json(out / "model.json", artifact)
    else:
        atomic_json(
            out / "kernel.json",
            dict(
                architecture=doc.external(),
                configuration=portable_configuration(c),
                source_identity=source_identity(),
                scope="Trained computational parameters without a fitted readout.",
            ),
        )
    state.update(
        status="completed",
        termination=reason,
        held_out=held,
        model="model.json" if best["readout"] is not None else "kernel.json",
        scope="Classical bounded optimization; common-seed sampled finite differences are not analytic measurement gradients. No quantum-learning superiority.",
    )
    atomic_json(out / "optimization.json", state)
    return state

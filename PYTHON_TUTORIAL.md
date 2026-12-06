# Programming exported architectures

Run from this `QuantumLab` directory using the isolated environment described in INSTALL.md. The API imports NumPy and the accepted adapters; it never imports Tk or opens a window. For an external project, add this directory to `sys.path` or `PYTHONPATH`, keeping the package tree intact. No installation into the environment is needed.

```python
from quantum_network import load_architecture

network = load_architecture("examples/programs/trainable_rotation.json")
result = network.evaluate(inputs={"signal": 0.2}, parameters={"rotation": 0.37})
print(result["outputs"]["z"])
```

`evaluate` always starts from the declared preparation and seed. Inputs and parameters are finite numbers in declared bounds, in multiples of π. They bind directly to accepted operation angles, without expressions. Unknown names, booleans, NaN, infinity and out-of-range values are errors. Omitted inputs use defaults on each call; omitted persistent parameters retain the previous values. Preparation bindings are applied only on session initialization/reset: changing them on a live session is rejected.

## Retaining computation between inputs

```python
ring = load_architecture("examples/programs/circular_memory.json")
session = ring.session()
for signal in (0.1, 0.2, 0.3):
    print(session.invoke(inputs={"signal": signal})["outputs"])
session.export("ring_experiment.json")  # companion CSV
session.reset()                         # explicit fresh preparation and RNG
session.queue(inputs={"signal": 0.2})
session.run(max_steps=3)                 # bounded prefix
session.step()                          # one editor operation
session.run()                           # finish queued work
```

The same joint vector/density/geometric state, messages, modeled time, route selectors and NumPy RNG stream persist. Composite gates retain their accepted primitive order. Observations are simulator diagnostics and do not collapse a state. Only scheduled Measure selects and normalizes a conditional Born branch, recording its probability. No entanglement is dropped between components or calls.

`pause()` and `stop()` set thread-safe flags checked between editor operations. A running `run()` stops at that boundary. Pause allows a subsequent `run()`; Stop requires `reset()`. Queued operations remain in the record after stopping. All state-mutating methods otherwise belong on one executor thread. The UI uses one worker; it does not compute inside canvas drawing callbacks. This is a bounded interactive engine, not a background service.

Additional accepted operations can be appended explicitly:

```python
from lab.network import NetworkGate
session.continue_operations([NetworkGate("Rz", (0,), angle=0.125)])
```

Angle values are in π, Q0 is the leftmost tensor factor. Two-module operations still need a supported enabled route. This API is Python code, not JSON scripting. Unknown kinds and invalid targets fail validation.

## Components

```python
from lab.components import capture, save_component, load_component, instantiate
from quantum_network import Architecture

source = load_architecture("examples/programs/reusable_bell_pairs.json")
nodes = source.document.instances["left"]["nodes"]
part = capture(source.document, "Bell", nodes)
save_component("bell.component.json", part)
# Instantiate into a different saved architecture (adds initial configurations).
base = load_architecture("examples/programs/trainable_rotation.json")
combined = Architecture(instantiate(base.document, load_component("bell.component.json"), "extra"))
combined.save("combined.json")
s = source.session()
s.invoke(component="left")
s.invoke(component="right")
```

Component inputs/parameters/outputs receive an `instance_` prefix. Capture includes selected internal operations and connections; dependencies on external measurements must be removed or included explicitly. Invocation does not re-prepare a component. The entire architecture remains a genuine joint register, even if different component sequences run separately. Live-state cloning and arbitrary recursive execution are unsupported.

## Measurements and communication

Within one template, measurement keys must be unique identifiers, ≤16 characters, and references must follow their measurement. Every queued call maps local keys to `cNNNmNNN` identifiers and operations to `call-N/original-id`. Repeating a call cannot accidentally consume an earlier call's bit.

For explicit appended operations, `previous.m` resolves the preceding queued invocation's local `m`. The source bit still has to be sent/received at the target module through an existing directed classical link. A pending message is awaited; an unscheduled remote bit is an error. Pending deliveries and causal waits survive invocation boundaries. All mapping and RNG-before/after records are exported. A measurement named output returns the latest queued call's scoped bit at its declared node, or `None` until available. Standard architecture templates use within-call keys; `previous.` is an explicit continuation-API reference, not an executable JSON expression.

## Batches, sweeps, independent parameter files

```python
cases = network.batch([{"signal": 0.1}, {"signal": 0.2}], parameters={"rotation": 0.37})
sweep = network.sweep("rotation", [0.1, 0.3, 0.5], inputs={"signal": 0.2})
network.save_parameters("parameters.json", {"rotation": 0.37})
learned = network.load_parameters("parameters.json")
again = network.evaluate({"signal": 0.2}, learned)
```

Batches and sweeps contain 1–64 independent evaluations; they are not persistent histories. Each obeys its architecture's operation/capacity budget. Parameter files bind to a hash of the computational architecture. Moving modules, camera/group edits and renaming the display do not invalidate it; changing computation does. Distance-dependent classical rules still use the explicitly saved layout at reset.

The existing CLI routes version-4 documents to the program runner, while old version-1/2/3 behavior is retained:

```bat
python -B network_cli.py examples/programs/trainable_rotation.json --input signal=.2 --parameter rotation=.37 --compact --output result.json
python -B network_cli.py examples/programs/circular_memory.json --input signal=.2 --repeat 3 --outputs response --output result.json
python -B network_cli.py examples/programs/trainable_rotation.json --sweep rotation=.1,.3,.5 --output sweep.json
python -B network_cli.py examples/programs/trainable_rotation.json --batch inputs.json --parameters-file parameters.json --output batch.json
```

`inputs.json` is a list of input dictionaries. Without `--compact` or `--outputs`, ordinary/persistent runs export complete JSON/CSV. Batches/sweeps export compact result lists. `--backend pure|logical|geometric` selects a supported backend. Incorrect input returns exit code 2. Compact results still separate execution, observation and output-read timing.

## External optimization

```bat
python -B examples/external_program.py --output temporal.json
python -B examples/external_training.py --output learned
```

The NumPy example loads an actual exported architecture, evaluates four inputs, estimates a gradient by central differences, updates one parameter for 45 iterations, saves it separately and reloads it through a newly loaded architecture. Its known target is `cos(pi*(signal + 0.37))`; delivered maximum reload error is below `8e-11`. This is an interoperability test, not an efficiency or learning-superiority claim.

An external PyTorch program can convert detached parameter values to Python floats, call this interface for objective evaluations and use finite differences or a derivative-free optimizer. This simulator does not supply PyTorch autograd or a differentiable tensor graph; wrapping its NumPy result in a tensor does not create gradients. Researchers may supply their own gradient estimator or optimizer while keeping stateful evaluation semantics explicit. No PyTorch installation, neural architecture restriction or training framework was added.

## Replay

Use a disposable extraction because inherited tests write evidence files:

```bat
rem Use the isolated environment created in INSTALL.md
.venv\Scripts\python.exe -B tools/verify_release.py --output replay_results
```

This includes the accepted application suites, QK25 API tests, UI worker workflows, CLI, temporal control and optimization reload. Performance measurements are separate: `tests/measure_capacity.py` and `tests/benchmark_program.py`. Timing is machine-dependent; the second script uses allocation tracing and is explicitly not a speed benchmark. The public exact-source subset contains 27 byte-verified accepted files. All 659 historical accepted inputs remain preserved and verified privately.
# Research sequences and trained readouts

These interfaces run without Tk and use the same accepted joint-state operations.

```python
from quantum_network import load_architecture
from quantum_research import (import_csv, train_readout, save_readout,
                              load_readout, evaluate_readout, export_result)

network = load_architecture("examples/research/interacting_reservoir.json")
mapping = dict(input_columns={"signal": "signal"},
               target_columns={"target": "target"},
               sequence_column="sequence", score_column="score")
training = import_csv("examples/research/delayed_xor_train.csv", **mapping)
held_out = import_csv("examples/research/delayed_xor_held.csv", **mapping)
result = train_readout(network.document, training, held_out, {
    "sequence": {"mode": "Persistent", "parameters": {"turn": 0.23}},
    "ridge": 0.001
})
print(result["metrics"])  # Includes conventional and reset controls.
save_readout("readout.json", result["artifact"])
reloaded = evaluate_readout(load_readout("readout.json"), held_out)
export_result("training.json", result)  # Full JSON plus compact CSV.
```

For the UI workflow and limits see [RESEARCH_MANUAL.md](RESEARCH_MANUAL.md). The [format/API reference](RESEARCH_FORMAT.md) documents CLI jobs, branching, architecture axes and external traces. `examples/external_research.py --output my-experiment` demonstrates an external NumPy parameter loop, training-only parameter selection, live JSONL trace and readout reload. Its directory must not already exist, so a previous result is never silently overwritten. No online service or neural-network framework is required.


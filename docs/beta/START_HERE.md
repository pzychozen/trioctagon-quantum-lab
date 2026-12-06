# Three environments, one laboratory

**v0.2-beta.1 adds two opt-in experimental environments. The stable Quantum Lab
runtime and its two launchers are unchanged from v0.1.** All quantum execution
here is classical simulation.

| Environment | Open | Purpose |
|---|---|---|
| Quantum Lab | `Launch Quantum Lab.cmd` | Existing quantum circuit, network, observer, training and interoperability tools |
| Native Lab | `Launch Native Lab.cmd` | Original nonlinear Nornweave recurrence, editable geometric networks and explicit hybrid bridges |
| Research Observatory | `Launch Research Observatory.cmd` | Bounded float64 NVIDIA GPU surveys, checkpoint recovery and eight analyzers |

Native kernels are classical computational units, **not qubits**. A 512-kernel
display does not give a 512-qubit simulator. The inherited logical simulator has
its own resource limits; the demonstrated hybrid circuits use up to four qubits.
Exact protected geometric quantum controls remain explicitly hypothetical.

## Install separately

In the extracted source folder, use Command Prompt:

```bat
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-native.txt
```

That installs the stable runtime plus CPU Native Lab and the Observatory UI.
To execute the GPU scanner or select GPU in Native Lab:

```bat
.venv\Scripts\python.exe -m pip install -r requirements-native-gpu.txt
```

This requires a compatible NVIDIA driver and sufficient free GPU memory. The
qualified release machine used an RTX 4090, float64/complex128, Python 3.11.15
and NumPy 2.4.4. CPU-only users can use Native Lab and the stable simulator;
the progressive scanner requires GPU and reports an explicit error without it.
Do not copy virtual environments between machines. Dependencies are downloaded
separately; the release includes no environment, CUDA binaries or campaign ZIPs.

Double-click the relevant launcher. It uses the adjacent `.venv` or an explicitly
set `QKLAB_PYTHON`; it never assumes an owner directory or named conda environment.
Equivalent entry points are `python -B quantum_lab.py`, `python -B native_lab_app.py`
and `python -B research_observatory.py`. Linux needs Python's Tk package for the UI.
See [verification](VERIFICATION.md) for the actual tested platform scope.

## Try the native engine

1. Open Native Lab. The initial example is a seven-kernel, six-gap network.
2. Click **Step**, then inspect A/B/C, chirality and the eight analyzer panels.
3. Select a kernel; choose a top or bottom gap, spacing, then **Grow**.
4. Use **Connect** to choose the source output and target internal coordinate.
   Basic/Core/Gap are software connection policies. Physical gap coupling is not established.
5. Change pose and compare the readout: moving geometry preserves computational state.
   Distance attenuation acts only when explicitly selected; uniform relative
   weights can cancel through normalization, whereas strength attenuation differs.
6. Save Network for an initial architecture, Save Checkpoint for a continuation.
   Recording offers architecture, checkpoint, summary, selected and full modes.

The twelve observers are projections of compact native readouts, not twelve
independent memories. Phase-sector, relative-phase and ternary codecs quantize
messages by declared rules; they do not create extra information.

![Native Lab, actual application](images/native_live_analyzers.png)

## Try adaptive teleportation

Choose **H2 Adaptive teleportation**, then Open example and Run. A native chirality
readout selects a registered quantum program. The quantum engine retains a joint
state, measures, sends classical messages and applies corrections. The Hybrid
panel records these boundaries. H1 routes amplitudes, H3/H5 retain state across
measurement feedback, and H4 demonstrates complex signal cancellation.
Observable feedback is explicitly marked simulator inspection, distinct from
measurement outcomes. Feedback uses declared coordinates, delays and gains.

![Adaptive teleportation, actual application](images/hybrid_teleportation.png)

## Run a small survey

1. Open Research Observatory and **Load example plan** A. It contains four
   configurations, seven kernels each and 128 updates, not the private full campaign.
2. **Run a fresh copy** into an empty working directory outside the source tree.
3. Pause at a committed chunk, inspect a configuration in a separate CPU copy,
   then Resume. Inspection does not mutate the survey.
4. Reopen the folder later to recover the same plan and canonical checkpoint.
   B/C examples use 16/32 kernels; no larger stage starts automatically.

Headless equivalent: `python -m survey.cli --example A --output my-survey`.
Resume with `python -m survey.cli --output my-survey --resume`.
Eight panels cover synchronization, chirality, stability, propagation/routing,
memory/observation, information efficiency, hybrid quantum and resources.
Panels without a corresponding retrieval/hybrid campaign say so; a native scan
does not itself measure memory or quantum performance.

![Research Observatory, actual application](images/observatory_dashboard.png)

GPU decision boundaries are guarded. A numerical stop preserves the last valid
state and evidence; it is not silently counted as successful completion. Compute,
observation and wall times remain separate. See [research findings](RESEARCH.md),
[readout portability](PORTABILITY.md) and the [license scope](../../LICENSE_SCOPE.md).

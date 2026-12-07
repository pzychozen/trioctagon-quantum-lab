# TriOctagon Quantum Lab

**v0.2-beta.3 — quantum recovery, consistent parameters and clearer observation.**

[Download beta.3](https://github.com/pzychozen/trioctagon-quantum-lab/releases/tag/v0.2-beta.3) · [Release verification](QK33_RELEASE_STATUS.md)

Open **Launch Quantum Lab.cmd** for the quantum-first workspace. Bell is ready;
the task selector groups **Build & run**, **Observe**, **Recovery**, **Research & resources** and **Guide**.

[Visual guide](docs/QK33_VISUAL_GUIDE.html) · [Current capabilities](docs/CURRENT_CAPABILITIES.txt) · [Accepted engineering report](docs/QK33_REVIEW.txt)

The new recovery demonstration is a bounded, hypothetical auxiliary-instrument experiment.
The native CPU/GPU engines and accepted scientific runtime are unchanged. Owner-approved for publication on 2026-12-07 following independent GPT review.
Use the release `MANIFEST.sha256` for exact file verification; historical receipts below concern their named releases.

The following section describes the preserved v0.2-beta.2 publication baseline:

**v0.2-beta.2 — expanded quantum gates and editable circuit components.**

[Download beta.2](https://github.com/pzychozen/trioctagon-quantum-lab/releases/tag/v0.2-beta.2) · [Publication status](QK32_REVIEW_STATUS.md)

[New circuit guide](docs/QK32_GATE_GUIDE.md) · [Backend matrix](docs/QK32_CAPABILITIES.md) · [Verification](docs/QK32_VERIFICATION.md)

Use the existing launcher and open **Circuit** for the expanded gates and editable templates. Native Lab adds **H6 Chiral circuit components**.

[Install the beta](docs/beta/START_HERE.md) · [Research results and limits](docs/beta/RESEARCH.md) · [Verification](docs/beta/VERIFICATION.md) · [Licenses](LICENSE_SCOPE.md)

| Choose | Windows launcher | Status |
|---|---|---|
| Quantum Lab | Launch Quantum Lab.cmd | Expanded QK32 editor; original QK20 authority |
| Native Lab | Launch Native Lab.cmd | Opt-in native and hybrid experiments |
| Research Observatory | Launch Research Observatory.cmd | Opt-in bounded float64 NVIDIA GPU scanner |

![The actual Native Lab](docs/beta/images/native_live_analyzers.png)

Free and open source. Native kernels are classical nonlinear units, not qubits.
Geometric connections are explicit software rules, not established physical couplings.
The completed survey found no long-delay native memory advantage over its simple
classical controls. The beta includes that negative result and the preserved numerical stop.

The original [v0.1 release](https://github.com/pzychozen/trioctagon-quantum-lab/releases/tag/v0.1)
remains available. QK32 changes isolated application adapters and the main editor; the original scientific authorities remain byte-identical. The documentation below is historical v0.1 context, supplemented by the QK32 guides above.

---

**A free, open-source experimental environment for building, programming, training and exploring geometric quantum networks.**

Build a network in 3D, connect its modules, run circuits and watch information move through shared quantum states. Repeat operations with new inputs while retaining the state, package parts of your network as reusable components, or evaluate an exported architecture from Python.

**v0.1 · accepted QK26-D application.** [Quick start](INSTALL.md) · [Tutorials](USER_MANUAL.md) · [Capabilities](PRODUCTION_CAPABILITIES.md) · [Python](PYTHON_TUTORIAL.md) · [Licensing and credits](LICENSING_AND_ATTRIBUTION.md). Software: Apache-2.0. Specified support data: CC BY 4.0.

![The actual TriOctagon network workspace](verification/NETWORK.jpg)

Connect modules using **Basic, Core or six-gap routes**, optionally selected by chirality. Routing is a configurable software rule; autonomous physical gap coupling is not established.

QK26-D adds reviewed deployment inventories, exact-source replay, explicit resource confirmation, trainable computational parameters and optional OpenQASM/Aer interoperability. Start with [reliability](PRODUCTION_RELIABILITY.md), [external training](TRAINING_TUTORIAL.md), [logical interoperability](INTEROPERABILITY.md) and the [current capability matrix](PRODUCTION_CAPABILITIES.md). Earlier QK26-C reports and benchmarks are preserved as historical evidence; current validation is identified separately in the QK26-D report.

## Your first experiment

1. Follow [installation](INSTALL.md), then open **Launch Quantum Lab.cmd**.
2. The active experiment is **Circular memory**. Click **Run**. Its input travels around three modules and returns to the first.
3. On **Program**, change `signal` to `0.3`, keep **Persistent**, and choose **Repeat / Continue**.
4. Select **Fresh** and run the same input. Compare the different response: the persistent run retained the earlier input's effect.

The **active experiment** is named above the workspace. Example menus choose something to load; they do not describe what is currently executing. **Network** builds and positions modules, **Connections** configures routes, **Circuit** edits operations, and **Timeline**, **Pair inspector** and **Messages** explain the recording. Read the [user manual](USER_MANUAL.md) for eight short tutorials.

## The optional Research lab

Open **Research**, load **Interacting reservoir** into Program, then choose **Train + controls**. Feed numerical sequences into a persistent joint state, train a small NumPy ridge readout, compare held-out results with classical/reset controls, and save a reloadable model. CSV import, optional information/timing grids, bounded architecture comparisons and alternative futures from a recorded Timeline boundary share the same recorder. The default Program workspace remains unchanged.

Start with the [Research manual](RESEARCH_MANUAL.md); headless jobs and external training work without Tk. This is an engineering environment for experiments, not a trained AI model. In the supplied temporal tasks, the simple classical one-step-memory baseline outperforms the demonstrated recurrent readout.

## What you can build

The optional **Computing & Resources** workspace adds bounded streaming records, incremental CSV/readout training, resumable jobs, independent workers, compact deployment and an optional genuine GPU logical backend. CPU-only installation stays lightweight. Start with the [Computing guide](COMPUTING_GUIDE.md), [GPU/server setup](GPU_SERVER_GUIDE.md) and [versioned formats](COMPUTING_FORMAT.md). No remote service or paid computation is required. The established Program limits below remain unchanged; new Computing adapters use resource budgets and have separate tested envelopes.

- Bell/GHZ circuits, teleportation networks, information transfer, entanglement swapping and controlled disturbances using the accepted operations.
- Circular persistent architectures with different input histories, reusable components and explicitly scheduled classical feedback.
- Headless experiments with named inputs, parameters and outputs, bounded sweeps and independently saved optimized parameters.
- Geometric experiments with the original 18-site TriOctagon, existing relationships and small-system auxiliary/leakage accounting.

The exact pure-state logical backend supports **up to 20 qubits**, with selected observations beyond six. Construction supports 64 modules, including layouts that cannot all be simulated. Joint density execution remains limited to six qubits; ideal geometric execution to three shells. The [limits and assumptions](CAPABILITIES.md) distinguish these modes. Shared entanglement is retained; groups do not turn one register into unrelated local simulations.

Run and Continue use the queued/live state; Fresh and Reset initialize again. There is no silent history rollover. JSON/CSV recordings retain inputs, schedules, outcomes, branch weights, messages, routes and timing. The application is offline at runtime; installation downloads its separately distributed dependencies.

## Program it

```python
from quantum_network import load_architecture
network = load_architecture("examples/programs/trainable_rotation.json")
result = network.evaluate(inputs={"signal": 0.2}, parameters={"rotation": 0.37})
print(result["outputs"])
```

See the [Python tutorial](PYTHON_TUTORIAL.md), [data formats](QK25_FORMAT.md) and [verification instructions](VERIFY.md). The NumPy optimization example loads, trains, saves and reloads an actual architecture. External optimizers can use the API; automatic differentiation is not supplied.

Unconventional neural architectures, recurrent feedback and hybrid AI are research opportunities. Circular memory remains the commuting accumulation control; Research also supplies an independently checked noncommuting, order-sensitive example and external readout training. Geometric direct controls remain mathematical hypotheses; this software does not establish physical implementation or quantum advantage.

The earlier **Observer** remains accessible from the workspace, and the original **Qutrit Lab** from Observer or `python quantum_lab.py --legacy`. Scientific runtime files are preserved exactly, with a public hash catalog and a separately retained private authority mapping. No historical ZIP archives or private work orders are needed to run this release.

Created under Hilmir Frímann Halldórsson's geometric and architectural direction, with Codex implementation/verification and GPT mathematical collaboration/review. See [credits and scope](LICENSING_AND_ATTRIBUTION.md).

![Persistent Program workspace](verification/PROGRAM.jpg)

Actual application captures are retained from the accepted verification campaign. See [release status](RELEASE_STATUS.md) for historical window labels, [release checks](RELEASE_VERIFICATION.md) and [future research questions](FUTURE_RESEARCH.md).

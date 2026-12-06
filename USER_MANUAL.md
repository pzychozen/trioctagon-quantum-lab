# Eight experiments to start with

The title above the workspace identifies the active experiment. Menus labelled as examples only choose definitions to load. Loading, preparation edits, topology edits and circuit edits reset computation; export the live recording first. Moving/rotating modules, camera changes and grouping are layout operations and preserve the live quantum state.

## 1. Build and connect

Choose New, then **Network → + Module**. Ctrl-click to select several modules. Duplicate copies an initial configuration, never an unknown live quantum state. Set position/rotation numerically in the inspector or drag a selection. Right-drag orbits the camera, middle-drag pans and the wheel zooms; Frame all recovers the view.

Choose two modules and create a Basic connection in **Connections**. Set its type, endpoints and enabled flag. **Circuit** supplies single-module gates and linked CX/CZ/Phase operations. A quantum connection permits an operation; it is not a continuously active physical coupling. Classical links are separate directed dashed arrows. Their fixed or explicit distance/speed delays affect message timing, not quantum geometry.

## 2. Six-gap connections and chirality

Enable **Ports / core** and Labels to inspect top.g0–g2 and bottom.g0–g2. In Connections, select Gap and independently choose the port at each end. Multiple routes may coexist. In Circuit, choose a route explicitly when Auto would be ambiguous.

The optional selector is configured per module and per top/bottom cap. Off allows all enabled routes. Manual selects a port without applying chirality. Cyclic advances that endpoint/cap after a successful Gap interaction, using accepted G or Gdag. The other cap and Basic/Core routes are unaffected. These are routing policies using native permutation identities, not physical shell rotations. Failed/skipped interactions do not advance selectors. Load the connection examples to compare opposite directions and disconnected controls.

## 3. Move information

Load a network example such as sequential teleportation. Run or Step through Circuit and inspect Messages: a conditional operation must receive the measured bit at the destination. Waiting advances modeled time; CPU milliseconds are separately recorded. Teleportation and entanglement swapping preserve shared correlations; they do not propagate a decorative wave through the drawing. Compare corrected and disconnected/uncorrected examples.

## 4. Circular persistent architecture

Load **Program → Circular memory** and click Run. The default signal is 0.1 π, producing P(1)≈0.0244717 at Q0 after the ring operation. Continue with signal 0.3: P(1)≈0.345492. Run the same input in Fresh mode: P(1)≈0.206107. The state history matters because the example accumulates accepted Ry rotations while routing information through three SWAPs.

**Run** executes the existing queue. **Continue** appends calls to the live state. Changed numeric input fields affect appended calls or explicit Reset, not operations already queued. **Fresh** starts new preparation/RNG and then runs the requested number of calls. **Pause** finishes the current editor operation before stopping scheduling. **Stop** retains the history and unexecuted plan but requires Reset before further work. **Reset state & history** reinitializes everything; it is not a rewind to the displayed timeline snapshot. The Program status shows remaining unqueued operation/call capacity.

## 5. Reuse a component

Load **Reusable Bell pairs**. Run the entire architecture, then choose `left` in the instance selector and Continue to run only that component on the same live register. The component boundary does not factorize entanglement.

Ctrl-select modules in Network; name and **Save selection** in Program. Import that component with a unique instance name; repeat with another name to duplicate the architecture. Internal connections, preparation, operations, keys and exposed values are remapped to stable identities. External measurement dependencies must be included or removed explicitly. Components are flat reusable definitions, not recursive scripts.

## 6. Use an architecture from Python

Save Network writes the version-4 definition. A live field override is recorded with the experiment; set its binding default explicitly if it should become the saved architecture default. `load_architecture` loads definitions, and `evaluate` starts fresh. `session().invoke` retains state across calls. Read [PYTHON_TUTORIAL.md](PYTHON_TUTORIAL.md) for complete examples and API limits.

To expose a rotation/interaction angle, select it in Circuit, enter a name in Program, select Input or Parameter and choose Bind selected Circuit angle. The shortcut uses −1 to +1 π bounds. Configure bindings/outputs edits a validated JSON object for custom bounds, preparation targets and named outputs; it never executes expressions. Preparation bindings cannot overwrite a live state.

## 7. Optimize externally

Load Trainable rotation to see an input and a separate adjustable parameter. Run `examples/external_training.py --output learned` with the isolated interpreter. The external NumPy program evaluates four inputs, updates one parameter with finite differences, saves a parameter file and independently reloads it. It has a known answer and is an integration demonstration. It adds no training framework or automatic differentiation and makes no learning-superiority claim.

## 8. Observe shared information

Use Network's local table, Timeline and Pair inspector to inspect probabilities, Bloch components, purity, pair densities/correlations, erasure and messages. Non-invasive simulator outputs do not measure the simulated state. Scheduled Measure selects an actual conditional branch and records its Born weight. Conditional purity and the unconditional ensemble are distinct concepts; a branch weight is not information loss.

Load Larger GHZ to run 12 logical modules with exact entanglement and Selected recording. Full recording is limited to six logical modules. Selected records up to eight locals and eight pairs, without retaining a full density/vector at every step. Unrecorded pairs are explicitly unavailable; they are not zero or reconstructed by assuming independence. The full joint vector remains live internally.

Export Full Experiment writes one JSON plus graphing CSV, including program, topology, layout, inputs, parameter values, expanded calls, keys, measurements, messages, routes, RNG and timing. Run & Export starts a fresh execution using the settings; export the current live run separately if you want to retain its history. Replay instructions and unsupported cases are in [VERIFY.md](VERIFY.md).

When a budget is reached, export and Reset. No old data is silently discarded. A stopped/rejected recording remains exportable after the current worker finishes. Ordinary validation errors state what must change; disabled or ambiguous routes are not silently substituted.
# Optional Experimental Research Lab

The **Research** tab adds sequence CSVs, NumPy ridge readout training, explicit information/timing grids, architecture comparison and alternative futures from a completed Timeline boundary. It runs independently of the current Program state and retains complete histories. Start with [RESEARCH_MANUAL.md](RESEARCH_MANUAL.md). Program remains the default tab; earlier workflows and backends retain their accepted limits.


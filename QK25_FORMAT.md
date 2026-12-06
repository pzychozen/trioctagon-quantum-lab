# QK25 data contracts

Architecture: `schema: trioctagon-network`, `version: 4`, extending the stable-ID node/connection/schedule fields documented in QK24_NETWORK_FORMAT.md. Version 1/2/3 imports remain supported. The new `program` object contains `inputs`, `parameters_bindings`, `outputs`, `instances`, `recording_profile`, `selected_modules`, `selected_pairs`, `max_operations`, `max_invocations`, `next_operation_id`. Stable `operation_id` is present on schedule entries. Limits are validated again before execution.

A named input/parameter specification has exactly these fields:

```json
{
  "default": 0.1,
  "min": -1,
  "max": 1,
  "unit": "pi",
  "targets": [{"kind": "angle", "operation": "op-0"}]
}
```

Angle targets support Rx, Ry, Rz, Phase and Disturb. Preparation targets instead use `{"kind":"preparation","node":"node-0","field":"theta_pi"}` or `phi_pi`; theta must remain between 0 and 1 π. Default must lie inside finite declared bounds, themselves within ±1000 π. Names are identifiers, ≤64 characters, with ≤32 inputs and ≤32 parameters, disjoint. One bound target has one writer. One binding may target up to 16 angles/preparations. There is no expression field and no evaluation of code.

Output specs (≤16 named outputs):

```json
{
  "population": {"kind":"p1", "nodes":["node-0"]},
  "x": {"kind":"bloch", "nodes":["node-0"], "axis":"X"},
  "zz": {"kind":"correlation", "nodes":["node-0","node-1"], "axis":"ZZ"},
  "bit": {"kind":"measurement", "nodes":["node-0"], "key":"m"},
  "erasure": {"kind":"erasure", "nodes":["node-0"]}
}
```

`p0` is also supported. Outputs are exact simulator observations; measurement output is the actual available classical record. On ideal logical backends, erasure is zero because there is no erasure sector; this is not a claim of noise robustness. Unavailable measurement results are null. Unknown keys/kinds are rejected. Raw precision is retained.

Component: `schema: trioctagon-component`, `version: 1`, with `name`, `architecture` and `semantics`. Architecture is a validated version-4 subnetwork. Instances store stable module/operation membership and exposed binding/output names. Construction duplicates definitions and declared preparation only. There is no serialized live state or executable component body.

Parameter file: `schema: trioctagon-parameters`, `version: 1`, `architecture_sha256`, `unit: pi`, `values`. The hash covers computational configuration including seed/recording configuration, excluding cosmetic layout/group/name/counters; edits to the schedule or bindings invalidate it. Layout may still affect an explicitly selected distance-based classical delay. The file supplies parameters, not a saved quantum state.

Experiment: `schema: trioctagon-program-experiment`, `version: 1`, reusing existing recorder fields and CSV. Adds `program_definition`, `workspace_program`, expanded `execution_scene`, `invocations`, `control_events`, `initial_inputs`, `initial_parameters`, final `rng_state`, `named_outputs`, `output_read_seconds_total`, and separately measured export time before its final write. `invocations` records call ID, component, input/parameter values, exclusive start/end operation indices, key map, operation-ID map, status, optional continued operation definitions, and RNG before/after. Queued calls have null RNG fields until executed. Stopped partial calls preserve remaining planned operations. Each completed snapshot identifies its call.

Full snapshots retain the previous complete logical densities. Selected snapshots contain only declared exact local/pair reductions, `logical: null`, `recording_profile: Selected` and explicit scope. Missing sites or pairs are unrecorded, never approximated. The live joint vector is retained between calls, but not duplicated in each record. Replay reconstructs it from preparation, seed, scoped operations and recorded inputs/outcomes. Loading an architecture initializes a new session; it does not restore an arbitrary exported live state.

JSON numbers retain float64 precision, complex matrices use separate real/imag arrays, and displayed rounded strings remain separate. CSV is the inherited compact graphing projection; complete invocation/binding/route details are in JSON. Phase-equivalent pure states may differ by a global phase; physical density and output comparisons use the accepted conventions and numerical tolerances.

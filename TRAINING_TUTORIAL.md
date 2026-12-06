# Trainable computational kernels

QK26-D adds bounded classical optimization around the existing computational executor. It changes numerical settings, not the accepted mathematical kernel. Adjustable variables are named rotation/interaction bindings and explicit classical input scale/offset. Readout weights can be refitted with the accepted incremental QR ridge solver. Connection kinds, enabled edges, routes and gap policies remain **discrete choices**, using the existing architecture-campaign interface; do not differentiate those labels.

## Reproduce a complete workflow

```bat
python -B examples/kernel_training_jobs.py --output kernel-job
python -B kernel_training.py kernel-job/kernel-job.json --output kernel-job/trained
python -B kernel_training.py kernel-job/kernel-job.json --output kernel-job/trained --resume
python -B computing_cli.py export deployment kernel-job/trained/model.json trained-kernel.zip
python -B tests/kernel_training_verification.py --output ../kernel-training-proof
```

The example has separate training, validation and held-out CSVs. It is a constructed calibration task, not evidence of useful learning superiority. The model includes architecture, selected kernel parameters, input transformations, readout normalization/weights, required configuration and software identity. It does not include training histories. Ordinary `computing_cli.py infer` applies the saved input transformations to new raw inputs. Independent testing hides the training data and campaign before invoking the deployment.

Job schema: `trioctagon-kernel-training-job`, version 1. Fields are `architecture`, `sources`, `variables`, `configuration`, `optimizer`. Each variable has `kind`, `name`, `min`, `max`, `initial`. Kinds are `parameter`, `input_scale`, `input_offset`. Parameters must name an existing accepted binding; bounds must fit that binding. Input encoding is `scale * raw_input + offset`, with accepted input bounds still enforced. No expressions or executable hooks occur in imported JSON.

Optimizer `method` is `pattern` or `finite-difference`. Configure `iterations`, `max_evaluations`, `step`, `epsilon`, `fit_readout`, `ridge` and, without a fitted readout, `objective={"output":"z","target":"target"}`. Defaults are conservative. Resource estimates count repeated evaluations; `max_candidates`, operations and row budgets remain explicit. Imported `authorize` flags do not confer permission; use CLI `--authorize` after reviewing the workload.

Pattern search evaluates bounded coordinate alternatives. Finite differences perturb each parameter and replay the complete protocol, then take a projected gradient step; failed improvement halves the step. This is not a global optimum guarantee. Shared bindings affect every declared occurrence. Persistent sequences retain their joint state within each objective; each new objective starts independently at the specified initial condition. Preparation changes require a new explicit sequence boundary.

Readout fitting and the objective use training data only. Validation chooses the retained candidate; held-out evaluation occurs after selection. A bounded SQLite evaluation cache and atomic optimizer checkpoint support cancellation/resume without forgetting completed objective values. A cancelled objective is rerun; there is no optimizer-internal mid-row checkpoint. The separate large readout-training engine retains its full per-sequence resume support. One controller may own a campaign output. Changing data, software or optimization settings rejects resume.

## Derivatives and qualifications

`lab.computing.optimization.finite_difference` supports a scalar black-box objective and explicit bounds. Smooth deterministic operations permit ordinary finite-difference interpretation. Measurement/branch-dependent objectives may be sampled and discontinuous: identical seeds are only a variance-control choice, not an analytic gradient guarantee. Quantization and discrete routing are not differentiable controls.

`output_jacobian` implements occurrence-wise parameter shift for **deterministic unitary angle-bound outputs**. It rejects measurement-dependent paths, quantization and preparation bindings. Native angle units are multiples of pi, so each individual compatible occurrence contributes `pi/2 * (f(theta+0.5) - f(theta-0.5))`. Shared parameters, input-encoding scale coefficients, repeated invocations and preceding persistent history are handled by summing per-occurrence derivatives of the complete replay. Shifting an entire shared binding once is generally wrong; the verification includes a counterexample.

The diagnostic Jacobian retains at most 512 response rows and checks its explicit replay/operation budget. It is not the production streaming feature accumulator. For squared loss, apply the classical chain rule to the output Jacobian; do not apply the two-shift rule to the squared loss itself. Fitted readout weights and normalization also depend on training data: the optimizer uses full finite differences when refitting them, rather than claiming an incomplete analytic gradient.

The derivative regression compares shared/repeated/persistent rotation and interaction derivatives with independent central differences, and separately checks classical finite-difference optimization, cancellation/resume and detached inference. Existing delayed-XOR results where conventional prediction wins remain preserved.

## External Python, PyTorch and PennyLane

The stable engineering entry points are `configured`, `responses`, `evaluate`, `finite_difference`, `output_jacobian`, `optimize`, and the portable job CLI. The base distribution needs NumPy only. Callbacks in an external Python program must reconstruct their own independent objective; they are not imported from JSON.

For PyTorch, wrap the scalar objective in a custom `torch.autograd.Function`: forward evaluates the complete native objective, backward supplies the tested finite-difference vector (or the compatible output Jacobian plus classical loss chain rule), preserving the input tensor's dtype/device. This is a black-box bridge, not native reverse-mode differentiation through CuPy or the recorder. Higher-order automatic differentiation, stochastic unbiased gradients and a PyTorch device/plugin are not implemented. Install PyTorch in a separate environment if using this pattern; no PyTorch execution is claimed in this delivery.

For PennyLane, the exported logical circuit can be recreated through its Qiskit integration or its supported gate operations, keeping the explicit wire mapping. PennyLane can differentiate its own parameterized compatible circuit; that does not automatically differentiate native routing, timing, measurement records or persistent sessions. Independently compare the resulting circuit before relying on it. No PennyLane device/plugin is supplied or tested here. The tested native derivative interfaces remain the finite-difference and restricted occurrence-shift APIs above.

References: [PennyLane parameter-shift documentation](https://docs.pennylane.ai/en/stable/code/api/pennylane.gradients.param_shift.html), [PyTorch custom autograd functions](https://docs.pytorch.org/docs/stable/notes/extending.html), and [logical interchange scope](INTEROPERABILITY.md). Framework dependencies are optional; there is no quantum-learning superiority claim.

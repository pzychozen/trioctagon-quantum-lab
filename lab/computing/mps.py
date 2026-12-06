"""Optional persistent Aer MPS adapter for explicitly projected logical circuits.

The retained object is the complete MPS, never a product of local marginals.
No state-vector conversion occurs during gates, measurement or reductions.
"""

import math
import time

import numpy as np

from ..program import initial_angles
from .interop import append_primitive
from .resources import ResourceError, process_memory


class AerMPS:
    def __init__(
        self, document, ram_bytes=1024**3, threshold=0.0, max_bond=None, seed=42
    ):
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator

        if document.noise != "Off" or not 1 <= document.qubits <= 64:
            raise ValueError("MPS adapter supports ideal logical modules only.")
        if (
            not math.isfinite(threshold)
            or not 0 <= threshold < 1
            or max_bond is not None
            and (type(max_bond) is not int or max_bond < 1)
        ):
            raise ValueError("Invalid truncation controls.")
        if type(ram_bytes) is not int or ram_bytes < 64 * 1024**2:
            raise ValueError("Declare at least 64 MiB for the MPS library process.")
        self.n = document.qubits
        self.ram_bytes = ram_bytes
        self.seed = seed
        self.steps = 0
        self.state = None
        self.elapsed = 0.0
        self.observation_seconds = 0.0
        self.threshold = threshold
        self.max_bond = max_bond
        self.last_metadata = {}
        settings = dict(
            method="matrix_product_state",
            matrix_product_state_truncation_threshold=threshold,
            max_parallel_threads=1,
            mps_log_data=True,
        )
        if max_bond is not None:
            settings["matrix_product_state_max_bond_dimension"] = max_bond
        self.backend = AerSimulator(**settings)
        qc = QuantumCircuit(self.n)
        for q, node in enumerate(document.node_ids):
            a = initial_angles(document, node)
            qc.ry(math.pi * a["theta_pi"], self.n - 1 - q)
            qc.p(math.pi * a["phi_pi"], self.n - 1 - q)
        self._execute(qc)

    def _circuit(self, classical=0):
        from qiskit import QuantumCircuit

        qc = QuantumCircuit(self.n, classical)
        if self.state is not None:
            qc.set_matrix_product_state(self.state)
        return qc

    def _check(self):
        bond = (
            max([len(x) for x in self.state[1]] or [1]) if self.state is not None else 1
        )
        # Conservative transient SVD/swap allowance; full-vector size is irrelevant here.
        estimate = 64 * 1024**2 + 16 * 32 * self.n * (4 * bond) ** 2
        if estimate > self.ram_bytes:
            raise ResourceError(
                "MPS next-step working estimate exceeds explicit RAM budget."
            )
        return estimate

    def _execute(self, qc, observe=False):
        self._check()
        qc.save_matrix_product_state(label="retained")
        t = time.perf_counter()
        result = self.backend.run(
            qc, shots=1, memory=True, seed_simulator=self.seed + self.steps
        ).result()
        if not result.success:
            raise RuntimeError("Aer MPS execution failed: " + str(result))
        self.state = result.data(0)["retained"]
        self.last_metadata = result.results[0].metadata
        elapsed = time.perf_counter() - t
        if observe:
            self.observation_seconds += elapsed
        else:
            self.elapsed += elapsed
            self.steps += 1
        self._check()
        return result

    def primitive(self, op):
        qc = self._circuit()
        append_primitive(qc, op, self.n)
        self._execute(qc)

    def reduced(self, targets):
        if (
            len(targets) not in (1, 2)
            or len(set(targets)) != len(targets)
            or any(not 0 <= q < self.n for q in targets)
        ):
            raise ValueError("Selected MPS reductions require one/two valid modules.")
        qc = self._circuit()
        qc.save_density_matrix(
            qubits=[self.n - 1 - q for q in reversed(targets)], label="rho"
        )
        return np.asarray(self._execute(qc, True).data(0)["rho"])

    def measure(self, q):
        if not 0 <= q < self.n:
            raise ValueError("Invalid module.")
        probabilities = np.diag(self.reduced((q,))).real
        qc = self._circuit(1)
        qc.measure(self.n - 1 - q, 0)
        r = self._execute(qc)
        outcome = str(r.get_memory()[0])
        return outcome, {"0": float(probabilities[0]), "1": float(probabilities[1])}

    def metrics(self):
        tensor_bytes = sum(
            np.asarray(a).nbytes for pair in self.state[0] for a in pair
        ) + sum(np.asarray(x).nbytes for x in self.state[1])
        return dict(
            backend="Qiskit Aer MPS",
            qubits=self.n,
            bond_dimensions=[len(x) for x in self.state[1]],
            tensor_bytes=tensor_bytes,
            working_estimate_bytes=self._check(),
            ram_budget_bytes=self.ram_bytes,
            threshold=self.threshold,
            max_bond=self.max_bond,
            approximate=self.threshold > 0 or self.max_bond is not None,
            execution_seconds=self.elapsed,
            observation_seconds=self.observation_seconds,
            process_memory=process_memory(),
            aer_metadata=self.last_metadata,
            error_scope="No truncation configured is numerical exact mode, not symbolic exactness. Truncated runs need reference comparison; no certified global error bound is supplied.",
        )

    def close(self):
        self.state = None

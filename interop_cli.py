"""Optional OpenQASM export and bounded persistent MPS logical execution."""

import argparse
import json
from pathlib import Path

from lab.computing.storage import atomic_json
from lab.program import ProgramDocument, bind


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("export")
    a.add_argument("architecture", type=Path)
    a.add_argument("destination", type=Path)
    a.add_argument("--logical-only", action="store_true")
    a = sub.add_parser("import")
    a.add_argument("source",type=Path)
    a.add_argument("destination",type=Path)
    a = sub.add_parser("mps")
    a.add_argument("architecture", type=Path)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--logical-only", action="store_true")
    a.add_argument("--repetitions", type=int, default=1)
    a.add_argument("--ram-bytes", type=int, default=1024**3)
    a.add_argument("--threshold", type=float, default=0.0)
    a.add_argument("--max-bond", type=int)
    args = p.parse_args()
    try:
        if args.command=='import':
            from lab.computing.interop import import_qasm
            if args.destination.exists() or args.source.stat().st_size>65536:raise ValueError('Destination exists or source exceeds 64 KiB.')
            d=import_qasm(args.source.read_text(encoding='utf-8'));d.save(args.destination);print(json.dumps(dict(status='imported',scope=d.notes)));return 0
        doc = ProgramDocument.load(args.architecture)
        from lab.computing.interop import circuit, export_qasm

        if args.command == "export":
            result = export_qasm(doc, args.destination, logical_only=args.logical_only)
        else:
            if args.output.exists():
                raise ValueError("Output exists.")
            circuit(doc, logical_only=args.logical_only)
            if any(g.kind=='Custom' for g in doc.gates):raise ValueError('Custom matrices are unsupported by the verified MPS gate adapter.')
            if (
                not 1 <= args.repetitions <= 1000
                or len(doc.gates) * args.repetitions > 100000
            ):
                raise ValueError(
                    "Declare 1–1000 invocations and at most 100000 editor gates."
                )
            # Parameter/input defaults bind once; this adapter preserves the joint MPS between calls.
            doc, _, _ = bind(doc)
            from lab.computing.mps import AerMPS

            state = AerMPS(doc, args.ram_bytes, args.threshold, args.max_bond, doc.seed)
            events = []
            from lab.composite import preflight
            from lab.connections import RoutingState
            from lab.network import NetworkGate
            routing=RoutingState(doc)
            for call in range(args.repetitions):
                measurements = {}
                for g in doc.gates:
                    if g.condition_key and measurements[g.condition_key] != str(
                        g.condition_value
                    ):
                        continue
                    ops,trial,routes=preflight(doc,g,routing,len(events)+1,0.)
                    if g.kind in ("Measure","Reset"):
                        value, probabilities = state.measure(g.targets[0])
                        measurements[g.key] = value
                        events.append(
                            dict(
                                call=call,
                                key=g.key,
                                outcome=value,
                                probabilities=probabilities,
                            )
                        )
                        if g.kind=='Reset' and value=='1':
                            for op in NetworkGate('X',g.targets).compile(doc.qubits):state.primitive(op)
                    else:
                        for op in ops:
                            state.primitive(op)
                    routing=trial
                    events.append(dict(kind='compiled_gate',gate=g.kind,call=call,routes=routes,primitives=len(ops)))
            selected = {str(q): state.reduced((q,)) for q in doc.selected_modules}
            result = dict(
                status="completed",
                invocations=args.repetitions,
                measurements=events,
                selected=selected,
                resources=state.metrics(),
                scope="Explicit ideal logical projection. Native timing, routing, forced branches, checkpoint format and RNG sequence are not implemented by this optional adapter.",
            )
            atomic_json(args.output, result)
            state.close()
        print(
            json.dumps(
                result, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)
            )
        )
        return 0
    except Exception as exc:
        print(json.dumps(dict(status="rejected", error=str(exc))))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

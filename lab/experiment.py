"""Portable records built from the existing session history, and matched branches."""
import copy
import csv
import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path
import numpy as np
from .engine import ROOT, Session, example, fidelity, jsonable, rt, verify_sources
from .observations import module_metrics, pair_metrics

DEFINITIONS = {
    'snapshots': 'Initialization and every editor operation boundary, including skipped corrections. Composite-gate primitive interiors are not recorded.',
    'logical_density': 'Unnormalized code block. Other modules and auxiliary/reference systems are traced out, including other-module erasure. Q0 is the leftmost tensor factor.',
    'purity': 'Tr(rho_code squared), matching the existing display; not a normalized-state purity if code_mass < 1. purity_given_code explicitly conditions on that module being in code.',
    'bloch_and_correlations': 'Pauli operators extended by zero on erasure. Unconditioned expectation values; connected AB = <AB> - <A><B>, using the separate module marginals.',
    'pair_sectors': 'Joint outcome probabilities in row/column order 0,1,E. Includes all code and erasure sectors; sums to the state norm.',
    'conditional': 'Each recorded trajectory is conditioned only on its recorded measurement outcomes, with conditional probabilities and cumulative branch weight retained. Code-block matrices are never silently renormalized.',
    'ensemble': 'Probability-weighted sum of complete measurement branches, discarding the classical record. Aligned by circuit operation number, not a synchronized physical clock: skipped corrections have zero model duration. Branch model times are retained. No unweighted branch averaging or normalization of incomplete branches.',
    'time': 'Model time is the sum of executed primitive durations. Measurements and messages have zero modeled duration. execution_seconds is measured initialization or operation compute time; observation_seconds measures snapshot construction. Rendering, idle time, file writing and history copying are excluded.',
    'precision': 'Raw float64 values use round-trip JSON numbers; complex matrices use separate real/imag arrays. Display strings are separate rounded values, never substituted for raw numbers.',
    'control_scope': 'Hypothetical exact group-algebra direct controls and ideal simulated measurement; no physical instrument, communication latency or hardware availability claim.',
}


def display_module(m):
    return {**{k: f'{m[k]:.5f}' for k in ('p0', 'p1', 'code_mass', 'purity')},
            'p_erasure': '<1e-12' if abs(m['p_erasure']) < 1e-12 else f"{m['p_erasure']:.5f}",
            'bloch': {k: f'{v:+.3f}' for k, v in m['bloch'].items()}}


def experiment_record(doc, history, label='Current'):
    if not history: raise ValueError('No recorded snapshots to export.')
    snapshots = []
    for position, s in enumerate(history):
        if s['index'] != position: raise ValueError('History must begin at initialization and remain chronological.')
        g = s['last']; prev = history[position-1] if position else None
        operation = dict(number=position, name=g.kind if g else 'Initialize',
                         modules=list(g.targets) if g and g.kind != 'Wait' else list(range(doc.qubits)),
                         definition=asdict(g) if g else None, executed=not s['skipped'],
                         model_time=s['model_time'], model_duration=s['model_time']-prev['model_time'] if prev else 0.,
                         execution_seconds=s['elapsed']-prev['elapsed'] if prev else s['initialization_seconds'])
        communication = None
        if g and g.condition_key:
            source = next((m.targets[0] for m in doc.gates if m.kind in ('Measure','Reset') and m.key == g.condition_key), None)
            communication = dict(key=g.condition_key, source_module=source, destination_modules=list(g.targets),
                                 received_value=s['classical'].get(g.condition_key), required_value=str(g.condition_value),
                                 correction_applied=not s['skipped'], modeled_latency=0.)
        if 'communication_record' in s:
            communication=s['communication_record']
        snapshots.append({**s, 'operation': operation, 'classical_communication': communication,
                          'new_measurements': [{**m, 'module': g.targets[0]} for m in s['measurements'] if m['step']==position],
                          'displayed_modules': [display_module(m) for m in s['modules']]})
    return dict(label=label, backend=history[0]['backend'], initial_settings=asdict(doc), circuit=[asdict(g) for g in doc.gates],
                seed=doc.seed, completed_operations=history[-1]['index'], planned_operations=len(doc.gates),
                complete=history[-1]['index']==len(doc.gates), snapshots=snapshots)


def ensemble(histories, index):
    """Use final branch weights to form the unconditional state at a shared boundary."""
    rows = [(h[-1]['branch_probability'], h[index]) for h in histories]
    weight = sum(p for p, _ in rows)
    if abs(weight-1.) > 2e-10: raise ValueError('Incomplete ensemble: branch weights do not sum to one.')
    modules = []
    for q in range(len(rows[0][1]['modules'])):
        rho = sum(p*s['modules'][q]['logical_density'] for p, s in rows)
        erasure = sum(p*s['modules'][q]['p_erasure'] for p, s in rows)
        modules.append(dict(module=q, logical_density=rho, **module_metrics(rho, erasure)))
    pairs = []
    for k, pair in enumerate(rows[0][1]['pairs']):
        i, j = pair['modules']
        rho = sum(p*s['pairs'][k]['logical_density'] for p, s in rows)
        sectors = sum(p*s['pairs'][k]['joint_outcome_probabilities'] for p, s in rows)
        pairs.append(dict(modules=[i, j], logical_density=rho, joint_outcome_probabilities=sectors,
                          **pair_metrics(rho, [modules[i], modules[j]])))
    return dict(operation_number=index, total_weight=weight, modules=modules, pairs=pairs,
                branch_model_times=[dict(classical=s['classical'],weight=p,model_time=s['model_time']) for p,s in rows],
                logical_density=sum(p*s['logical'] for p, s in rows))


def compare_teleportation(doc, backend='TriOctagon'):
    """Standard ideal teleportation, all four exact branches, matched preparation.

    Only theta/phi, auxiliary preparation, seed and selected backend are inherited.
    Custom circuits are not silently described as the standard teleportation test.
    """
    if doc.initial != 'teleport' or doc.qubits != 3 or doc.noise != 'Off':
        raise ValueError('Load an ideal three-module teleportation example first.')
    records = {}; final = {}; ensembles = {}; matched = 0.
    for corrected in (False, True):
        name = 'corrected' if corrected else 'uncorrected'; records[name] = {}; histories = []
        for branch in ('00', '01', '10', '11'):
            d = example('Teleport '+name)
            d.input_theta=doc.input_theta; d.input_phi=doc.input_phi; d.seed=doc.seed; d.auxiliary=doc.auxiliary; d.branch=branch
            s = Session(d, backend)
            while s.index < len(d.gates): s.step()
            histories.append(s.history)
            records[name][branch] = experiment_record(d, s.history, name+' '+branch)
            if corrected:
                other = records['uncorrected'][branch]['snapshots']
                for a, b in zip(s.history, other):
                    matched = max(matched, float(np.max(abs(a['logical']-b['logical']))))
        ensembles[name] = [ensemble(histories, i) for i in range(len(histories[0]))]
        final[name] = ensembles[name][-1]
        target = histories[0][0]['modules'][0]['logical_density']
        final[name]['destination_fidelity'] = fidelity(target, final[name]['modules'][2]['logical_density'])
    return dict(schema='qk22-teleport-comparison-v1', backend=backend,
                scope='Standard ideal teleportation; matched theta, phi, seed, auxiliary and forced branches. Separate reruns, not edits to the live session.',
                prefix_max_entry_error=matched, branches=records, ensembles=ensembles, final_ensembles=final,
                definitions=DEFINITIONS)


def source_identity():
    checked = verify_sources()
    files = sorted((ROOT/'lab').glob('*.py')) + [ROOT/'accepted_qk20/qk20/runtime.py']
    return dict(accepted_runtime_files_verified=checked,
                imported_runtime=Path(rt.__file__).resolve().relative_to(ROOT).as_posix(),
                sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                python=platform.python_version(), numpy=np.__version__, platform=platform.platform())


def export_full(path, doc, history, noise_histories=None, comparison=None, selected='Current'):
    """One JSON and one compact long-form CSV; no execution is triggered by export."""
    path = Path(path).with_suffix('.json'); csv_path = path.with_suffix('.csv')
    current = experiment_record(doc, history)
    records = [current]
    for mode, hist in (noise_histories or {}).items():
        d = copy.deepcopy(doc); d.noise = mode
        records.append(experiment_record(d, hist, 'Noise: '+mode))
    if comparison:
        for variants in comparison['branches'].values(): records.extend(variants.values())
    payload = dict(schema='qk22-full-experiment-v1', definitions=DEFINITIONS, source_identity=source_identity(),
                   selected_history=selected, current=current, noise_comparisons=records[1:1+len(noise_histories or {})],
                   teleportation_comparison=comparison)
    if hasattr(doc,'quantum_links'):
        payload['network']=dict(quantum_links=doc.quantum_links,classical_links=[asdict(x) for x in doc.classical_links],positions=doc.positions,
                               disconnected_control=doc.disconnected_control)
        payload['definitions']={**DEFINITIONS,
            'time':'Sequential primitive model time plus recorded message waiting. Sends and ordinary ideal measurements take zero time. Reset has one declared instrument duration plus one X duration for outcome 1; erasure is not recovered. Declared link delays determine delivery. Execution and observation CPU durations are separate; no physical clock is claimed.',
            'control_scope':history[0]['execution_scope'],
            'network_events':'Events carry their own model timestamp and recording operation. A delivery during a gate is reported at the exact scheduled time; quantum snapshots remain at editor-operation boundaries, not message or primitive interiors.',
            'leakage':'Logical-only networks have no erasure sector: zero leakage is a model restriction, not demonstrated physical protection. Geometric mode computes the accepted stable projections.',
            'memory':'state_bytes counts the retained joint numerical state, not total process memory. History storage and observer overhead are additional.'}
    encoded = json.dumps(jsonable(payload), indent=2, allow_nan=False)+'\n'
    # Validate/serialize before opening either destination. GUI asks before overwriting.
    columns = ['record','backend','row_type','operation','name','modules','model_time','execution_seconds','branch_weight',
               'outcome','correction_applied','p0','p1','p_erasure','bloch_x','bloch_y','bloch_z','purity','purity_given_code','code_mass']
    columns += [prefix+a+b for prefix in ('corr_', 'connected_') for a in 'XYZ' for b in 'XYZ']
    columns += ['observation_seconds','observation_elapsed','event_time','event_kind','message_key','message_source','message_target','message_value','arrival_time','skip_reason']
    columns += ['route_id','route_type','route_status','source_port','target_port','policy_before','policy_after','routing_seconds']
    with csv_path.open('w', encoding='utf-8', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=columns); writer.writeheader()
        for record in records:
            for s in record['snapshots']:
                op=s['operation']; comm=s['classical_communication']
                base=dict(record=record['label'], backend=record['backend'], operation=op['number'], name=op['name'],
                          model_time=op['model_time'], execution_seconds=op['execution_seconds'], branch_weight=s['branch_probability'],
                          outcome=';'.join(f"{e['key']}={e['outcome']}" for e in s['new_measurements']),
                          correction_applied='' if comm is None else comm.get('correction_applied',''),
                          observation_seconds=s.get('observation_seconds',''),observation_elapsed=s.get('observation_elapsed',''),skip_reason=s.get('skip_reason',''))
                route=s.get('route_decision') or {};connection=route.get('connection') or {}
                base.update(route_id=connection.get('id',''),route_type=connection.get('kind',''),route_status=route.get('status',''),source_port=connection.get('source_port') or '',target_port=connection.get('target_port') or '',
                    policy_before=json.dumps(route.get('policy_before',{}),sort_keys=True),policy_after=json.dumps(route.get('policy_after',{}),sort_keys=True),routing_seconds=s.get('routing_seconds',''))
                for m in s['modules']:
                    writer.writerow({**base, 'row_type':'module', 'modules':str(m['module']),
                        **{k:m[k] for k in ('p0','p1','p_erasure','purity','purity_given_code','code_mass')},
                        **{'bloch_'+k.lower():v for k,v in m['bloch'].items()}})
                for p in s['pairs']:
                    writer.writerow({**base, 'row_type':'pair', 'modules':','.join(map(str,p['modules'])), 'code_mass':p['code_mass'],
                        **{'corr_'+k:v for k,v in p['correlations'].items()}, **{'connected_'+k:v for k,v in p['connected'].items()}})
                for event in s.get('network_events',[]):
                    if event['operation']==s['index']:
                        writer.writerow({**base,'row_type':'event','event_time':event['model_time'],'event_kind':event['kind'],
                            'message_key':event.get('key',''),'message_source':event.get('source',''),'message_target':event.get('target',''),
                            'message_value':event.get('value',event.get('outcome','')),'arrival_time':event.get('arrival_time',event.get('until',''))})
        if comparison:
            for name, timeline in comparison['ensembles'].items():
                for s in timeline:
                    base=dict(record=name+' ensemble', backend=comparison['backend'], operation=s['operation_number'],name='Probability-weighted ensemble',branch_weight=s['total_weight'])
                    for m in s['modules']:
                        writer.writerow({**base, 'row_type':'ensemble module', 'modules':str(m['module']),
                            **{k:m[k] for k in ('p0','p1','p_erasure','purity','purity_given_code','code_mass')},
                            **{'bloch_'+k.lower():v for k,v in m['bloch'].items()}})
    path.write_text(encoded, encoding='utf-8')
    return path, csv_path

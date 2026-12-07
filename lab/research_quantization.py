"""Optional engineering discretization, never amplitude or physical quantization."""
from decimal import Decimal,ROUND_FLOOR,ROUND_CEILING
import copy,math
from .program import number,bind,values
from .gate_catalog import ANGLE_GATES
DOMAINS={'inputs','parameters','angles','outputs','durations','delays','speeds'}
# Grid the declared gate, before decomposition. Fixed named gates and Custom
# matrices have no adjustable angles; matrix entries are NEVER rounded here.
ANGLE_FIELDS={kind:('angle','phi','lam') if kind=='U' else ('angle',) for kind in ANGLE_GATES}
CONTRACT='declared-gate-parameters-v2'
def grid(value,spec=None):
    value=number(value)
    if spec is None:return value
    if not isinstance(spec,dict) or set(spec)-{'step','values','origin','min','max'}:raise ValueError('Grid uses step OR values, optional origin/min/max.')
    if ('step' in spec)==('values' in spec):raise ValueError('Choose exactly one grid representation.')
    lo=number(spec.get('min',-1e6));hi=number(spec.get('max',1e6))
    if lo>hi or not lo<=value<=hi:raise ValueError('Requested value outside quantization bounds.')
    x=Decimal(str(value))
    if 'values' in spec:
        raw=spec['values']
        if not isinstance(raw,list) or not 1<=len(raw)<=1000:raise ValueError('Permitted grid needs 1–1000 finite values.')
        vals=[number(v) for v in raw]
        if len(set(vals))!=len(vals) or any(not lo<=v<=hi for v in vals):raise ValueError('Grid values must be distinct and within bounds.')
        result=min((Decimal(str(v)) for v in vals),key=lambda v:(abs(v-x),-v))
    else:
        step=Decimal(str(number(spec['step'])));origin=Decimal(str(number(spec.get('origin',0))))
        if not 0<step<=Decimal('1000000'):raise ValueError('Positive bounded quantization step required.')
        result=origin+(((x-origin)/step+Decimal('.5')).to_integral_value(rounding=ROUND_FLOOR))*step
    result=float(result)
    if not lo<=result<=hi:raise ValueError('Rounded value outside bounds; no silent clipping.')
    return result
def validate(config):
    config=copy.deepcopy(config or {})
    if not isinstance(config,dict) or set(config)-DOMAINS:raise ValueError('Unknown quantization domain.')
    # Validate each rule even if the selected circuit has no applicable values.
    for spec in config.values():
        if spec is None:continue
        if not isinstance(spec,dict):raise ValueError('A quantization rule must be an object.')
        lo=number(spec.get('min',-1e6));hi=number(spec.get('max',1e6))
        if 'values' in spec:
            if not isinstance(spec['values'],list) or not spec['values']:raise ValueError('Permitted grid needs values.')
            probe=spec['values'][0]
        else:
            step=Decimal(str(number(spec.get('step',0))));origin=Decimal(str(number(spec.get('origin',0))))
            if not 0<step<=Decimal('1000000'):raise ValueError('Positive bounded quantization step required.')
            probe=float(origin+((Decimal(str(lo))-origin)/step).to_integral_value(rounding=ROUND_CEILING)*step)
            if probe>hi:raise ValueError('No permitted grid point lies within the bounds.')
        grid(probe,spec)
    return config
def prepare(document,inputs=None,parameters=None,config=None):
    config=validate(config);requested_inputs=values(document.inputs,inputs or {});requested_parameters=values(document.parameters_bindings,parameters or {})
    ins={k:grid(v,config.get('inputs')) for k,v in requested_inputs.items()};params={k:grid(v,config.get('parameters')) for k,v in requested_parameters.items()}
    d,ins,params=bind(document,ins,params);changes=[]
    def apply(obj,field,domain,label):
        original=getattr(obj,field);value=grid(original,config.get(domain));setattr(obj,field,value)
        changes.append(dict(field=label,domain=domain,requested=original,effective=value))
    for g in d.gates:
        for field in ANGLE_FIELDS.get(g.kind,()):apply(g,field,'angles',g.operation_id+'.'+field)
        apply(g,'duration','durations',g.operation_id+'.duration')
    for i,link in enumerate(d.classical_links):
        apply(link,'delay','delays',f'classical-{i}.delay');apply(link,'speed','speeds',f'classical-{i}.speed')
    d.validate()
    return d,ins,params,dict(contract=CONTRACT,angle_units='pi',requested_inputs=requested_inputs,effective_inputs=ins,requested_parameters=requested_parameters,effective_parameters=params,operation_values=changes)

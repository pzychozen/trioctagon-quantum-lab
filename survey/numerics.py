"""Declared cross-platform tolerances, with exact discrete metadata."""
import math
import numpy as np
STATE_ATOL = 1e-10
STATE_RTOL = 1e-9
METRIC_ATOL = 1e-12
METRIC_RTOL = 1e-10
DISCRETE = {'tick', 'kernels', 'seed', 'step_count', 'phi', 'cycle', 'identity', 'routing', 'failed', 'failure_tick', 'count'}

def compare(actual, expected, *, metric=False, path='root', receipt=None):
    if receipt is None:
        receipt = {'comparisons': 0, 'maximum_absolute_error': 0.0}
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise AssertionError(f'{path}: metadata keys differ')
        for k in expected:
            compare(actual[k], expected[k], metric=metric, path=path+'.'+k, receipt=receipt)
    elif isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise AssertionError(f'{path}: lengths differ')
        for i, (a,b) in enumerate(zip(actual, expected)):
            compare(a,b,metric=metric,path=f'{path}[{i}]',receipt=receipt)
    elif isinstance(expected, np.ndarray):
        a,b = np.asarray(actual),expected
        if a.shape != b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            raise AssertionError(f'{path}: nonfinite data or incompatible shapes')
        exact = b.dtype.kind in 'biu' or path.rsplit('.',1)[-1] in DISCRETE
        if exact: np.testing.assert_array_equal(a,b,err_msg=path)
        else: np.testing.assert_allclose(a,b,atol=METRIC_ATOL if metric else STATE_ATOL,rtol=METRIC_RTOL if metric else STATE_RTOL,err_msg=path)
        receipt['comparisons'] += b.size
        if b.size: receipt['maximum_absolute_error'] = max(receipt['maximum_absolute_error'],float(np.max(np.abs(a.astype(complex)-b))))
    elif isinstance(expected, (float,np.floating,complex)):
        atol,rtol = (METRIC_ATOL,METRIC_RTOL) if metric else (STATE_ATOL,STATE_RTOL)
        if not np.isfinite(actual) or not np.isfinite(expected) or abs(actual-expected)>atol+rtol*abs(expected):
            raise AssertionError(f'{path}: {actual} != {expected} within declared tolerance')
        receipt['comparisons'] += 1
        receipt['maximum_absolute_error'] = max(receipt['maximum_absolute_error'],float(abs(actual-expected)))
    else:
        if actual != expected: raise AssertionError(f'{path}: discrete value differs')
        receipt['comparisons'] += 1
    return receipt

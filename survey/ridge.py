"""The existing ridge objective, solved without forming normal equations.

Training-only centering/scaling, the 1e-8 scale floor, regularization candidates,
validation tie-breaking, and the score >= 0 decision rule are unchanged.
"""
import numpy as np


def solve(design, target, regularization):
    penalty = np.eye(design.shape[1]) * np.sqrt(regularization)
    penalty[0, 0] = 0.0  # unpenalized intercept
    augmented = np.concatenate((design, penalty), axis=0)
    response = np.concatenate((target, np.zeros(design.shape[1])))
    return np.linalg.lstsq(augmented, response, rcond=None)[0]


def diagnostics(design, target, regularization, weights):
    penalty = np.eye(design.shape[1]) * regularization
    penalty[0, 0] = 0.0
    matrix = design.T @ design + penalty
    rhs = design.T @ target
    residual = matrix @ weights - rhs
    eig = np.linalg.eigvalsh(matrix)
    objective = np.linalg.norm(design @ weights - target) ** 2 + regularization * np.dot(weights[1:], weights[1:])
    return dict(normal_matrix_condition=float(eig[-1] / eig[0]),
                minimum_eigenvalue=float(eig[0]), normal_residual_norm=float(np.linalg.norm(residual)),
                scaled_normal_residual=float(np.linalg.norm(residual) / max(1., np.linalg.norm(matrix, 2)*np.linalg.norm(weights)+np.linalg.norm(rhs))),
                objective=float(objective))


def verify_fit(x, labels, split, pair, frozen):
    """Separate reconstruction from refit stability; never overwrite a saved fit.

    Coefficients are reported against a strict absolute 1e-10 comparison, not
    used as a proxy for prediction agreement. Numerical stationarity is tested
    against a dimension-scaled floating-point backward-error budget.
    """
    from .memory import train_readout
    x=np.asarray(x);labels=np.asarray(labels);split=np.asarray(split);pair=np.asarray(pair)
    old={k:np.asarray(v) if k in ('mean','scale','weights','scores','predictions') else v for k,v in frozen.items()}
    new=train_readout(x,labels,split,pair)
    z=np.c_[np.ones(len(x)),(x-old['mean'])/old['scale']]
    reconstructed=z@old['weights']
    np.testing.assert_allclose(reconstructed,old['scores'],atol=1e-10,rtol=1e-9)
    np.testing.assert_array_equal(reconstructed>=0,old['predictions'])
    np.testing.assert_array_equal(new['predictions'],old['predictions'])
    assert new['regularization']==old['regularization'], 'Selected regularization changed'
    for key in ('accuracy','validation_accuracy','test_examples','test_pairs','pair_bootstrap_95'):
        assert new[key]==old[key], 'Reported metric changed: '+key
    reg=old['regularization'];train=split==0;target=2*labels[train]-1
    a=diagnostics(z[train],target,reg,old['weights'])
    b=diagnostics(z[train],target,reg,new['weights'])
    bound=64*np.finfo(float).eps*max(z[train].shape)
    assert a['scaled_normal_residual']<=bound and b['scaled_normal_residual']<=bound, 'Ridge stationarity failed'
    error=float(np.max(abs(new['weights']-old['weights'])))
    return dict(reconstruction=True, predictions=True, selected_regularization=True, scientific_metrics=True,
                coefficient_strict_1e_10=error<=1e-10, coefficient_max_error=error,
                coefficient_scope='Independent SVD refit; coefficient equality is not certified across BLAS/platforms',
                frozen_solver=a,refit_solver=b,backward_error_budget=float(bound))

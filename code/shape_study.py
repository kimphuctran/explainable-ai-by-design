"""Fitted monotone spline experiment with valid and misspecified shape signs."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from design_models import (IntegratedSplineLogit, StructuredLogit, probability_metrics,
                           versions, write_json)

HERE=Path(__file__).resolve().parent


def true_score(X,scenario):
    a,b=np.asarray(X)[:,:2].T
    first=1.5*a+.8*a**3 if scenario=="shape_true" else 1.8*np.sin(np.pi*a)
    return .2+first-1.2*b-.6*b**3


def true_first_derivative(x,scenario):
    return 1.5+2.4*np.asarray(x)**2 if scenario=="shape_true" else 1.8*np.pi*np.cos(np.pi*np.asarray(x))


def make_plots(output,curves):
    plt.rcParams.update({"font.size":9.5,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,1,figsize=(4.8,5.4),layout="constrained")
    for ax,scenario,title in zip(axes,("shape_true","shape_false"),
        ("Correct shape assumption","Incorrect shape assumption")):
        grid=np.linspace(-1,1,201)
        probe=np.zeros((len(grid),3));probe[:,0]=grid
        ax.plot(grid,true_score(probe,scenario)-.2,color="black",lw=2.2,label="True effect")
        for name,color in [("linear","#8154a2"),("unconstrained","#17365d"),("constrained","#237a57")]:
            c=curves[(curves.scenario==scenario)&(curves.model==name)]
            ax.plot(c.x1,c.effect_minus_effect_at_zero,color=color,label=name.capitalize())
        ax.set_xlabel("First input x1")
        ax.set_ylabel("Score effect relative to zero")
        ax.set_title(title)
        ax.legend(frameon=False,fontsize=9.5)
    fig.savefig(output/"shape_true_and_false.pdf")
    fig.savefig(output/"shape_true_and_false.png",dpi=180)
    plt.close(fig)


def run(output_dir=None):
    output=Path(output_dir or HERE.parent/"results/shape")
    output.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    rows,selections,curves,diagnostics=[],[],[],[]
    with threadpool_limits(limits=1):
        for scenario in ("shape_true","shape_false"):
            for repetition in range(5):
                rng=np.random.default_rng(9000+repetition)
                X=rng.uniform(-1,1,size=(4700,3))
                truth=true_score(X,scenario)
                y=rng.binomial(1,expit(truth))
                for name in ("linear","unconstrained","constrained"):
                    def fit(ridge,index):
                        if name=="linear":
                            return StructuredLogit(kind="linear",smooth=0,ridge=ridge).fit(X[index],y[index])
                        signs=[1,-1,0] if name=="constrained" else None
                        return IntegratedSplineLogit(signs=signs,ridge=ridge).fit(X[index],y[index])
                    losses=[]
                    for ridge in (1e-4,1e-3,1e-2):
                        model=fit(ridge,np.arange(500))
                        loss=probability_metrics(y[500:700],model.predict_proba(X[500:700]))["log_loss"]
                        losses.append(loss)
                        selections.append({"scenario":scenario,"repetition":repetition,
                                           "model":name,"ridge":ridge,"validation_log_loss":loss})
                    ridge=(1e-4,1e-3,1e-2)[int(np.argmin(losses))]
                    model=fit(ridge,np.arange(700))
                    metrics=probability_metrics(y[700:],model.predict_proba(X[700:]))
                    if name=="linear":
                        z=model.scores(X[700:])
                        score=z[:,1]-z[:,0]
                        coefficient=(model.coef_[:,1]-model.coef_[:,0])/model.map_.scaler_.scale_
                        der=np.tile(coefficient,(501,1))
                        native=float(np.max(np.abs(z-model.intercept_-model.components(X[700:]).sum(1))))
                    else:
                        score=model.scores(X[700:])
                        probe=np.tile(np.linspace(-1,1,501)[:,None],(1,3))
                        der=model.derivatives(probe)
                        native=float(np.max(np.abs(score-model.intercept_-model.components(X[700:]).sum(1))))
                    violation=(np.maximum(-der[:,0],0)**2+np.maximum(der[:,1],0)**2)
                    row={"scenario":scenario,"repetition":repetition,"model":name,"ridge":ridge,
                         **metrics,"true_logit_rmse":float(np.sqrt(np.mean((score-truth[700:])**2))),
                         "shape_violation_rms":float(np.sqrt(np.mean(violation))),
                         "minimum_x1_derivative":float(der[:,0].min()),
                         "maximum_x2_derivative":float(der[:,1].max()),
                         "native_reconstruction_error":native,
                         "fit_seconds":model.fit_info_["fit_seconds"]}
                    rows.append(row)
                    diagnostics.append({"scenario":scenario,"repetition":repetition,"model":name,**model.fit_info_})
                    if name=="constrained":
                        assert np.min(model.coef_[0])>=-1e-12 and np.max(model.coef_[1])<=1e-12
                        assert row["shape_violation_rms"]<1e-10
                    assert native<1e-9
                    if repetition==0:
                        grid=np.linspace(-1,1,201)
                        probe=np.zeros((len(grid),3));probe[:,0]=grid
                        if name=="linear":
                            value=grid*coefficient[0]
                        else:
                            value=model.components(probe)[:,0]-model.components(np.zeros((1,3)))[0,0]
                        for xx,yy in zip(grid,value):
                            curves.append({"scenario":scenario,"model":name,"x1":xx,"effect_minus_effect_at_zero":yy})
                    print(f"shape {scenario} seed{repetition} {name}: logloss={metrics['log_loss']:.5f}; "
                          f"constraintViolation={row['shape_violation_rms']:.5g}",flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(output/"replicates.csv",index=False)
    pd.DataFrame(selections).to_csv(output/"validation_selection.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(output/"solver_diagnostics.csv",index=False)
    curves=pd.DataFrame(curves)
    curves.to_csv(output/"first_effect_curves.csv",index=False)
    summary=df.groupby(["scenario","model"]).agg(
        log_loss_mean=("log_loss","mean"),log_loss_sd=("log_loss","std"),
        true_logit_rmse_mean=("true_logit_rmse","mean"),
        shape_violation_rms_mean=("shape_violation_rms","mean"),
        maximum_reconstruction_error=("native_reconstruction_error","max"),
        fit_seconds_mean=("fit_seconds","mean")).reset_index()
    summary.to_csv(output/"model_summary.csv",index=False)
    make_plots(output,curves)
    report={"versions":versions(),"protocol":{"seeds":list(range(9000,9005)),
        "training_rows":500,"validation_rows":200,"test_rows":4000,"refit_rows":700,
        "law":"X uniform on [-1,1]^3;Y conditional Bernoulli(sigmoid(true logit))",
        "shape_true_logit":".2+1.5x1+.8x1^3-1.2x2-.6x2^3",
        "shape_false_logit":".2+1.8sin(pi*x1)-1.2x2-.6x2^3",
        "basis":"Integrated degree2 B-splines with known boundary[-1,1] and four equally spaced internal knots;7 functions per input.",
        "penalty":"ridge/2 times coefficient norm squared + 1e-3/2 times squared second coefficient differences;unpenalized intercept",
        "constraints":"First coefficient block >=0,second <=0,third unrestricted;outside-domain evaluation rejected.",
        "selection_ridge_grid":[1e-4,1e-3,1e-2],"selection_metric":"validation log loss"},
        "elapsed_seconds":perf_counter()-start,
        "maximum_reconstruction_error":float(df.native_reconstruction_error.max()),
        "maximum_constrained_grid_violation":float(df[df.model=="constrained"].shape_violation_rms.max()),
        "coefficient_sign_checks_passed":True,
        "scope":"Analytic basis/sign argument gives domain-wide monotonicity;the grid is a numerical implementation check."}
    write_json(output/"report.json",report)
    print(summary.to_string(index=False),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path)
    run(parser.parse_args().output)

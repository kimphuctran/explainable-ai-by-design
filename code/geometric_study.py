"""Known-paraboloid experiment: prediction, extension, and coordinate geometry."""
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
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from design_models import (MODEL_GRIDS, StructuredLogit, make_model, probability_metrics,
                           versions, write_json)

HERE=Path(__file__).resolve().parent


def phi(U):
    U=np.asarray(U,float)
    return np.column_stack([U,.5*np.sum(U*U,axis=1)])


def true_score(U):
    a,b=np.asarray(U).T
    return .2+1.6*a-1.2*b+a*b-.5*a*a+.25*b*b


def true_coordinate_gradient(U):
    a,b=np.asarray(U).T
    return np.column_stack([1.6+b-a,-1.2+a+.5*b])


def tangent_geometry(U):
    U=np.asarray(U,float)
    J=np.zeros((len(U),3,2))
    J[:,:2,:]=np.eye(2)
    J[:,2,:]=U
    G=np.einsum("ndi,ndj->nij",J,J)
    normal=np.column_stack([-U,np.ones(len(U))])
    normal/=np.linalg.norm(normal,axis=1,keepdims=True)
    return J,G,normal


def metric_solve(G, gradient):
    # NumPy >=2 treats a two-dimensional right-hand side as a matrix.
    return np.linalg.solve(G,gradient[...,None])[...,0]


def nearest_coordinates(X):
    """Nearest point on the full paraboloid, no clipping to the sampled square.

    The minimizing coordinate is parallel to x[:2]. Its length r solves
    .5*r^3+(1-x3)*r-||x[:2]||=0.  Positive radius has a unique positive root.
    The axis above the focal height has nonunique projection and is rejected.
    The normal-derivative audit uses a much smaller tubular neighborhood.
    """
    X=np.asarray(X,float)
    radius=np.linalg.norm(X[:,:2],axis=1)
    if np.any((radius<1e-14)&(X[:,2]>=1)):
        raise ValueError("Projection is not unique on this part of the vertical axis.")
    low=np.zeros(len(X))
    high=radius+np.sqrt(2*np.maximum(X[:,2]-1,0))+2
    for _ in range(70):
        middle=.5*(low+high)
        f=.5*middle**3+(1-X[:,2])*middle-radius
        high=np.where(f>0,middle,high)
        low=np.where(f>0,low,middle)
    r=.5*(low+high)
    return X[:,:2]*(r/np.maximum(radius,1e-300))[:,None]


def polynomial(U):
    a,b=np.asarray(U).T
    return np.column_stack([a,b,a*a,a*b,b*b])


class ChartLogit:
    def __init__(self, chart="oracle", ridge=1e-3):
        self.chart,self.ridge=chart,ridge

    def coordinates(self,X):
        return nearest_coordinates(X) if self.chart=="oracle" else self.pca_.transform(X)

    def fit(self,X,y):
        t0=perf_counter()
        if self.chart=="pca": self.pca_=PCA(n_components=2,svd_solver="full").fit(X)
        U=self.coordinates(X)
        self.model_=StructuredLogit(kind="linear",smooth=0,ridge=self.ridge).fit(polynomial(U),y)
        self.fit_info_=dict(self.model_.fit_info_)
        self.fit_info_["fit_seconds"]=perf_counter()-t0
        return self

    def scores(self,X):
        return self.model_.scores(polynomial(self.coordinates(X)))

    def predict_proba(self,X):
        return self.model_.predict_proba(polynomial(self.coordinates(X)))

    def reconstruction_error(self,X):
        P=polynomial(self.coordinates(X))
        z=self.model_.scores(P)
        reconstructed=self.model_.intercept_+self.model_.components(P).sum(1)
        return float(np.max(np.abs(z-reconstructed)))


def score(model,X):
    z=model.scores(X)
    return z[:,1]-z[:,0]


def geometry_mechanism(output):
    grid=np.linspace(-.8,.8,31)
    U=np.array(np.meshgrid(grid,grid)).reshape(2,-1).T
    X=phi(U)
    J,G,n=tangent_geometry(U)
    gu=true_coordinate_gradient(U)
    intrinsic=np.einsum("nij,nj->ni",J,metric_solve(G,gu))
    base=np.column_stack([gu,np.zeros(len(U))])
    tangent_base=base-n*np.sum(base*n,axis=1,keepdims=True)
    rows=[]
    for c in (-10.,-2.,0.,2.,10.):
        gradient=base+c*np.column_stack([-U,np.ones(len(U))])
        tangent=gradient-n*np.sum(gradient*n,axis=1,keepdims=True)
        ambient_score=true_score(U)+c*(X[:,2]-.5*np.sum(X[:,:2]**2,axis=1))
        rows.append({"extension_c":c,
            "max_on_manifold_score_difference":float(np.max(np.abs(ambient_score-true_score(U)))),
            "normal_derivative_rms":float(np.sqrt(np.mean(np.sum(gradient*n,axis=1)**2))),
            "max_tangent_difference":float(np.max(np.linalg.norm(tangent-tangent_base,axis=1))),
            "max_intrinsic_formula_error":float(np.max(np.linalg.norm(tangent-intrinsic,axis=1)))})
    ext=pd.DataFrame(rows)
    ext.to_csv(output/"extension_audit.csv",index=False)
    A=np.diag([1.,10.])
    Jv=np.einsum("nij,jk->nik",J,A)
    Gv=np.einsum("ji,njk,kl->nil",A,G,A)
    gv=gu@A
    transported=np.einsum("nij,nj->ni",Jv,metric_solve(Gv,gv))
    naive=np.einsum("nij,nj->ni",Jv,gv)
    naive_original=np.einsum("nij,nj->ni",J,gu)
    condition=pd.DataFrame({"u1":U[:,0],"u2":U[:,1],
        "condition_G":np.linalg.cond(G),"condition_Gv":np.linalg.cond(Gv),
        "correct_transport_error":np.linalg.norm(transported-intrinsic,axis=1),
        "naive_coordinate_transport_error":np.linalg.norm(naive-naive_original,axis=1)})
    condition.to_csv(output/"coordinate_audit.csv",index=False)
    point=np.array([[.5,-.5]])
    jp,gp,np_=tangent_geometry(point)
    known=np.einsum("nij,nj->ni",jp,metric_solve(gp,true_coordinate_gradient(point)))[0]
    assert np.allclose(known,[41/120,-83/120,31/60],atol=1e-12)
    tube=X+.05*n
    recovered=nearest_coordinates(tube)
    stationarity=(recovered-tube[:,:2]
                  +(.5*np.sum(recovered**2,axis=1)-tube[:,2])[:,None]*recovered)
    assert np.max(np.abs(recovered-U))<1e-10
    checks={"max_projection_coordinate_error_on_normal_tube":float(np.max(np.abs(recovered-U))),
            "max_projection_stationarity_residual":float(np.max(np.abs(stationarity))),
            "max_metric_transport_error":float(condition.correct_transport_error.max()),
            "max_naive_coordinate_transport_error":float(condition.naive_coordinate_transport_error.max()),
            "metric_condition_median":float(condition.condition_G.median()),
            "rescaled_metric_condition_median":float(condition.condition_Gv.median()),
            "worked_point":{"u":[.5,-.5],"score":float(true_score(point)[0]),
                            "coordinate_gradient":true_coordinate_gradient(point)[0],
                            "tangent_gradient":known},
            "extensions":ext.to_dict(orient="records")}
    return checks,ext,condition


def make_plots(output,summary,extension,condition):
    plt.rcParams.update({"font.size":9.5,"axes.spines.top":False,"axes.spines.right":False})
    names=["linear","gam","forest","oracle_chart","pca_chart"]
    fig,axes=plt.subplots(3,1,figsize=(4.8,6.1),layout="constrained")
    b=summary.set_index("model").loc[names]
    for ax,column,title in zip(axes,
        ["true_logit_rmse_mean","tangent_direction_rmse_mean","normal_quotient_rms_mean"],
        ["Known logit error","Tangent-direction error","Normal finite difference"]):
        ax.barh(np.arange(5),b[column],xerr=b[column.replace("_mean","_sd")],capsize=3,
                color=["#17365d","#237a57","#a83f3c","#9b6a17","#8154a2"])
        ax.set_yticks(np.arange(5),["Linear","Spline","Forest","Known chart","PCA chart"])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("RMS score units" if column=="true_logit_rmse_mean" else "RMS score units / distance")
    fig.savefig(output/"geometry_model_comparison.pdf")
    fig.savefig(output/"geometry_model_comparison.png",dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(4.8,5.1),layout="constrained")
    axes[0].plot(extension.extension_c,extension.normal_derivative_rms,"o-",color="#a83f3c",label="Normal derivative RMS")
    axes[0].plot(extension.extension_c,extension.max_tangent_difference,"s--",color="#237a57",label="Tangent change (maximum)")
    axes[0].set_xlabel("Unobserved extension coefficient c")
    axes[0].set_ylabel("Score derivative")
    axes[0].set_title("Same scores on the paraboloid")
    axes[0].legend(frameon=False)
    axes[1].boxplot([condition.condition_G,condition.condition_Gv],
                    tick_labels=["Original chart","Rescaled chart"],showfliers=False,whis=1.5,
                    medianprops={"color":"#237a57","linewidth":2})
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Metric condition number")
    axes[1].set_title("Same geometry, different coordinates")
    fig.savefig(output/"geometry_extension_and_metric.pdf")
    fig.savefig(output/"geometry_extension_and_metric.png",dpi=180)
    plt.close(fig)


def run(output_dir=None):
    output=Path(output_dir or HERE.parent/"results/geometry")
    output.mkdir(parents=True,exist_ok=True)
    rows,selection,derivatives=[],[],[]
    total=perf_counter()
    names=["linear","gam","forest","oracle_chart","pca_chart"]
    titles=["Ambient linear","Ambient spline","Random forest","Known chart","PCA chart"]
    with threadpool_limits(limits=1):
        for repetition in range(5):
            rng=np.random.default_rng(6000+repetition)
            U=rng.uniform(-1,1,size=(5400,2))
            X=phi(U)
            truth=true_score(U)
            y=rng.binomial(1,expit(truth))
            train=np.arange(1000)
            validation=np.arange(1000,1400)
            test=np.arange(1400,5400)
            probes=rng.uniform(-.8,.8,size=(200,2))
            xp=phi(probes)
            J,G,normal=tangent_geometry(probes)
            target_gradient=true_coordinate_gradient(probes)/np.sqrt(np.diagonal(G,axis1=1,axis2=2))
            for name in names:
                grid=([{"ridge":r} for r in (1e-4,1e-3,1e-2)]
                      if name.endswith("chart") else MODEL_GRIDS[name])
                losses=[]
                for params in grid:
                    model=(ChartLogit("oracle" if name=="oracle_chart" else "pca",**params)
                           if name.endswith("chart") else make_model(name,params,repetition))
                    model.fit(X[train],y[train])
                    loss=probability_metrics(y[validation],model.predict_proba(X[validation]))["log_loss"]
                    losses.append(loss)
                    selection.append({"repetition":repetition,"model":name,"parameters":str(params),
                                      "validation_log_loss":loss})
                params=grid[int(np.argmin(losses))]
                model=(ChartLogit("oracle" if name=="oracle_chart" else "pca",**params)
                       if name.endswith("chart") else make_model(name,params,repetition))
                # The validation rows are included only after hyperparameters are fixed.
                model.fit(X[:1400],y[:1400])
                p=model.predict_proba(X[test])
                s=score(model,X[test])
                native=None
                if isinstance(model,ChartLogit): native=model.reconstruction_error(X[test])
                elif isinstance(model,StructuredLogit):
                    native=float(np.max(np.abs(model.scores(X[test])-model.intercept_-model.components(X[test]).sum(1))))
                metrics=probability_metrics(y[test],p)
                pstar=expit(truth[test])
                pp=np.clip(p[:,1],1e-12,1-1e-12)
                conditional_excess=np.mean(pstar*np.log(pstar/pp)+(1-pstar)*np.log((1-pstar)/(1-pp)))
                for h in (1e-2,1e-3,1e-4):
                    estimated=[]
                    for j in range(2):
                        shift=np.zeros(2);shift[j]=h
                        estimated.append((score(model,phi(probes+shift))-score(model,phi(probes-shift)))
                                         /(2*h*np.sqrt(G[:,j,j])))
                    estimated=np.column_stack(estimated)
                    normal_quotient=(score(model,xp+h*normal)-score(model,xp-h*normal))/(2*h)
                    item={"repetition":repetition,"model":name,"step":h,
                          "tangent_direction_rmse":float(np.sqrt(np.mean((estimated-target_gradient)**2))),
                          "normal_quotient_rms":float(np.sqrt(np.mean(normal_quotient**2)))}
                    derivatives.append(item)
                    if h==1e-3: main_derivative=item
                rows.append({"repetition":repetition,"model":name,"selected_parameters":str(params),
                             **metrics,"true_logit_rmse":float(np.sqrt(np.mean((s-truth[test])**2))),
                             "conditional_excess_log_loss":float(conditional_excess),
                             "native_reconstruction_error":native,
                             "fit_seconds":model.fit_info_["fit_seconds"],
                             **{k:main_derivative[k] for k in ("tangent_direction_rmse","normal_quotient_rms")}})
                print(f"geometry seed{repetition} {name}: logloss={metrics['log_loss']:.5f}; "
                      f"scoreRMSE={rows[-1]['true_logit_rmse']:.5f}",flush=True)
        mechanism,extension,condition=geometry_mechanism(output)
    results=pd.DataFrame(rows)
    results.to_csv(output/"replicates.csv",index=False)
    pd.DataFrame(selection).to_csv(output/"validation_selection.csv",index=False)
    pd.DataFrame(derivatives).to_csv(output/"directional_step_audit.csv",index=False)
    summary=results.groupby("model").agg(
        log_loss_mean=("log_loss","mean"),log_loss_sd=("log_loss","std"),
        true_logit_rmse_mean=("true_logit_rmse","mean"),
        true_logit_rmse_sd=("true_logit_rmse","std"),
        conditional_excess_log_loss_mean=("conditional_excess_log_loss","mean"),
        tangent_direction_rmse_mean=("tangent_direction_rmse","mean"),
        tangent_direction_rmse_sd=("tangent_direction_rmse","std"),
        normal_quotient_rms_mean=("normal_quotient_rms","mean"),
        normal_quotient_rms_sd=("normal_quotient_rms","std"),
        maximum_reconstruction_error=("native_reconstruction_error","max"),
        fit_seconds_mean=("fit_seconds","mean")).reset_index()
    summary.to_csv(output/"model_summary.csv",index=False)
    make_plots(output,summary,extension,condition)
    report={"versions":versions(),"protocol":{"seeds":list(range(6000,6005)),
        "training_rows":1000,"validation_rows":400,"test_rows":4000,
        "refit_rows_after_selection":1400,"independent_replicates":5,
        "sampling":"Uniform[-1,1]^2 mapped to the full smooth paraboloid.",
        "truth":"q=.2+1.6u1-1.2u2+u1u2-.5u1^2+.25u2^2;Y~Bernoulli(sigmoid(q)).",
        "primary_directional_step":1e-3,"directional_probe_region":"[-.8,.8]^2",
        "chart_scope":"Oracle geometry is supplied; PCA is a finite-sample proxy on this symmetric graph.",
        "forest_scope":"Finite-step quotients are reported; the forest is not differentiable at split boundaries."},
        "elapsed_seconds":perf_counter()-total,"mechanism_checks":mechanism,
        "native_maximum_reconstruction_error":float(results.native_reconstruction_error.max())}
    write_json(output/"report.json",report)
    print(summary.to_string(index=False),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path)
    run(parser.parse_args().output)

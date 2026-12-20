"""Nested real-data comparison with separate explanation audits.

Run from this directory: python comparative_benchmark.py
The default results path is ../results/real. No outer-test values select a model.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from data_audits import steel_algebraic_audit, query_relation_residuals
from design_models import (MODEL_GRIDS, MODEL_LABELS, StructuredLogit, make_model,
                           probability_metrics, versions, write_json)


HERE = Path(__file__).resolve().parent
PALETTE = ["#17365d", "#237a57", "#9b6a17", "#417e91", "#8154a2", "#a83f3c", "#555555"]
NATIVE_MODELS = ("linear", "gam", "sparse_gam", "pair_gam")
REFIT_MODELS = ("linear", "gam", "sparse_gam")
CLIP_LEVELS = (1e-2, 1e-4, 1e-6, 1e-12)


def homa_audit(csv_path):
    """Observed arithmetic/rounding check, not a clinical structural equation."""
    rows=[]
    with Path(csv_path).open(newline="") as handle:
        for index,row in enumerate(csv.DictReader(handle)):
            glucose,insulin,homa=(Decimal(row[name]) for name in ("Glucose","Insulin","HOMA"))
            standard=glucose*insulin/Decimal(405)
            observed_formula=glucose*insulin*Decimal("0.0555")/Decimal("22.5")
            half_unit=Decimal("0.5")*(Decimal(10)**homa.as_tuple().exponent)
            rows.append({"row":index,"Glucose":float(glucose),"Insulin":float(insulin),
                "recorded_HOMA":float(homa),"glucose_insulin_over_405":float(standard),
                "error_against_over_405":float(homa-standard),
                "observed_scaled_product":float(observed_formula),
                "error_against_scaled_product":float(homa-observed_formula),
                "half_last_recorded_decimal_unit":float(half_unit),
                "over_405_agrees_at_recorded_precision":abs(homa-standard)<=half_unit,
                "scaled_product_agrees_at_recorded_precision":abs(homa-observed_formula)<=half_unit})
    frame=pd.DataFrame(rows)
    summary={"rows":len(rows),"formula_checked":"Glucose*Insulin/405",
        "max_absolute_error_over_405":float(frame.error_against_over_405.abs().max()),
        "over_405_rows_agreeing_at_recorded_precision":int(frame.over_405_agrees_at_recorded_precision.sum()),
        "observed_alternative":"Glucose*Insulin*0.0555/22.5 = 0.999*Glucose*Insulin/405",
        "max_absolute_error_scaled_product":float(frame.error_against_scaled_product.abs().max()),
        "scaled_product_rows_agreeing_at_recorded_precision":int(frame.scaled_product_agrees_at_recorded_precision.sum()),
        "rounding_rule":"At most half one unit in the last decimal place present in each original CSV HOMA cell.",
        "scope":"Observed arithmetic dependence in the released file; no causal or clinical identity is assumed."}
    return rows,summary


def load_data():
    datafile = HERE/"data/steel_plates/Faults.NNA"
    namesfile = HERE/"data/steel_plates/Faults27x7_var"
    a = np.loadtxt(datafile)
    names = namesfile.read_text().splitlines()
    assert a.shape == (1941,34) and np.all(a[:,27:].sum(1) == 1)
    steel = {"name":"steel", "X":a[:,:27],"y":a[:,27:].argmax(1),
             "features":names[:27],"classes":names[27:],"contrast":(2,6),
             "source":"Buscema, Terzi and Tastle (2010), doi:10.24432/C5J88N",
             "source_sha256":hashlib.sha256(datafile.read_bytes()).hexdigest(),
             "endpoint":"Recorded fault type among seven types; no fault-free class."}
    csv_path=HERE/"data/coimbra/dataR2.csv"
    d=pd.read_csv(csv_path)
    assert d.shape==(116,10) and not d.isna().any().any()
    features=[name for name in d.columns if name!="Classification"]
    assert len(features)==9 and set(d.Classification.unique())=={1,2}
    check_rows,check_summary=homa_audit(csv_path)
    coimbra={"name":"coimbra","X":d[features].to_numpy(float),
            "y":(d.Classification.to_numpy()==2).astype(int),
            "features":features,"classes":["healthy_control","patient"],
            "contrast":(1,0),"source":"Patricio et al. (2018), doi:10.24432/C52P59",
            "source_sha256":hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            "endpoint":"Released case-control status: breast-cancer patient versus healthy control; not prospective risk.",
            "original_target_coding":"Classification1=healthy control,2=patient; analysisY1=patient,Y0=healthy control",
            "homa_check_rows":check_rows,"homa_check":check_summary}
    steel["interaction_pairs"] = [(4,13),(5,6),(8,9)]
    coimbra["interaction_pairs"] = [(0,1),(2,3),(5,7)]
    for data in (steel,coimbra):
        data["interaction_names"] = [[data["features"][j],data["features"][k]] for j,k in data["interaction_pairs"]]
    return [steel,coimbra]


def contrast(model, X, k, r):
    z = model.scores(X)
    return z[:,k]-z[:,r]


def fit_local(U, y, weights, keep=None):
    """Weighted ridge with an unpenalized intercept; sum(weights) normalization."""
    if keep is None: keep = np.arange(U.shape[1])
    D = np.column_stack([np.ones(len(U)),U[:,keep]])
    w = weights/weights.sum()
    penalty = np.eye(D.shape[1])*1e-3
    penalty[0,0] = 0
    beta = np.linalg.solve(D.T@(D*w[:,None])+penalty,D.T@(w*y))
    full = np.zeros(U.shape[1]+1)
    full[0],full[1+keep] = beta[0],beta[1:]
    return full


def _surrogate_metrics(U, target, weights, target0, n_fit):
    begin=perf_counter()
    full=fit_local(U[:n_fit],target[:n_fit],weights[:n_fit])
    selected=np.argsort(np.abs(full[1:]))[-5:]
    reduced=fit_local(U[:n_fit],target[:n_fit],weights[:n_fit],selected)
    elapsed=perf_counter()-begin
    mean=np.average(target[n_fit:],weights=weights[n_fit:])
    sd=float(np.sqrt(np.average((target[n_fit:]-mean)**2,weights=weights[n_fit:])))
    for kind,beta in (("full",full),("top5",reduced)):
        error=beta[0]+U[n_fit:]@beta[1:]-target[n_fit:]
        rmse=float(np.sqrt(np.average(error**2,weights=weights[n_fit:])))
        yield kind,beta,{"weighted_rmse":rmse,"anchor_error":abs(float(beta[0]-target0)),
            "normalized_rmse":rmse/sd if sd>1e-10 else None,"target_sd":sd,
            "nonzero_slopes":int(np.sum(np.abs(beta[1:])>1e-12)),
            "joint_full_top5_fit_seconds":elapsed}


def local_audit(data, models, train, test, output, fold):
    """Common queries on every outer fold; bounded probability and log-score targets."""
    X,features=data["X"],data["features"]
    k,r=data["contrast"]
    anchors=np.sort(np.random.default_rng(2027+fold).choice(test,size=min(16,len(test)),replace=False))
    scaler=StandardScaler().fit(X[train]); Ztr=scaler.transform(X[train])
    categorical=np.array([len(np.unique(X[train,j]))<=3 for j in range(X.shape[1])])
    numeric=~categorical
    lo,hi=Ztr.min(0),Ztr.max(0)
    pool_size=min(128,len(train),max(2*(X.shape[1]+2),len(train)//2))
    pool_size=2*(pool_size//2); n_fit=pool_size//2
    if fold==0:
        case=int(anchors[0]); case_rows,case_summary=[],[]
        for name in NATIVE_MODELS:
            model=models[name]
            terms=model.components(X[case:case+1])[0]
            values=terms[:,k]-terms[:,r]
            intercept=float(model.intercept_[k]-model.intercept_[r])
            target=float(contrast(model,X[case:case+1],k,r)[0])
            for j,indices in enumerate(model.map_.term_features_):
                case_rows.append({"dataset":data["name"],"row":case,"model":name,
                    "feature":" × ".join(features[i] for i in indices),
                    "raw_values":json.dumps({features[i]:float(X[case,i]) for i in indices}),
                    "component_order":len(indices),"contribution":float(values[j])})
            case_summary.append({"dataset":data["name"],"row":case,"model":name,
                "true_class":int(data["y"][case]),"contrast_numerator":data["classes"][k],
                "contrast_denominator":data["classes"][r],"intercept":intercept,
                "contribution_sum":float(values.sum()),"target_score":target,
                "reconstruction_error":abs(intercept+values.sum()-target),
                "numerator_probability":float(model.predict_proba(X[case:case+1])[0,k])})
        pd.DataFrame(case_rows).to_csv(output/f"{data['name']}_native_case_components.csv",index=False)
        pd.DataFrame(case_summary).to_csv(output/f"{data['name']}_native_case_summary.csv",index=False)
    rows,clipping,relations,coefficients=[],[],[],[]
    slope_groups=defaultdict(list)
    for anchor in anchors:
        z0=scaler.transform(X[anchor:anchor+1])[0]
        distance=np.linalg.norm(Ztr-z0,axis=1)
        near=np.argsort(distance)[:pool_size]
        h=max(float(np.median(distance[near])),1e-8)
        for repetition in range(5):
            rng=np.random.default_rng(10000+1000*fold+100*int(anchor)+repetition)
            observed=Ztr[near[rng.permutation(pool_size)]]
            ambient=np.tile(z0,(pool_size,1))
            ambient[:,numeric]+=rng.normal(0,h/np.sqrt(numeric.sum()),size=(pool_size,numeric.sum()))
            ambient=np.clip(ambient,lo,hi)
            for neighborhood,Z in (("empirical",observed),("ambient",ambient)):
                U=Z-z0; weights=np.exp(-.5*np.sum(U*U,axis=1)/h**2)
                raw=scaler.inverse_transform(Z)
                common={"dataset":data["name"],"outer_fold":fold,"anchor":int(anchor),
                    "neighborhood":neighborhood,"repetition":repetition,
                    "fitting_queries":n_fit,"evaluation_queries":pool_size-n_fit,
                    "training_neighbor_fraction":pool_size/len(train),
                    "mean_evaluation_radius":float(np.linalg.norm(U[n_fit:],axis=1).mean())}
                relations.extend({**common,**entry} for entry in query_relation_residuals(data,raw))
                for name,model in models.items():
                    probability=model.predict_proba(raw)
                    probability0=model.predict_proba(X[anchor:anchor+1])[0]
                    targets=(("score_contrast",contrast(model,raw,k,r),float(contrast(model,X[anchor:anchor+1],k,r)[0])),
                        ("probability_contrast",probability[:,k]-probability[:,r],float(probability0[k]-probability0[r])))
                    for scale,target,target0 in targets:
                        native=None
                        if scale=="score_contrast" and isinstance(model,StructuredLogit):
                            term=model.components(raw)
                            account=model.intercept_[k]-model.intercept_[r]+(term[:,:,k]-term[:,:,r]).sum(1)
                            native=float(np.max(np.abs(account-target)))
                        for kind,beta,metric in _surrogate_metrics(U,target,weights,target0,n_fit):
                            rows.append({**common,"model":name,"target_scale":scale,"surrogate":kind,
                                         "native_max_reconstruction_error":native,**metric})
                            key=(int(anchor),name,scale,neighborhood,kind)
                            slope_groups[key].append(beta[1:])
                            if fold==0:
                                coefficients.extend({"dataset":data["name"],"outer_fold":fold,"anchor":int(anchor),
                                    "model":name,"target_scale":scale,"neighborhood":neighborhood,"surrogate":kind,
                                    "repetition":repetition,"feature":feature,"coefficient":float(beta[j+1])}
                                    for j,feature in enumerate(features))
                    if name in ("tree","forest"):
                        for epsilon in CLIP_LEVELS:
                            target=np.log(np.maximum(probability[:,k],epsilon))-np.log(np.maximum(probability[:,r],epsilon))
                            target0=float(np.log(max(probability0[k],epsilon))-np.log(max(probability0[r],epsilon)))
                            for kind,_,metric in _surrogate_metrics(U,target,weights,target0,n_fit):
                                clipping.append({**common,"model":name,"clip_level":epsilon,"surrogate":kind,**metric})
    stability=[]
    for (anchor,name,scale,neighborhood,kind),betas in slope_groups.items():
        stability.append({"dataset":data["name"],"outer_fold":fold,"anchor":anchor,"model":name,
            "target_scale":scale,"neighborhood":neighborhood,"surrogate":kind,
            "mc_slope_rms":float(np.sqrt(np.var(betas,axis=0).sum()))})
    if fold==0:
        pd.DataFrame(coefficients).to_csv(output/f"{data['name']}_local_coefficients.csv",index=False)
    return pd.DataFrame(rows),pd.DataFrame(stability),pd.DataFrame(clipping),pd.DataFrame(relations)


def correlated_groups(X, threshold=.85):
    correlation = np.nan_to_num(np.corrcoef(X,rowvar=False))
    parent = list(range(X.shape[1]))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(parent)):
        for j in range(i):
            if abs(correlation[i,j]) >= threshold:
                parent[find(i)] = find(j)
    groups = {}
    for j in range(len(parent)): groups.setdefault(find(j),[]).append(j)
    return list(groups.values())


def refit_sensitivity(data, selected, train, test, output, fold, repeats):
    """Stratified refits within each outer fold; fixed reference, groups, and tuning."""
    X,y,k,r=data["X"],data["y"],*data["contrast"]
    anchors=np.sort(np.random.default_rng(2041+fold).choice(test,size=min(30,len(test)),replace=False))
    groups=correlated_groups(X[train])
    membership=[{"dataset":data["name"],"outer_fold":fold,"group":j,"feature":data["features"][i]}
                for j,g in enumerate(groups) for i in g]
    pd.DataFrame(membership).to_csv(output/f"{data['name']}_correlation_groups.csv",
                                   index=False,mode="w" if fold==0 else "a",header=fold==0)
    all_rows,summary,diagnostics=[],[],[]
    for name in REFIT_MODELS:
        terms,intercepts,residuals=[],[],[]
        for repetition in range(repeats):
            rng=np.random.default_rng(3000+100*fold+repetition)
            index=np.concatenate([rng.choice(train[y[train]==c],size=np.sum(y[train]==c),replace=True) for c in np.unique(y)])
            model=make_model(name,selected[name],500+repetition).fit(X[index],y[index])
            diagnostics.append({"dataset":data["name"],"outer_fold":fold,"model":name,
                                "refit":repetition,**model.fit_info_})
            reference=model.components(X[train]).mean(0)
            centered=model.components(X[anchors])-reference[None,:,:]
            a=centered[:,:,k]-centered[:,:,r]
            b=model.intercept_[k]-model.intercept_[r]+reference[:,k].sum()-reference[:,r].sum()
            terms.append(a);intercepts.append(b)
            residuals.append(float(np.max(np.abs(b+a.sum(1)-contrast(model,X[anchors],k,r)))))
            for t,anchor in enumerate(anchors):
                all_rows.append({"dataset":data["name"],"outer_fold":fold,"model":name,
                    "refit":repetition,"anchor":int(anchor),
                    **{feature:float(a[t,j]) for j,feature in enumerate(data["features"])}})
        terms=np.asarray(terms)
        grouped=np.stack([terms[:,:,g].sum(2) for g in groups],axis=2)
        summary.append({"dataset":data["name"],"outer_fold":fold,"model":name,"bootstrap_refits":repeats,
            "anchors":len(anchors),"feature_groups":len(groups),
            "individual_term_rms":float(np.sqrt(terms.var(0).sum(1).mean())),
            "grouped_term_rms":float(np.sqrt(grouped.var(0).sum(1).mean())),
            "intercept_sd":float(np.std(intercepts)),"max_reconstruction_error":max(residuals)})
    pd.DataFrame(all_rows).to_csv(output/f"{data['name']}_refit_terms.csv",
                                  index=False,mode="w" if fold==0 else "a",header=fold==0)
    pd.DataFrame(summary).to_csv(output/f"{data['name']}_refit_summary.csv",
                                 index=False,mode="w" if fold==0 else "a",header=fold==0)
    print(f"{data['name']} fold {fold}: {repeats} bootstrap refits per native family completed.",flush=True)
    return summary,diagnostics


def make_plots(output, folds, local, sensitivity):
    plt.rcParams.update({"font.size":9.5,"axes.spines.top":False,"axes.spines.right":False})
    order=list(MODEL_GRIDS)
    labels=["Linear","Spline","Group","Pairwise","Tree","Forest","Boosted"]
    fig,axes=plt.subplots(2,1,figsize=(4.8,5.),layout="constrained")
    for ax,dataset,title in zip(axes,("steel","coimbra"),("Steel (7 classes)","Coimbra (2 classes)")):
        block=folds[folds.dataset==dataset]
        for j,(name,color) in enumerate(zip(order,PALETTE)):
            values=block[block.model==name].log_loss.to_numpy()
            ax.scatter(values,np.full(len(values),j),color=color,alpha=.7,s=19)
            ax.plot([values.mean()]*2,[j-.2,j+.2],color=color,lw=3)
        ax.set_yticks(range(len(order)),labels);ax.invert_yaxis()
        ax.set_xlabel("Held-out log loss");ax.set_title(title)
    fig.savefig(output/"real_predictive_comparison.pdf")
    fig.savefig(output/"real_predictive_comparison.png",dpi=180);plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(4.8,4.7),layout="constrained")
    for column,(dataset,title) in enumerate(zip(("steel","coimbra"),("Steel probability contrast","Coimbra probability contrast"))):
        block=local[(local.dataset==dataset)&(local.model=="forest")&(local.target_scale=="probability_contrast")]
        xpos=np.arange(2)
        for row,(metric,ylabel) in enumerate((("weighted_rmse","Local RMSE"),("anchor_error","Anchor error"))):
            ax=axes[row,column]
            for k,kind in enumerate(("full","top5")):
                means,sd=[],[]
                for q in ("empirical","ambient"):
                    values=block[(block.surrogate==kind)&(block.neighborhood==q)].groupby("outer_fold")[metric].mean()
                    means.append(values.mean());sd.append(values.std() if len(values)>1 else 0.)
                ax.bar(xpos+(k-.5)*.32,means,yerr=sd,capsize=2,width=.30,color=PALETTE[k],
                       label="Full" if k==0 else "Five slopes")
            ax.set_xticks(xpos,["Observed","Ambient"]);ax.set_ylabel(ylabel)
            if row==0:ax.set_title(title,fontsize=9)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.savefig(output/"real_local_fidelity.pdf")
    fig.savefig(output/"real_local_fidelity.png",dpi=180);plt.close(fig)

    sensitivity=pd.DataFrame(sensitivity)
    fig,axes=plt.subplots(1,2,figsize=(4.8,3.),layout="constrained")
    for ax,dataset,title in zip(axes,("steel","coimbra"),("Steel","Coimbra")):
        b=sensitivity[sensitivity.dataset==dataset]
        x=np.arange(3)
        for offset,metric,label,color in ((-.16,"individual_term_rms","Feature terms",PALETTE[0]),
                                          (.16,"grouped_term_rms","Correlation groups",PALETTE[1])):
            summaries=b.groupby("model")[metric].agg(["mean","std"]).reindex(REFIT_MODELS)
            ax.bar(x+offset,summaries["mean"],yerr=summaries["std"].fillna(0),capsize=2,
                   width=.3,label=label,color=color)
        ax.set_xticks(x,["Lin.","Spline","Group"]);ax.set_ylabel("RMS score units");ax.set_title(title)
        upper=b[["individual_term_rms","grouped_term_rms"]].max().max()
        ax.set_ylim(0,1.35*upper)
    axes[0].legend(frameon=False,fontsize=8,loc="upper right")
    fig.savefig(output/"real_refit_sensitivity.pdf")
    fig.savefig(output/"real_refit_sensitivity.png",dpi=180);plt.close(fig)


def run(output_dir=None, quick=False, bootstrap_repeats=50):
    output=Path(output_dir or HERE.parent/"results/real")
    output.mkdir(parents=True,exist_ok=True)
    rows,predictions,selections,memberships,inner_memberships,fit_details=[],[],[],[],[],[]
    local_all,stability_all,clipping_all,relations_all,sensitivity,refit_diagnostics=[],[],[],[],[],[]
    provenance=[]
    total_start=perf_counter()
    steel_algebraic_audit().to_csv(output/"steel_algebraic_audit.csv",index=False)
    with threadpool_limits(limits=1):
        for data in load_data():
            X,y=data["X"],data["y"]
            assert np.isfinite(X).all()
            provenance.append({k:v for k,v in data.items() if k not in ("X","y","homa_check_rows")}
                              |{"rows":len(y),"class_counts":np.bincount(y).tolist()})
            if "homa_check_rows" in data:
                pd.DataFrame(data["homa_check_rows"]).to_csv(output/"coimbra_homa_check.csv",index=False)
            outer=StratifiedKFold(5,shuffle=True,random_state=20261220)
            data_local,data_stability=[],[]
            for fold,(train,test) in enumerate(outer.split(X,y)):
                if quick and fold>0:break
                inner=list(StratifiedKFold(3,shuffle=True,random_state=810+fold).split(X[train],y[train]))
                for partition,index in (("train",train),("test",test)):
                    memberships.extend({"dataset":data["name"],"outer_fold":fold,"row":int(i),"partition":partition} for i in index)
                for inner_fold,(a,b) in enumerate(inner):
                    assert not set(train[a]).intersection(test) and not set(train[b]).intersection(test)
                    for partition,index in (("train",train[a]),("validation",train[b])):
                        inner_memberships.extend({"dataset":data["name"],"outer_fold":fold,
                            "inner_fold":inner_fold,"row":int(i),"partition":partition} for i in index)
                models,chosen={},{}
                for name,grid in MODEL_GRIDS.items():
                    search_start=perf_counter();candidate_losses=[]
                    for candidate,base_parameters in enumerate(grid):
                        parameters=base_parameters|({"interactions":data["interaction_pairs"]} if name=="pair_gam" else {})
                        validation_losses,active=[],[]
                        for inner_fold,(a,b) in enumerate(inner):
                            model=make_model(name,parameters,100+fold).fit(X[train[a]],y[train[a]])
                            fit_details.append({"dataset":data["name"],"outer_fold":fold,
                                "inner_fold":inner_fold,"model":name,"candidate":candidate,"stage":"selection",**model.fit_info_})
                            validation_losses.append(probability_metrics(y[train[b]],model.predict_proba(X[train[b]]))["log_loss"])
                            if isinstance(model,StructuredLogit):active.append(model.complexity()["active_main_blocks"])
                        candidate_losses.append(float(np.mean(validation_losses)))
                        selections.append({"dataset":data["name"],"outer_fold":fold,"model":name,"candidate":candidate,
                            "parameters":json.dumps(parameters),"inner_mean_log_loss":candidate_losses[-1],
                            "inner_mean_active_main_blocks":float(np.mean(active)) if active else None})
                    best=int(np.argmin(candidate_losses));search_seconds=perf_counter()-search_start
                    parameters=grid[best]|({"interactions":data["interaction_pairs"]} if name=="pair_gam" else {})
                    model=make_model(name,parameters,100+fold).fit(X[train],y[train])
                    fit_details.append({"dataset":data["name"],"outer_fold":fold,"inner_fold":-1,"model":name,
                                        "candidate":best,"stage":"outer_refit",**model.fit_info_})
                    t0=perf_counter();probability=model.predict_proba(X[test]);prediction_seconds=perf_counter()-t0
                    metrics=probability_metrics(y[test],probability);reconstruction=None
                    if isinstance(model,StructuredLogit):
                        z=model.scores(X[test]);terms=model.components(X[test])
                        reconstruction=float(np.max(np.abs(z-model.intercept_-terms.sum(1))))
                        assert reconstruction<1e-9 and model.map_.n_fit_==len(train)
                        assert np.allclose(model.map_.scaler_.mean_,X[train].mean(0))
                        before=model.map_.scaler_.mean_.copy()
                        model.map_.transform(np.repeat(X[test[:1]],2,axis=0)+1e6)
                        assert np.array_equal(before,model.map_.scaler_.mean_)
                    rows.append({"dataset":data["name"],"outer_fold":fold,"model":name,"train_rows":len(train),
                        "test_rows":len(test),"selected_parameters":json.dumps(parameters),**metrics,
                        "selection_seconds":search_seconds,"fit_seconds":model.fit_info_["fit_seconds"],
                        "prediction_seconds":prediction_seconds,"max_reconstruction_error":reconstruction,
                        **model.complexity(X[test])})
                    for t,index in enumerate(test):
                        predictions.append({"dataset":data["name"],"outer_fold":fold,"model":name,
                            "row":int(index),"true_class":int(y[index]),**{f"p{k}":float(v) for k,v in enumerate(probability[t])}})
                    models[name],chosen[name]=model,parameters
                    print(f"{data['name']} fold {fold} {name}: log loss {metrics['log_loss']:.6f}; selection {search_seconds:.2f}s.",flush=True)
                audit,stability,clipping,relations=local_audit(data,models,train,test,output,fold)
                data_local.append(audit);data_stability.append(stability)
                local_all.append(audit);stability_all.append(stability);clipping_all.append(clipping);relations_all.append(relations)
                refit,diagnostic=refit_sensitivity(data,chosen,train,test,output,fold,bootstrap_repeats)
                sensitivity.extend(refit);refit_diagnostics.extend(diagnostic)
            # The combined files below are authoritative; do not retain duplicate per-dataset copies.
            for suffix in ("local_fidelity.csv","local_stability.csv"):
                obsolete=output/f"{data['name']}_{suffix}"
                if obsolete.exists():obsolete.unlink()
    folds=pd.DataFrame(rows);folds.to_csv(output/"outer_folds.csv",index=False)
    pd.DataFrame(predictions).to_csv(output/"heldout_predictions.csv",index=False)
    pd.DataFrame(selections).to_csv(output/"inner_selection.csv",index=False)
    pd.DataFrame(memberships).to_csv(output/"outer_membership.csv",index=False)
    pd.DataFrame(inner_memberships).to_csv(output/"inner_membership.csv",index=False)
    fits=pd.DataFrame(fit_details);fits.to_csv(output/"solver_diagnostics.csv",index=False)
    refits=pd.DataFrame(refit_diagnostics);refits.to_csv(output/"refit_diagnostics.csv",index=False)
    local=pd.concat(local_all,ignore_index=True);local.to_csv(output/"local_fidelity.csv",index=False)
    pd.concat(stability_all).to_csv(output/"local_stability.csv",index=False)
    clipping=pd.concat(clipping_all);clipping.to_csv(output/"clipping_sensitivity.csv",index=False)
    relations=pd.concat(relations_all);relations.to_csv(output/"query_relation_residuals.csv",index=False)
    summary=folds.groupby(["dataset","model"]).agg(
        log_loss_mean=("log_loss","mean"),log_loss_sd=("log_loss","std"),accuracy_mean=("accuracy","mean"),
        balanced_accuracy_mean=("balanced_accuracy","mean"),brier_mean=("brier_sum","mean"),
        fit_seconds_mean=("fit_seconds","mean"),selection_seconds_mean=("selection_seconds","mean"),
        maximum_reconstruction_error=("max_reconstruction_error","max")).reset_index()
    summary.to_csv(output/"model_summary.csv",index=False)
    local_keys=["dataset","model","target_scale","neighborhood","surrogate"]
    local_fold=local.groupby(local_keys+["outer_fold"])[["weighted_rmse","anchor_error","nonzero_slopes"]].mean().reset_index()
    local_fold.to_csv(output/"local_fold_summary.csv",index=False)
    local_summary=local_fold.groupby(local_keys).agg(weighted_rmse=("weighted_rmse","mean"),
        weighted_rmse_sd=("weighted_rmse","std"),anchor_error=("anchor_error","mean"),
        anchor_error_sd=("anchor_error","std"),nonzero_slopes=("nonzero_slopes","mean")).reset_index()
    local_summary.to_csv(output/"local_summary.csv",index=False)
    clip_keys=["dataset","model","clip_level","neighborhood","surrogate"]
    clip_fold=clipping.groupby(clip_keys+["outer_fold"])[["weighted_rmse","anchor_error"]].mean().reset_index()
    clip_fold.groupby(clip_keys).agg(weighted_rmse=("weighted_rmse","mean"),weighted_rmse_sd=("weighted_rmse","std"),
        anchor_error=("anchor_error","mean"),anchor_error_sd=("anchor_error","std")).reset_index().to_csv(output/"clipping_summary.csv",index=False)
    sensitivity_frame=pd.DataFrame(sensitivity)
    sensitivity_frame.to_csv(output/"refit_fold_summary.csv",index=False)
    sensitivity_frame.groupby(["dataset","model"]).agg(individual_term_rms=("individual_term_rms","mean"),
        individual_term_rms_sd=("individual_term_rms","std"),grouped_term_rms=("grouped_term_rms","mean"),
        grouped_term_rms_sd=("grouped_term_rms","std")).reset_index().to_csv(output/"refit_summary.csv",index=False)
    make_plots(output,folds,local,sensitivity)
    report={"versions":versions(),"protocol":{"outer_folds":5,"inner_folds":3,"outer_seed":20261220,
        "inner_seed_base":810,"selection_metric":"mean inner-fold log loss","class_weights":"none",
        "probability_clipping":1e-12,"parallel_threads":1,"model_grids":MODEL_GRIDS,"quick_pilot":quick,
        "explanation_audit":"Every outer fold; 16 prespecified anchors and five repetitions. Empirical pool is min(128,n_train,max(2*(d+2),floor(n_train/2))), rounded down to an even count.",
        "query_counts":"Steel 64 fitting/64 evaluation; Coimbra 23 fitting/23 evaluation.",
        "surrogate_targets":["native or clipped log score contrast","bounded probability contrast p_k-p_r"],
        "clipping_sensitivity":CLIP_LEVELS,
        "refit_sensitivity":{"outer_folds":"all five","bootstrap_repeats":bootstrap_repeats,
            "families":REFIT_MODELS,"anchors":"up to 30 per fold","reference":"original outer-training empirical distribution within each fold",
            "groups":"fixed within fold at absolute correlation >=0.85","hyperparameters":"fixed at the inner-selected settings"},
        "inference":"Fold SD and bootstrap dispersion are descriptive, not confidence intervals."},
        "datasets":provenance,"elapsed_seconds":perf_counter()-total_start,
        "solver_fits":len(fits),"nonconverged_fits":int((~fits.converged).sum()),
        "bootstrap_fits":len(refits),"nonconverged_bootstrap_fits":int((~refits.converged).sum()),
        "largest_reported_stationarity_residual":float(fits.stationarity_residual_inf.max()),
        "largest_bootstrap_stationarity_residual":float(refits.stationarity_residual_inf.max()),
        "maximum_reconstruction_error":float(folds.max_reconstruction_error.max()),
        "zero_true_class_probabilities":int(folds.zero_true_class_probabilities.sum()),
        "refit_sensitivity":sensitivity,
        "checks":{"outer_test_disjoint_from_inner_and_outer_training":True,"training_only_scaler_means_verified":True,
                  "sentinel_transform_did_not_refit":True,"native_score_reconstruction_under_1e-9":True}}
    write_json(output/"report.json",report)
    print(summary.to_string(index=False),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    parser.add_argument("--quick",action="store_true",help="One outer fold for development, not the reported study.")
    parser.add_argument("--bootstrap-repeats",type=int,default=50)
    args=parser.parse_args()
    if args.bootstrap_repeats<2:parser.error("--bootstrap-repeats must be at least two.")
    run(args.output,args.quick,args.bootstrap_repeats)

"""Execute four companion notebooks with captured tables, checks, and figures.

Notebook 1 audits the saved benchmark by default; its explicit switch enables
the full rerun. Notebooks 2 and 3 rerun their small studies. Notebook 4 performs
two fresh CSV-workflow fits and reads the saved application stress test.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from design_models import versions,write_json

HERE=Path(__file__).resolve().parent


def markdown(text):
    return {"cell_type":"markdown","metadata":{},"source":text.splitlines(True)}


def code(text):
    return {"cell_type":"code","metadata":{},"source":text.splitlines(True),
            "execution_count":None,"outputs":[]}


def create(study,script,title,protocol,figures):
    execution = ("RUN_FULL_BENCHMARK = False\n"
                 "if RUN_FULL_BENCHMARK:\n    report = run(result_dir)\n"
                 "else:\n    report = json.loads((result_dir / 'report.json').read_text())\n"
                 "from verify_experiments import verify_real_results\n"
                 "saved_checks = verify_real_results(result_dir.parent)\n"
                 "print(json.dumps(saved_checks, indent=2))\n" if study == "real" else
                 "report = run(result_dir)\n")
    cells=[markdown(f"# {title}\n\n{protocol}\n\n"
                    "Run all cells from the companion `code` directory. The supplied Python modules contain "
                    "the complete model and study implementations. Tables and figures are read from their recorded outputs. "
                    "Timing is descriptive wall time "
                    "on the current machine.\n"),
           code(f"from pathlib import Path\nimport sys\nimport json\nimport pandas as pd\nfrom IPython.display import Image\n\n"
                f"code_dir = Path.cwd()\nif not (code_dir / '{script}.py').exists():\n    code_dir = code_dir / 'code'\n"
                f"if not (code_dir / '{script}.py').exists():\n    raise FileNotFoundError('Open this notebook from the companion code directory.')\n"
                f"sys.path.insert(0, str(code_dir.resolve()))\nfrom {script} import run\n"
                f"result_dir = code_dir.parent / 'results' / '{study}'\n" + execution),
           markdown("## Recorded estimates\n\nThe table below is loaded from the study's result CSV. "
                    "Fold or replicate variation describes this protocol; it is not an independent-sample confidence interval.\n"),
           code("summary = pd.read_csv(result_dir / 'model_summary.csv')\ndisplay(summary)\n")]
    if study=="real":
        cells.extend([markdown("## Explanation audits\n\nNative reconstruction concerns the fitted additive score. "
            "Surrogates approximate either a fixed score contrast or a bounded probability contrast of the same fitted model. "
            "Observed-neighbor and ambient-probe results concern different distributions; neither is a clinical or physical intervention. "
            "Every outer fold is audited; each has sixteen anchors and five query repetitions.\n"),
            code("display(pd.read_csv(result_dir / 'local_summary.csv'))\n"
                 "display(pd.read_csv(result_dir / 'clipping_summary.csv'))\n"
                 "print(json.dumps({key: report[key] for key in ['solver_fits', 'bootstrap_fits', 'nonconverged_fits', 'nonconverged_bootstrap_fits', 'maximum_reconstruction_error', 'zero_true_class_probabilities']}, indent=2))\n"),
            code("display(pd.read_csv(result_dir / 'coimbra_native_case_summary.csv'))\n"
                 "display(pd.read_csv(result_dir / 'refit_summary.csv'))\n"
                 "display(pd.read_csv(result_dir / 'steel_algebraic_audit.csv'))\n"
                 "coimbra = next(item for item in report['datasets'] if item['name'] == 'coimbra')\n"
                 "print(json.dumps(coimbra['homa_check'], indent=2))\n")])
    elif study=="shape":
        cells.extend([markdown("## Constraint and reconstruction checks\n\nNonnegative or nonpositive integrated-spline coefficients "
            "give a domain-wide derivative sign. A grid checks the implementation; it does not supply the proof. "
            "The misspecified scenario demonstrates the predictive cost of imposing the wrong sign.\n"),
            code("print(json.dumps({key: report[key] for key in ['maximum_reconstruction_error', 'maximum_constrained_grid_violation', 'coefficient_sign_checks_passed']}, indent=2))\n"
                 "display(pd.read_csv(result_dir / 'replicates.csv'))\n")])
        cells.extend([markdown("## Fixed-design Gaussian interval check\n\nThis separate calculation illustrates the conditional "
            "inference formulas in Chapter 6. The design, coefficient truth, penalty, noise variance, and parameter bound "
            "are fixed. It does not construct confidence intervals for the selected real-data GAMs.\n"),
            code("from inference_check import run as run_inference\n"
                 "inference_dir = result_dir.parent / 'inference'\n"
                 "inference_report = run_inference(inference_dir)\n"
                 "display(pd.read_csv(inference_dir / 'contrast_intervals.csv'))\n")])
    else:
        cells.extend([markdown("## Extension and coordinate checks\n\nThe supplied geometry is known. "
            "The PCA chart is a finite-sample proxy on this particular graph. Identical predictions on the graph "
            "do not identify a normal derivative. The metric transformation is applied to the same declared score; "
            "it is not a new fit with an unchanged coordinate penalty.\n"),
            code("display(pd.read_csv(result_dir / 'extension_audit.csv'))\n"
                 "print(json.dumps(report['mechanism_checks']['worked_point'], indent=2, default=lambda value: value.tolist()))\n"
                 "print('Maximum correct metric transport error:', report['mechanism_checks']['max_metric_transport_error'])\n"
                 "display(pd.read_csv(result_dir / 'directional_step_audit.csv').groupby(['model', 'step'])[['tangent_direction_rmse', 'normal_quotient_rms']].mean())\n")])
    cells.append(markdown("## Figures\n\nGraphics were generated from the recorded study. Fold or replicate whiskers show sample standard deviations, not confidence intervals.\n"))
    cells.append(code("\n".join(f"display(Image(filename=str(result_dir / '{figure}.png')))" for figure in figures)+"\n"))
    return {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
             "language_info":{"name":"python","version":versions()["python"]}},"nbformat":4,"nbformat_minor":5}


def execute(notebook,namespace=None,start_count=0):
    namespace={"__name__":"__notebook__"} if namespace is None else namespace
    count=start_count
    begin=perf_counter()
    for cell in notebook["cells"]:
        if cell["cell_type"]!="code": continue
        count+=1
        cell["execution_count"]=count
        outputs=[]
        def display(value):
            data={"text/plain":repr(value)}
            if hasattr(value,"_repr_png_"):
                png=value._repr_png_()
                if isinstance(png,tuple): png=png[0]
                if png is not None:
                    if isinstance(png,str):
                        assert base64.b64decode(png).startswith(b"\x89PNG")
                        data["image/png"]=png
                    else:
                        data["image/png"]=base64.b64encode(png).decode("ascii")
            elif hasattr(value,"_repr_html_"):
                data["text/html"]=value._repr_html_()
            outputs.append({"output_type":"display_data","data":data,"metadata":{}})
        namespace["display"]=display
        captured=io.StringIO()
        with contextlib.redirect_stdout(captured),contextlib.redirect_stderr(captured):
            exec(compile("".join(cell["source"]),f"notebook-cell-{count}","exec"),namespace)
        if captured.getvalue():
            outputs.insert(0,{"output_type":"stream","name":"stdout","text":captured.getvalue().splitlines(True)})
        cell["outputs"]=outputs
        print(f"Executed cell {count}",flush=True)
    notebook["metadata"]["execution"]={"executed":True,"code_cells":count-start_count,
        "elapsed_seconds":perf_counter()-begin,"executor":"Python exec with actual stdout and rich-display capture"}
    return namespace


def main():
    studies=[
        ("real","comparative_benchmark","01_Real_Data_Comparison.ipynb","Real-data comparison and native explanation audits",
         "Five common stratified outer folds and three inner folds compare seven model families on Steel Plates Faults and Coimbra. "
         "These are linear, spline-additive, joint group-penalized spline, declared pairwise spline, shallow tree, random forest, and boosted trees. "
         "All preprocessing and model selection use training rows only. Steel predicts one of seven recorded fault types. "
         "For Coimbra, analysis label 1 means patient and label 0 means healthy control, recoding the released 2/1 labels. "
         "The released file has 116 selected case-control records and nine quantitative predictors; fitted probabilities are not prospective population risk. "
         "By default this notebook executes consistency checks on saved probabilities, splits, all 1,500 bootstrap fits, and 764,100 native component values, then displays the results. "
         "Set RUN_FULL_BENCHMARK=True in the first code cell to repeat the complete benchmark before auditing it. The saved-audit execution does not claim to refit these models.",
         ["real_predictive_comparison","real_local_fidelity","real_refit_sensitivity"]),
        ("shape","shape_study","02_Shape_Constraints.ipynb","Fitted shape constraints under matching and mismatching truths",
         "Five independently generated datasets per scenario compare a linear logit and two integrated-spline fits. "
         "The constrained fit is increasing in the first input and decreasing in the second. "
         "One generating score has these signs; the other deliberately violates the first sign. "
         "The known domain is [-1,1]^3, and a separate validation sample selects the coefficient ridge.",
         ["shape_true_and_false"]),
        ("geometry","geometric_study","03_Manifold_Design.ipynb","Known geometry, fitted scores, and unidentified normal extensions",
         "Five independently generated samples on the paraboloid compare raw-coordinate models, a supplied intrinsic chart, "
         "and a PCA chart fitted on training inputs. The known chart uses nearest-point projection as its ambient extension. "
         "A separate exact construction varies the normal extension while preserving every score on the manifold. "
         "A coordinate-rescaling check transports the metric and the same function together.",
         ["geometry_model_comparison","geometry_extension_and_metric"])]
    os.chdir(HERE)
    manifest=[]
    for study,script,filename,title,protocol,figures in studies:
        summary_path=HERE.parent/"results"/study/"model_summary.csv"
        previous=pd.read_csv(summary_path) if summary_path.exists() else None
        notebook=create(study,script,title,protocol,figures)
        execute(notebook)
        current=pd.read_csv(summary_path)
        differences=[]
        if previous is not None:
            for column in current.select_dtypes(include="number").columns:
                if "seconds" in column: continue
                a,b=previous[column].to_numpy(),current[column].to_numpy()
                assert np.array_equal(np.isnan(a),np.isnan(b))
                finite=np.isfinite(a)&np.isfinite(b)
                differences.append(float(np.max(np.abs(a[finite]-b[finite]))) if finite.any() else 0.)
            assert max(differences,default=0.)<1e-10
        target=HERE/filename
        notebook["metadata"]["numerical_consistency_check"]={
            "passed":True,"tolerance":1e-10,
            "maximum_difference":max(differences,default=None),"timing_columns_excluded":True,
            "study_refitted":study != "real",
            "mode":"saved-result audit" if study == "real" else "study rerun"}
        target.write_text(json.dumps(notebook,indent=1)+"\n")
        manifest.append({"notebook":filename,"study":study,"execution":notebook["metadata"]["execution"],
            "numerical_max_difference_from_previous_script_run":max(differences,default=None),
            "sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
            "script_sha256":hashlib.sha256((HERE/f"{script}.py").read_bytes()).hexdigest(),
            "shared_models_sha256":hashlib.sha256((HERE/"design_models.py").read_bytes()).hexdigest()})
        print(f"Saved {filename}; numerical consistency verified.",flush=True)
    transfer_path=HERE/"04_Transfer_Workflow.ipynb"
    transfer=json.loads(transfer_path.read_text())
    namespace=execute(transfer)
    transfer_path.write_text(json.dumps(transfer,indent=1)+"\n")
    transfer_manifest_path=HERE/"transfer_notebook_manifest.json"
    transfer_manifest=json.loads(transfer_manifest_path.read_text())
    transfer_manifest["execution"]=transfer["metadata"]["execution"]
    transfer_manifest["sha256"]=hashlib.sha256(transfer_path.read_bytes()).hexdigest()
    transfer_manifest["versions"]=versions()
    for source in transfer_manifest["source_sha256"]:
        transfer_manifest["source_sha256"][source]=hashlib.sha256((HERE/source).read_bytes()).hexdigest()
    for source in transfer_manifest["loaded_application_sha256"]:
        transfer_manifest["loaded_application_sha256"][source]=hashlib.sha256((HERE.parent/"results/application"/source).read_bytes()).hexdigest()
    fit_checks=namespace["fit_checks"]
    transfer_manifest["fit_results"]=fit_checks
    transfer_manifest["computational_checks"].update(
        maximum_internal_score_residual=max(x["internal_residual"] for x in fit_checks),
        maximum_exported_contrast_residual=max(x["exported_contrast_residual"] for x in fit_checks),
        maximum_JSON_reload_difference=max(x["JSON_reload_difference"] for x in fit_checks),
        maximum_CSV_roundtrip_difference=max(x["CSV_roundtrip_difference"] for x in fit_checks),
        missingness_normalization_difference=abs(namespace["centered_score"]-namespace["uncentered_score"]),
        unknown_category_rejected=namespace["unseen_category_rejected"],
        partition_checks=namespace["partition_checks"])
    write_json(transfer_manifest_path,transfer_manifest)
    manifest.append({"notebook":transfer_path.name,"study":"application",
        "execution":transfer["metadata"]["execution"],
        "sha256":transfer_manifest["sha256"],"source_sha256":transfer_manifest["source_sha256"],
        "mode":"two fresh CSV fits and saved application-study audit"})
    write_json(HERE/"notebook_manifest.json",{"versions":versions(),"notebooks":manifest})
    from verify_experiments import run
    run()


if __name__=="__main__": main()

"""Original, deterministic mathematical illustrations for Chapters 1, 4, 5, 7.

Run from any working directory: python code/design_illustrations.py
No benchmark results are fitted or modified by this script.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, ConnectionPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
RESULTS = ROOT / "results" / "illustrations"
RESULTS.mkdir(parents=True, exist_ok=True)
BLUE = "#22577a"
ORANGE = "#bd5b20"
TEAL = "#207a70"
GRAY = "#626970"
plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", pad_inches=0.07)
    fig.savefig(OUT / (name + ".png"), dpi=180, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def box(ax, x, y, w, h, label, face="#edf3f7"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
                      facecolor=face, edgecolor=BLUE, linewidth=0.9)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.5)


def arrow(ax, a, b, color=GRAY):
    ax.annotate("", xy=b, xytext=a,
                arrowprops={"arrowstyle": "->", "color": color, "lw": 1})


def score_figure():
    vals = np.array([-1.1, 0.7, 0.4, 0.2])
    fig, ax = plt.subplots(figsize=(5.0, 2.45), layout="constrained")
    start = np.r_[0, np.cumsum(vals)[:-1]]
    for i, (s, v) in enumerate(zip(start, vals)):
        ax.bar(i, v, bottom=s, color=BLUE if v >= 0 else ORANGE, width=0.65)
        ax.text(i, s + v / 2, f"{v:+.1f}", ha="center", va="center", color="white")
        if i < 3:
            ax.plot([i + .33, i + .67], [s + v, s + v], color=GRAY, lw=.7)
    ax.bar(4, vals.sum(), color=TEAL, width=.65)
    ax.text(4, .26, "0.2", ha="center")
    ax.axhline(0, color=GRAY, lw=.7)
    ax.set_xticks(range(5), ["Intercept", "Area", "Contrast", "Interaction", "Total"])
    ax.set_ylabel("Log-odds score")
    ax.set_ylim(-1.25, .6)
    ax.text(.98, .96, r"$p=\sigma(0.2)\approx0.550$", transform=ax.transAxes,
            ha="right", va="top")
    save(fig, "design_score")


def design_figure():
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    box(ax, .20, .80, .60, .15, "Question, measurements, reference")
    box(ax, .025, .57, .41, .15, "Statistical structure\nEffects and restrictions")
    box(ax, .565, .57, .41, .15, "Geometry\nCoordinates and directions")
    box(ax, .28, .31, .44, .15, "Fitted predictor\nNative explanatory objects")
    box(ax, .025, .035, .41, .15, "Display\nScale, units, remainder")
    box(ax, .565, .035, .41, .15, "Evaluation\nPrediction, identity, task")
    for a, b in [((.35,.80),(.25,.72)),((.65,.80),(.75,.72)),
                 ((.25,.57),(.40,.46)),((.75,.57),(.60,.46)),
                 ((.40,.31),(.25,.185)),((.60,.31),(.75,.185))]:
        arrow(ax,a,b)
    save(fig,"design_structure")


def ista_figure():
    rng = np.random.default_rng(20261220)
    D = rng.normal(size=(12, 20))
    D /= np.linalg.norm(D, axis=0, keepdims=True)
    U, singular, _ = np.linalg.svd(D, full_matrices=False)
    x = 5 * U[:, 0]
    lam = .05
    L = singular[0] ** 2
    histories = {}
    for scale, name in [(0.9,"tied_safe"),(2.2,"oversized_step")]:
        z = np.zeros(D.shape[1]); eta = scale / L; values = []
        for k in range(41):
            values.append(.5 * np.sum((x-D@z)**2) + lam*np.abs(z).sum())
            v = z - eta * D.T @ (D@z-x)
            z = np.sign(v)*np.maximum(np.abs(v)-eta*lam,0)
        histories[name] = np.asarray(values)
    assert np.max(np.diff(histories["tied_safe"])) <= 1e-10
    assert np.max(np.diff(histories["oversized_step"])) > 0.1
    np.savetxt(RESULTS / "ista_objectives.csv",
               np.c_[np.arange(41),histories["tied_safe"],histories["oversized_step"]],
               delimiter=",",header="iteration,tied_safe,oversized_step",comments="")
    (RESULTS / "ista_specification.json").write_text(json.dumps({
        "seed":20261220,"generator":"NumPy default_rng (PCG64)",
        "dictionary_shape":[12,20],"dictionary":D.tolist(),
        "input":x.tolist(),"input_definition":"five times the leading left singular vector of D",
        "initial_code":[0.0]*20,"lambda":lam,
        "L":float(L),"safe_step":float(.9/L),"oversized_step":float(2.2/L),
        "largest_safe_increase":float(np.max(np.diff(histories["tied_safe"]))),
        "first_oversized_objectives":histories["oversized_step"][:4].tolist(),
    },indent=2))
    fig,ax=plt.subplots(figsize=(5.0,2.4),layout="constrained")
    ax.semilogy(histories["tied_safe"],color=BLUE,lw=2,label=r"$\eta=0.9/L$")
    ax.semilogy(histories["oversized_step"],color=ORANGE,lw=1.7,ls="--",label=r"$\eta=2.2/L$")
    ax.set(xlabel="Layer / iteration",ylabel=r"Sparse-coding objective $F_x$")
    ax.legend(loc="upper left",frameon=False)
    save(fig,"whitebox_ista")


def concept_figure():
    fig,ax=plt.subplots(figsize=(5.0,2.9));ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    ax.text(.015,.96,"Strict bottleneck",color=BLUE,va="top",fontsize=10)
    ax.text(.015,.48,"A model with an additional route",color=ORANGE,va="top",fontsize=10)
    for y in [.65,.17]:
        box(ax,.02,y,.15,.15,"Input $x$")
        box(ax,.37,y,.26,.15,"Concepts $c(x)$")
        box(ax,.81,y,.17,.15,"Score $f(x)$")
        arrow(ax,(.17,y+.075),(.37,y+.075));arrow(ax,(.63,y+.075),(.81,y+.075))
    ax.plot([.095,.095,.895],[.17,.075,.075],color=ORANGE,lw=1.2)
    arrow(ax,(.895,.075),(.895,.17),color=ORANGE)
    ax.text(.49,.025,"Residual representation $r(x)$",color=ORANGE,ha="center")
    save(fig,"whitebox_concepts")


def display_figure():
    fig,axs=plt.subplots(1,2,figsize=(5.1,2.9),layout="constrained",
                         gridspec_kw={"width_ratios":[1,1.12]})
    labels=[["Intercept","Group 1","Group 2","Other"],
            ["Intercept","Group 1","Group 2","Group 3","Group 4","Group 5"]]
    values=[[-.8,1.1,.6,-.4],[-.8,1.1,.6,-.5,.3,-.2]]
    for ax,ls,vs,title in zip(axs,labels,values,["Compact view","Expanded view"]):
        yy=np.arange(len(vs))
        ax.barh(yy,vs,color=[BLUE if v>=0 else ORANGE for v in vs],height=.62)
        for y,v in zip(yy,vs): ax.text(v+(0.04 if v>=0 else -0.04),y,f"{v:+.1f}",ha="left" if v>=0 else "right",va="center",fontsize=8)
        ax.set_yticks(yy,ls);ax.tick_params(axis="y",length=0,pad=7)
        ax.invert_yaxis();ax.axvline(0,color=GRAY,lw=.6)
        ax.spines["left"].set_visible(False)
        ax.set(xlim=(-1.2,1.6),xlabel="Log-odds contribution",title=title)
    fig.suptitle(r"Both views: score $0.5$, probability $\approx0.622$",fontsize=10)
    save(fig,"use_display")


def tangent_figure():
    fig=plt.figure(figsize=(5.5,2.65),layout="constrained")
    ax=fig.add_subplot(121,projection="3d"); ax.set_proj_type("ortho")
    a=np.linspace(-1,1,25);u,v=np.meshgrid(a,a);z=.5*(u*u+v*v)
    ax.plot_surface(u,v,z,color="#bbd2df",alpha=.35,linewidth=0,rstride=2,cstride=2)
    x0=np.array([.5,-.5,.25]);g=np.array([41/120,-83/120,31/60]);n=np.array([-.5,.5,1])/np.sqrt(1.5)
    uu,vv=np.meshgrid(np.linspace(-.4,.4,4),np.linspace(-.4,.4,4))
    ax.plot_surface(x0[0]+uu,x0[1]+vv,x0[2]+.5*uu-.5*vv,color="#b7d9d4",alpha=.55)
    ax.scatter(*x0,color="black",s=14)
    for vec,color in [(g,BLUE),(n,ORANGE)]: ax.quiver(*x0,*(.7*vec),color=color,lw=1.7,arrow_length_ratio=.2)
    ax.text(*(x0+.8*g+np.array([.05,-.13,.12])),r"$g_T$",color=BLUE)
    ax.text(*(x0+.8*n+np.array([-.10,.03,.10])),r"$n$",color=ORANGE)
    ax.set(xlabel=r"$x_1$",ylabel=r"$x_2$",title="Surface and tangent plane")
    # Place the third-axis label inside its panel: the automatic 3-D label
    # otherwise collides with the neighbouring panel's vertical label.
    ax.text2D(.06,.68,r"$x_3$",transform=ax.transAxes,ha="left",va="center")
    ax.set_xticks([-1,0,1]);ax.set_yticks([-1,0,1]);ax.set_zticks([0,1]);ax.view_init(elev=25,azim=-55)
    ax2=fig.add_subplot(122)
    t=np.linalg.norm(g)
    for a,color in [(-1,ORANGE),(0,GRAY),(1,TEAL)]:
        normal=(-.775+1.5*a)/np.sqrt(1.5)
        ax2.annotate("",xy=(t,normal),xytext=(0,0),arrowprops={"arrowstyle":"->","color":color,"lw":1.4})
        ax2.plot([t,t],[0,normal],ls=":",color=color,lw=1)
        ax2.text(t+.06,normal,f"a = {a}",va="center",color=color,fontsize=8)
    ax2.scatter([t],[0],color=BLUE,s=20,zorder=5)
    ax2.axhline(0,color=GRAY,lw=.6)
    ax2.set(xlim=(-.05,1.6),ylim=(-2.1,1.0),xlabel="Tangent component",ylabel="Normal component",title="Ambient gradients")
    save(fig,"geometry_tangent")


def fiber_figure():
    fig,axs=plt.subplots(1,2,figsize=(5.2,2.8),layout="constrained")
    theta=np.linspace(0,2*np.pi,300)
    for ax in axs:
        ax.plot(np.cos(theta),np.sin(theta),color=GRAY,lw=1)
        ax.set(xlim=(-1.65,1.65),ylim=(-1.35,1.45),aspect="equal");ax.axis("off")
    axs[0].set_title(r"Input $(\cos t,\sin t)$")
    axs[1].set_title(r"Representation $(\cos 2t,\sin 2t)$")
    axs[0].scatter([1,-1],[0,0],c=[BLUE,ORANGE],s=28)
    axs[0].text(1.05,.20,r"$x_A$",color=BLUE);axs[0].text(-1.30,.20,r"$x_B$",color=ORANGE)
    axs[0].text(.0,-1.3,r"$f(x_A)=1,\quad f(x_B)=-1$",ha="center",fontsize=8.5)
    axs[1].scatter([1],[0],color=TEAL,s=30)
    axs[1].annotate("",xy=(1,.65),xytext=(1,0),arrowprops={"arrowstyle":"->","color":TEAL})
    axs[1].text(.0,-1.3,r"Same representation, different target",ha="center",fontsize=8)
    axs[1].text(-.22,.13,"Local derivative\nnorm = 2",ha="center",va="center",fontsize=8,
                bbox={"facecolor":"white","edgecolor":"none","pad":2})
    for xy,color,rad in [((1,0),BLUE,.28),((-1,0),ORANGE,-.45)]:
        con=ConnectionPatch(xyA=xy,coordsA=axs[0].transData,xyB=(1,0),coordsB=axs[1].transData,
                            arrowstyle="->",color=color,lw=1,connectionstyle=f"arc3,rad={rad}",alpha=.85)
        fig.add_artist(con)
    save(fig,"geometry_fibers")


def gate_figure():
    t=np.linspace(-.9,.9,200);r1=(1+t)/2;r2=(1-t)/2
    fig,axs=plt.subplots(1,2,figsize=(5.2,2.65),layout="constrained")
    axs[0].plot(t,r1,color=BLUE,label=r"$\rho_1$, $s_1=1$")
    axs[0].plot(t,r2,color=ORANGE,ls="--",label=r"$\rho_2$, $s_2=-1$")
    axs[0].set(xlabel=r"Coordinate $t$",ylabel="Weight",title="Two constant heads")
    axs[0].legend(frameon=False,loc="upper left")
    axs[1].plot(t,r1,color=BLUE,lw=1,label=r"$\rho_1s_1$")
    axs[1].plot(t,-r2,color=ORANGE,lw=1,ls="--",label=r"$\rho_2s_2$")
    axs[1].plot(t,t,color=TEAL,lw=2.3,label=r"$f=t$")
    axs[1].set(xlabel=r"Coordinate $t$",ylabel="Score",title="Sensitivity from gates")
    axs[1].legend(frameon=False,loc="upper left")
    fig.supxlabel(r"Head derivative = 0; gate contribution = $1/2+1/2=1$",fontsize=8.5)
    save(fig,"geometry_gates")


def exact_disagreement():
    from scipy.integrate import quad
    a = .8
    f = lambda x, y: x*x*y - a*x*y*y
    game = {"empty":f(0,0),"first":f(1,0),"second":f(0,1),"both":f(1,1)}
    shapley = [.5*((game["first"]-game["empty"])+(game["both"]-game["second"])),
               .5*((game["second"]-game["empty"])+(game["both"]-game["first"]))]
    ig = [quad(lambda t:(2-a)*t*t,0,1)[0],quad(lambda t:(1-2*a)*t*t,0,1)[0]]
    total = game["both"]-game["empty"]
    assert abs(sum(shapley)-total)<1e-14 and abs(sum(ig)-total)<1e-14
    assert shapley[1]>0 and ig[1]<0
    (RESULTS/"posthoc_disagreement.json").write_text(json.dumps({
        "function":"x1**2*x2 - 0.8*x1*x2**2","input":[1,1],"baseline":[0,0],
        "coalition_game":"fixed-baseline replacement", "coalition_values":game,
        "baseline_shapley":shapley,"straight_path_integrated_gradients":ig,
        "score_difference":total,"both_complete":True,"feature2_signs_disagree":True,
    },indent=2))


if __name__ == "__main__":
    score_figure(); design_figure(); ista_figure(); concept_figure()
    display_figure(); tangent_figure(); fiber_figure(); gate_figure(); exact_disagreement()
    print("Wrote eight original mathematical figures and verified the ISTA illustration.")

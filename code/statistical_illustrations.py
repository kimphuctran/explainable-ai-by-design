"""Exact statistical/shape illustrations; no fitted-data performance claims."""
from pathlib import Path
import numpy as np
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"figures"
OUT.mkdir(exist_ok=True)
BLUE="#22577a"; ORANGE="#bd5b20"; TEAL="#207a70"; GRAY="#626970"
plt.rcParams.update({"font.family":"DejaVu Serif","font.size":9,
 "axes.titlesize":10,"axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8,
 "legend.fontsize":8,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})

def save(fig,name):
    fig.savefig(OUT/(name+".pdf"),bbox_inches="tight",pad_inches=.07)
    fig.savefig(OUT/(name+".png"),dpi=180,bbox_inches="tight",pad_inches=.07)
    plt.close(fig)

def grouped():
    n=200; rho=.98
    cov=np.linalg.inv([[1,rho],[rho,1]])/n
    eig,vec=np.linalg.eigh(cov); radius=np.sqrt(chi2.ppf(.95,2))
    theta=np.linspace(0,2*np.pi,300)
    points=np.array([[1],[1]])+vec@np.diag(np.sqrt(eig))*radius@np.array([np.cos(theta),np.sin(theta)])
    fig,axs=plt.subplots(1,2,figsize=(5.0,2.7),layout="constrained",gridspec_kw={"width_ratios":[1,1.1]})
    ax=axs[0];ax.fill(points[0],points[1],color="#d9e7ef",ec=BLUE,lw=1)
    ax.scatter([1],[1],color=BLUE,s=15)
    for delta,color,label in [(np.array([1,1])*.38,TEAL,"sum"),(np.array([1,-1])*.56,ORANGE,"difference")]:
        ax.annotate("",xy=np.array([1,1])+delta,xytext=(1,1),arrowprops={"arrowstyle":"->","color":color,"lw":1.3})
        xy=np.array([1,1])+delta
        ax.text(xy[0]+.02,xy[1]+.06,label,fontsize=8,color=color)
    ax.set(xlabel=r"$\widehat\beta_1$",ylabel=r"$\widehat\beta_2$",aspect="equal",title="95% sampling ellipse")
    vectors=[np.array([1,0]),np.array([0,1]),np.array([1,1]),np.array([1,-1])]
    sd=np.array([np.sqrt(v@cov@v) for v in vectors]);yy=np.arange(4)
    axs[1].errorbar(np.zeros(4),yy,xerr=sd,fmt="o",color=BLUE,ecolor=BLUE,capsize=4)
    axs[1].set_yticks(yy,[r"$\widehat\beta_1$",r"$\widehat\beta_2$",r"$\widehat\beta_1+\widehat\beta_2$",r"$\widehat\beta_1-\widehat\beta_2$"])
    axs[1].invert_yaxis();axs[1].axvline(0,color=GRAY,lw=.5)
    axs[1].set(xlabel="Sampling deviation\n(one standard deviation)",title="Different estimands")
    save(fig,"statistics_grouped_effects")

def shape():
    fig,axs=plt.subplots(1,2,figsize=(5.1,2.8),layout="constrained")
    t=np.linspace(0,1,300);der=.3+1.2*t-.6*t*t
    axs[0].axhspan(.3,.9,color="#d9e7ef");axs[0].plot(t,der,color=BLUE,lw=2)
    axs[0].set(xlabel=r"$t$",ylabel=r"Derivative $s'(t)$",ylim=(.15,1.12),title="Spline certificate")
    axs[0].text(.05,1.0,r"$d=(0.3,0.9,0.9)$",fontsize=8)
    axs[0].text(.1,.38,r"$0.3\leq s'\leq0.9$",fontsize=8)
    u,v=np.meshgrid(np.linspace(0,1,31),np.linspace(0,1,31));s=.6*u+.2*v+.2*u*v
    axs[1].pcolormesh(u,v,s,cmap="Blues",vmin=0,vmax=1,shading="auto",alpha=.7,rasterized=True)
    axs[1].plot([0,1,1,0,0],[0,0,1,1,0],color=GRAY,lw=1)
    for x,y,label,dx,dy in [(0,0,"0",-.08,-.08),(1,0,"0.6",.09,-.08),(0,1,"0.2",-.10,.08),(1,1,"1.0",.08,.08)]:
        axs[1].scatter([x],[y],c="black",s=12)
        axs[1].text(x+dx,y+dy,label,ha="center",va="center",fontsize=8)
    for a,b in [((.25,0),(.7,0)),((.25,1),(.7,1)),((0,.25),(0,.7)),((1,.25),(1,.7))]:
        axs[1].annotate("",xy=b,xytext=a,arrowprops={"arrowstyle":"->","color":ORANGE,"lw":1.4})
    axs[1].text(.5,-.17,"0.6",ha="center",color=ORANGE,fontsize=8)
    axs[1].text(.5,1.12,"0.8",ha="center",color=ORANGE,fontsize=8)
    axs[1].text(-.15,.5,"0.2",ha="center",color=ORANGE,fontsize=8)
    axs[1].text(1.13,.5,"0.4",ha="center",color=ORANGE,fontsize=8)
    axs[1].set(xlim=(-.28,1.28),ylim=(-.25,1.27),aspect="equal",title="Lattice edge slopes")
    axs[1].set_xticks([]);axs[1].set_yticks([])
    axs[1].set_xlabel(r"$0.6\leq\partial_xs\leq0.8$"+"\n"+r"$0.2\leq\partial_ys\leq0.4$")
    save(fig,"shape_certificates")

def calibration():
    fig,axs=plt.subplots(2,1,figsize=(4.8,3.8),layout="constrained",sharex=True)
    for ax,vals,title in zip(axs,[[-1,.6,.9],[-.9,.48,.72]],["Original score",r"Calibrated score: $f_{\mathrm{cal}}=0.8f-0.1$"]):
        start=np.r_[0,np.cumsum(vals)[:-1]]
        for i,(base,val,color) in enumerate(zip(start,vals,[GRAY,BLUE,TEAL])):
            ax.bar(i,val,bottom=base,color=color,width=.6)
            ax.text(i,base+val/2,f"{val:+.2f}",ha="center",va="center",color="white",fontsize=8)
            if i<2: ax.plot([i+.3,i+.7],[base+val,base+val],color=GRAY,lw=.6)
        total=sum(vals);prob=1/(1+np.exp(-total))
        ax.bar(3,total,color="#e2e8eb",edgecolor=BLUE,width=.6)
        ax.text(3,total+.06,f"{total:.2f}",ha="center",fontsize=8)
        ax.axhline(0,color=GRAY,lw=.5)
        ax.set(ylim=(-1.2,.95),ylabel="Log-odds score",title=title,xlim=(-.6,4.6))
        ax.annotate(r"$\operatorname{expit}$"+"\n"+f"p = {prob:.3f}",xy=(3.35,total/2),xytext=(4.05,.35),ha="center",va="center",fontsize=8,
                    arrowprops={"arrowstyle":"<-","lw":.8,"color":GRAY})
    axs[1].set_xticks(range(4),["Intercept","Term 1","Term 2","Total"])
    save(fig,"calibration_decomposition")

if __name__=="__main__":
    grouped();shape();calibration();print("Wrote three exact statistical illustrations.")

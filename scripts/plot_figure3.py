"""Render the four controlled-coverage panels from saved or recomputed statistics."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("values",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    data=json.loads(args.values.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    panels=[plt.subplots(figsize=(3.7,3.6)) for _ in range(4)]
    ax=panels[0][1]
    ordered=sorted(data["sweep"].items(),key=lambda pair:float(pair[0]))
    x=np.array([float(k) for k,_ in ordered])
    for method,label,color,marker in [
        ("off_c2pl","Off-C²PL","tab:blue","s"),("off_c2lub_adapted","Adapted Off-C²LUB","tab:gray","D"),
        ("kmeans","KMeans","tab:orange","v"),("individual","Per-user / appendix thresholds","tab:purple","p")]:
        y,e=np.array([v[method] for _,v in ordered]).T
        ax.plot(x,y,marker=marker,color=color,label=label)
        ax.fill_between(x,y-e,y+e,color=color,alpha=.1)
    ax.set(xscale="log",xlabel="Variance ratio ε",ylabel="Offline policy gap",xlim=(x[0],x[-1]))
    ax=panels[1][1]
    for key,stages in data["spectra"].items():
        name,color=("Reddit","tab:green") if "reddit" in key else ("Synthetic","tab:blue")
        for stage,y in stages.items():
            ax.semilogy(range(1,len(y)+1),y,"--" if stage=="before" else "-",color=color,label=f"{name}: {stage}")
    ax.set(xlabel="Eigenvalue index",ylabel="Eigenvalue of G",xticks=[1,64,128],xlim=(1,128))
    for (fig,ax),d,k in zip(panels[2:],[32,128],[1,4]):
        for eps,style in [("0.001","-"),("1","--")]:
            for method,label,color,marker in [("gram","ADA-Off-C²PL","tab:cyan","*"),("random","Random","tab:green","s")]:
                rows=sorted(data["active"][f"confirm_active_factorial_d{d}_k{k}_e{eps}"][method])
                x,y,lo,hi=np.asarray(rows).T
                ax.plot(x,y,style,marker=marker,color=color,label=f"{label}, ε={eps}",ms=3)
                ax.fill_between(x,np.maximum(0,lo),hi,color=color,alpha=.1)
        ax.set(xlabel="Active queries",ylabel="Active policy gap",xlim=(0,500),xticks=[0,250,500],ylim=(0,None))
    for (fig,ax),letter in zip(panels,"abcd"):
        ax.minorticks_on()
        ax.grid(which="both",ls="--",alpha=.35)
        ax.legend(loc="lower left",bbox_to_anchor=(0,1),fontsize=9,frameon=False)
        fig.tight_layout(pad=.3)
        fig.savefig(args.output/f"controlled_coverage_{letter}.pdf")
        plt.close(fig)

if __name__=="__main__":
    main()

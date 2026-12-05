"""Redraws the QuantumMind circuit / architecture figures from the implemented code (src/quantum_models/vqc.py).
Run:  python scripts/make_circuit_figures.py   (from repo root; writes 300-dpi PNGs into paper/figs)"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
ENC=("#DCF5F0","#0F766E"); ROT=("#DBEAFE","#2563EB"); CN="#15803D"; MEAS=("#EDE9FE","#7C3AED"); WIRE="#263238"
NQ=4; Y={i:NQ-1-i for i in range(NQ)}

def box(ax,x,y0,y1,w,txt,col,fs=6.5,z=3):
    ax.add_patch(FancyBboxPatch((x-w/2,y0),w,y1-y0,boxstyle="round,pad=0.0,rounding_size=0.08",fc=col[0],ec=col[1],lw=1.1,zorder=z))
    ax.text(x,(y0+y1)/2,txt,ha="center",va="center",fontsize=fs,color="#0f172a",zorder=z+1)
def cnot(ax,x,c,t):
    yc,yt=Y[c],Y[t]; ax.plot([x,x],[yc,yt],color=CN,lw=1.2,zorder=2)
    ax.add_patch(Circle((x,yc),0.07,fc=CN,ec=CN,zorder=4)); ax.add_patch(Circle((x,yt),0.16,fc="white",ec=CN,lw=1.2,zorder=3))
    ax.plot([x,x],[yt-0.16,yt+0.16],color=CN,lw=1.2,zorder=4); ax.plot([x-0.16,x+0.16],[yt,yt],color=CN,lw=1.2,zorder=4)

def circuit(fname,title,kind,note):
    reup=kind=="reupload"; fig,ax=plt.subplots(figsize=(7.2,2.9)); ax.set_axis_off()
    x=0.9; cols={}
    def enc(xc):
        if kind in("angle","reupload"):
            for i in range(NQ): box(ax,xc,Y[i]-.28,Y[i]+.28,.62,rf"$R_Y(x_{i})$",ENC)
        elif kind=="amplitude":
            box(ax,xc,Y[1]-.35,Y[0]+.35,.95,"Amplitude\nEmbedding\n$(x_0..x_3)$",ENC,fs=5.8)
        elif kind=="hybrid":
            box(ax,xc,Y[1]-.35,Y[0]+.35,.95,"Amplitude\nEmbedding\n$(x'_0,x'_1)$",ENC,fs=5.8)
            for i in (2,3): box(ax,xc,Y[i]-.28,Y[i]+.28,.62,rf"$R_Y(x_{i})$",ENC)
    layers=[]; 
    if not reup: enc(x); x+=1.0
    for l in range(3):
        x0=x-.1
        if reup: enc(x); x+=.85
        for i in range(NQ): box(ax,x,Y[i]-.28,Y[i]+.28,.62,"Rot",ROT)
        x+=.75
        for i in range(NQ): cnot(ax,x,i,(i+1)%NQ); x+=.42
        layers.append((x0,x-.1,l)); x+=.45
    for i in range(NQ): box(ax,x,Y[i]-.28,Y[i]+.28,.7,rf"$\langle Z_{i}\rangle$",MEAS)
    xend=x+.6
    for i in range(NQ):
        ax.plot([0.15,xend],[Y[i],Y[i]],color=WIRE,lw=1.0,zorder=1)
        ax.text(-0.05,Y[i],rf"$q_{i}$",ha="right",va="center",fontsize=8,fontweight="bold")
        if kind in("amplitude",) and i>=2 or (kind=="hybrid" and False): ax.text(0.3,Y[i]+.17,r"$|0\rangle$",fontsize=5.5,color="#64748b")
        if kind=="amplitude" and i>=2: pass
    if kind in("amplitude","hybrid"): pass
    for a,b,l in layers:
        ax.add_patch(FancyBboxPatch((a,-.62),b-a,4.24,boxstyle="round,pad=0,rounding_size=0.1",fc="#F8FAFC",ec="#CBD5E1",lw=.7,ls="--",zorder=0))
        ax.text((a+b)/2,3.5,f"Layer {l+1}",ha="center",fontsize=6.3,color="#334155")
        ax.text((a+b)/2,-.45,"12 trainable params",ha="center",fontsize=5.6,color="#64748b")
    ax.text(0.9 if not reup else 0.9,3.68,"Data encoding" if not reup else "",ha="center",fontsize=6.3,color=ENC[1])
    ax.text(xend-.5,3.68,"Measure",ha="center",fontsize=6.3,color=MEAS[1])
    ax.set_xlim(-.45,xend+.1); ax.set_ylim(-.95,4.05); ax.set_title(title,fontsize=9.5,fontweight="bold",pad=4)
    fig.text(.5,.02,note,ha="center",fontsize=6.4,color="#334155")
    fig.subplots_adjust(left=.03,right=.995,top=.9,bottom=.1); fig.savefig(f"paper/figs/{fname}",dpi=300); plt.close(fig)

circuit("fig_enc_angle.png","Angle encoding + three-layer VQC","angle",
 r"Four PCA values scaled to $[0,\pi]$ are applied as $R_Y$ rotations; then 3 $\times$ (Rot on every wire + directed CNOT ring $q_0\!\to\!q_1\!\to\!q_2\!\to\!q_3\!\to\!q_0$).")
circuit("fig_enc_amplitude.png","Amplitude encoding + three-layer VQC","amplitude",
 r"The four scaled PCA values are amplitude-embedded (L2-normalised) on wires $q_0,q_1$; $q_2,q_3$ start in $|0\rangle$ and join in the first Rot/CNOT layer.")
circuit("fig_enc_reupload.png","Data re-uploading + three-layer VQC","reupload",
 r"The same four $R_Y(x_i)$ rotations are re-applied before each of the three trainable layers (3 uploads, still 36 trainable quantum parameters).")
circuit("fig_enc_hybrid.png","Hybrid amplitude–angle encoding + three-layer VQC","hybrid",
 r"$(x'_0,x'_1)=(x_0,x_1)-\min(x_0,x_1)+0.1$ amplitude-embedded on $q_0,q_1$; $R_Y(x_2)$, $R_Y(x_3)$ on $q_2,q_3$.")

# single layer
fig,ax=plt.subplots(figsize=(3.6,2.4)); ax.set_axis_off(); x=.8
for i in range(NQ): box(ax,x,Y[i]-.28,Y[i]+.28,.95,r"Rot$(\phi,\theta,\omega)$",ROT,fs=5.6)
xs=[2.0+.5*k for k in range(4)]
for k in range(4): cnot(ax,xs[k],k,(k+1)%NQ)
xe=xs[-1]+.55
for i in range(NQ):
    ax.plot([0.1,xe],[Y[i],Y[i]],color=WIRE,lw=1,zorder=1); ax.text(-.05,Y[i],rf"$q_{i}$",ha="right",va="center",fontsize=8,fontweight="bold")
ax.text(.8,3.55,"Trainable\nrotations",ha="center",fontsize=6,color=ROT[1]); ax.text(2.75,3.55,"Directed CNOT ring",ha="center",fontsize=6,color=CN)
ax.set_xlim(-.35,xe+.05); ax.set_ylim(-.5,4.2); fig.subplots_adjust(left=.07,right=.995,top=.98,bottom=.02); fig.savefig("paper/figs/fig_vqc_layer.png",dpi=300); plt.close(fig)

# architecture
fig,ax=plt.subplots(figsize=(7.2,6.3)); ax.set_axis_off(); ax.set_xlim(0,100); ax.set_ylim(0,100)
def B(cx,cy,w,h,title,sub,fc,ec,fs=6.8):
    ax.add_patch(FancyBboxPatch((cx-w/2,cy-h/2),w,h,boxstyle="round,pad=0,rounding_size=1.2",fc=fc,ec=ec,lw=1.2,zorder=2))
    ax.text(cx,cy+(h*.17 if sub else 0),title,ha="center",va="center",fontsize=fs,fontweight="bold",color="#0f172a",zorder=3)
    if sub: ax.text(cx,cy-h*.17,sub,ha="center",va="center",fontsize=fs-.9,color="#334155",zorder=3,linespacing=1.25)
def A(x0,y0,x1,y1): ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle="-|>",mutation_scale=7,lw=1,color="#475569",zorder=1))
ax.text(50,97.5,"QuantumMind: End-to-End System Architecture",ha="center",fontsize=10,fontweight="bold")
ax.text(50,93.2,"1. INDEPENDENT REAL DATA SOURCES — NO CROSS-COHORT ROW FUSION",ha="center",fontsize=7,fontweight="bold")
cx=[13,38,63,88]; src=[("WESAD","E4 wrist signals\n+ protocol labels"),("AMIGOS","ECG, GSR\n+ SAM ratings"),("StudentLife","Phone sensing\n+ PHQ-9 / PSS"),("GAD-7","Survey items\n+ response latencies")]
ext=[("WESAD extraction","60-s windows: HR, HRV,\nEDA, TEMP, ACC"),("AMIGOS extraction","Per-trial ECG/GSR\nstatistics + SAM"),("StudentLife features","Behaviour summaries\n+ PHQ-9 labels"),("GAD-7 features","Latency-derived features;\nanswers excluded")]
for c,s,e in zip(cx,src,ext):
    B(c,85.5,22.5,9.5,s[0],s[1],"#EAF1FF","#2563EB"); B(c,70.5,22.5,9.5,e[0],e[1],"#F0F9FF","#0EA5E9"); A(c,80.7,c,75.3)
B(50,55.5,52,7.5,"PROCESSED FEATURE TABLES","Dataset-specific CSVs; original cohorts remain separate","#F8FAFC","#64748B")
for c in cx: A(c,65.6,50+(c-50)*.45,59.4)
B(50,44.5,66,8,"2. DATA SPLITTING","WESAD / AMIGOS: subject / participant groups   |   GAD-7 / StudentLife: stratified person-level splits","#FFF7ED","#C2410C",fs=7)
A(50,51.6,50,48.7)
B(50,33.5,66,8,"3. LEAKAGE-SAFE PREPROCESSING","StandardScaler (train-fit) → optional MI top-8 → PCA(4) (train-fit) → train-derived scaling to [0, π]","#FFF7ED","#C2410C",fs=7)
A(50,40.4,50,37.6)
B(24,21.8,40,11.6,"4A. CLASSICAL BENCHMARK BRANCH","Logistic Regression | RBF-SVM | Random Forest\nXGBoost | MLP\nValidation-based tuning; held-out test evaluation","#EEF2FF","#4F46E5")
B(75,21.8,46,11.6,"4B. QUANTUM VQC BENCHMARK BRANCH","Four encoders: Angle | Amplitude | Re-upload | Hybrid\n4 qubits | 3 × (Rot on 4 wires + directed CNOT ring)\n36 trainable quantum parameters","#ECFDF5","#15803D")
A(40,29.5,26,27.8); A(60,29.5,72,27.8)
for c,t,s in [(60,"ENCODE","Input state"),(75,"VQC","Rot + CNOT"),(90,"MEASURE","4 × ⟨Z$_i$⟩")]:
    B(c,11.2,12.5,6.6,t,s,"#DCF5F0" if t!="MEASURE" else "#F3E8FF","#0F766E" if t!="MEASURE" else "#7C3AED",fs=6.5)
A(66.4,11.2,68.4,11.2); A(81.4,11.2,83.4,11.2); A(75,16.0,75,14.6)
B(50,-0.0+0.0+0.0,0,0,"","", "w","w") if False else None
ax.add_patch(FancyBboxPatch((8,1.0),60,5.2,boxstyle="round,pad=0,rounding_size=1.2",fc="#ECFDF5",ec="#15803D",lw=1.2,zorder=2))
ax.text(38,4.7,"5. TRAINING, COMPARISON & EVALUATION",ha="center",va="center",fontsize=6.8,fontweight="bold",zorder=3)
ax.text(38,2.5,"Parameter-shift + Adam (quantum) | Cross-entropy / scaled MSE | Accuracy, Macro-F1, R², RMSE, diagnostic plots",ha="center",va="center",fontsize=5.3,color="#334155",zorder=3)
A(24,16.0,24,6.4); A(83.4,9.2,83.4,9.2) if False else None
ax.plot([90,90],[7.9,3.6],color="#475569",lw=1,zorder=1); A(90,3.6,68.2,3.6)
ax.text(50,-2.2,"PennyLane default.qubit noiseless simulation; classical and quantum branches are benchmarked independently, not fused.",ha="center",fontsize=5.8,color="#475569",style="italic",clip_on=False)
fig.subplots_adjust(left=.01,right=.99,top=.995,bottom=.04); fig.savefig("paper/figs/fig_arch_end_to_end.png",dpi=300); plt.close(fig)
print("done")

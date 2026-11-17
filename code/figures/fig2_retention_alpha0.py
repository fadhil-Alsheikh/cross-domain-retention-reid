import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
comps=['CDCL','Circle','Triplet','H-SIE','AQE+RR']
data={'VeRi-776 → CityFlow':{'AQE+RR':(119,95,146,True),'H-SIE':(54,-20,182,True),'Triplet':(66,34,103,True),'Circle':(61,45,81,True),'CDCL':(-16,None,None,False)},
      'CityFlow → VeRi-776':{'AQE+RR':(53,45,63,True),'H-SIE':(36,None,None,False),'Triplet':(33,26,43,True),'Circle':(1,-3,4,True),'CDCL':(19,7,40,True)}}
fig,axes=plt.subplots(1,2,figsize=(11.51,5.02),dpi=100)
for ax,(title,d) in zip(axes,data.items()):
    for y,c in enumerate(comps):
        r,lo,hi,ok=d[c]
        if ok:
            col='#2e7d32' if lo>=90 else ('#66bb6a' if lo>0 and r>=50 else ('#ffa726' if lo>0 else ('#bdbdbd' if r>5 else '#ef5350')))
            ax.barh(y,r,color=col,edgecolor='black',height=0.75)
            ax.errorbar(r,y,xerr=[[r-max(lo,-38)],[min(hi,160)-r]],fmt='none',ecolor='black',capsize=4,lw=1.2)
            if hi>160: ax.annotate('',xy=(168,y),xytext=(158,y),arrowprops=dict(arrowstyle='->',lw=1.2))
            ax.text(max(r,0)+3, y+0.3, f'{r:.0f}%' + (f'  [{lo:.0f}, {hi:.0f}]' if hi>160 else ''), va='bottom', fontweight='bold', fontsize=9.5)
        else:
            ax.barh(y,0.001,color='white')
            ax.text(2,y,'n.r. (|Δin| < 3σ)',va='center',fontsize=10,style='italic',color='#555555')
    ax.axvline(0,color='black',lw=1); ax.axvline(100,color='grey',ls='--',lw=1)
    ax.set_yticks(range(len(comps))); ax.set_yticklabels(comps,fontsize=10)
    ax.set_xlim(-40,172); ax.set_title(title,fontweight='bold',fontsize=12)
    ax.set_xlabel('Retention R = Δcross / Δin (%), with 95% bootstrap CI',fontsize=10); ax.grid(axis='x',alpha=0.3)
axes[1].legend(handles=[Line2D([0],[0],color='grey',ls='--',label='R = 100% (full transfer)'),
                        Patch(facecolor='white',edgecolor='white',label='n.r.: R not reported (3σ rule)')],loc='lower right',fontsize=9)
fig.suptitle('Component retention is direction-dependent: no component transfers symmetrically',fontweight='bold',fontsize=12)
fig.tight_layout(); fig.savefig('fig2_alpha0.png',dpi=100)

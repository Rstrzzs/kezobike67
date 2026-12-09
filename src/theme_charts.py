"""Render dark equivalents of validation figures from saved measurements."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from .pipeline import ROOT,TARGET,HOUR,SEASON

def main():
    settings={'font.family':'DejaVu Sans','figure.facecolor':'#15231b','axes.facecolor':'#15231b','savefig.facecolor':'#15231b','text.color':'#dce8d7','axes.labelcolor':'#abbba0','xtick.color':'#abbba0','ytick.color':'#abbba0','axes.edgecolor':'#354a34','axes.spines.top':False,'axes.spines.right':False}
    with plt.rc_context(settings):
        rows=pd.read_csv(ROOT/'reports/predictions.csv');h=rows[rows.partition=='holdout'].copy();h['absolute_error']=abs(h[TARGET]-h.holdout_prediction)
        fig,ax=plt.subplots(1,3,figsize=(15,4))
        ax[0].scatter(h[TARGET],h.holdout_prediction,s=7,alpha=.5,color='#b5db85');ax[0].plot([0,3500],[0,3500],color='#5d7855');ax[0].set(xlabel='Факт',ylabel='Прогноз',title='Независимые дни')
        h[h[HOUR]<24].groupby(HOUR).absolute_error.mean().plot.bar(ax=ax[1],color='#b5db85');ax[1].set_title('MAE по часам')
        h.groupby(SEASON).absolute_error.mean().plot.bar(ax=ax[2],color='#b5db85');ax[2].set_title('MAE по сезонам');ax[2].tick_params(axis='x',rotation=25)
        fig.tight_layout();fig.savefig(ROOT/'reports/errors_dark.png',dpi=150);plt.close(fig)
        imp=pd.read_csv(ROOT/'reports/permutation_importance.csv')
        fig,ax=plt.subplots(figsize=(10,6));imp.head(12).iloc[::-1].plot.barh(x='feature',y='mae_increase',legend=False,ax=ax,color='#b5db85');ax.set_title('Permutation importance: прирост MAE, 3 повтора');ax.set_xlabel('Прирост MAE');ax.set_ylabel('');fig.tight_layout();fig.savefig(ROOT/'reports/importance_dark.png',dpi=150);plt.close(fig)
    print('Dark charts rendered from saved holdout predictions and importance.')

if __name__=='__main__':main()

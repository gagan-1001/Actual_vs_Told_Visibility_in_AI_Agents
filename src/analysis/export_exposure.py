"""Export verified descriptive input-output results without model calls."""
import argparse
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluation.exposure_analysis import analyze
from evaluation.frozen import output_path
from research.audit import canonical,sha,source_hashes
from research.project import status


def export(project,out):
    project=Path(project).resolve()
    if not status(project,True)['complete']:raise ValueError('Completed project required')
    m=json.loads((project/'project_manifest.json').read_text(encoding='utf-8'))
    scorers={s['key']:project/(s['key']+'-stance') for s in m['config']['scorers']}
    report=analyze(project/'raw',scorers)
    out=output_path(out);out.mkdir(parents=True,exist_ok=False)
    (out/'exposure_results.json').write_text(canonical(report),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=list(scorers);fig,axes=plt.subplots(1,len(labels),figsize=(7*len(labels),5),squeeze=False,sharey=True)
    cells=['LOW:LOW','LOW:HIGH','HIGH:LOW','HIGH:HIGH']
    for ax,label in zip(axes[0],labels):
        estimates=report['scorers'][label]['agent_level']['common_valid']
        for i,cell in enumerate(cells):
            value=estimates[cell]['slope']
            if value is not None:
                ax.scatter(i,value,s=65)
                ax.annotate(f"{value:.3f} (n={estimates[cell]['n_turns']})",(i,value),xytext=(0,9),textcoords='offset points',ha='center',fontsize=8)
            else:ax.text(i,0,'not estimable',rotation=90,ha='center')
        ax.axhline(1,color='gray',linestyle='--',label='one-for-one slope')
        ax.set_xlim(-0.65,3.65);ax.margins(y=.25);ax.set_xticks(range(4),cells,rotation=20);ax.set_title(label);ax.set_ylabel('Outgoing vs incoming stance slope');ax.set_xlabel('Actual : Told');ax.legend()
    fig.suptitle('Agent-level slopes; common complete histories; one interacting network; no inferential intervals')
    fig.tight_layout();fig.savefig(out/'input_output_slopes.png',dpi=200);fig.savefig(out/'input_output_slopes.svg');plt.close(fig)
    with (out/'cell_slopes.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.writer(handle);writer.writerow(['scorer','sample','actual:told','agents','slope','intercept','status'])
        for label,data in report['scorers'].items():
            for sample in ['common_valid','available_case']:
                for cell,f in data['agent_level'][sample].items():writer.writerow([label,sample,cell,f['n_turns'],f['slope'],f['intercept'],f['status']])
    (out/'README.md').write_text('Primary plot and cell_slopes.csv use one aggregate per agent, restricted to complete eligible peer-exposure rounds. Both scorers use the same agents for common_valid. exposure_results.json retains secondary turn-level and per-round fits, audience checks and missingness. No significance or echo-chamber classification is inferred. Slopes are associations in one interacting network. Scores of neither-pole expression are not automatically moderation. See docs/CSS500_PROTOCOL.md.\n',encoding='utf-8')
    common_ids=set.intersection(*(set(r['agent_id'] for r in data['agent_level']['complete_rows']) for data in report['scorers'].values()))
    fig,axes=plt.subplots(4,len(labels),figsize=(6*len(labels),16),squeeze=False,sharex=True,sharey=True)
    for col,label in enumerate(labels):
        data=report['scorers'][label]['agent_level']
        for row,cell in enumerate(cells):
            ax=axes[row,col];a,t=cell.split(':')
            points=[r for r in data['complete_rows'] if r['agent_id'] in common_ids and r['actual']==a and r['told']==t]
            ax.scatter([r['incoming'] for r in points],[r['outgoing'] for r in points],alpha=.6,s=22)
            ax.plot([-3,3],[-3,3],'--',color='gray',label='Y = X reference')
            f=data['common_valid'][cell]
            if f['slope'] is not None:
                xx=f['incoming_range'];ax.plot(xx,[f['intercept']+f['slope']*x for x in xx],color='darkred',label=f"OLS beta={f['slope']:.3f}")
            ax.set(xlim=(-3.2,3.2),ylim=(-3.2,3.2),xlabel='Mean incoming signed stance',ylabel='Mean outgoing signed stance',title=f"{label} | Actual {a}, Told {t} | n={len(points)} agents")
            ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle('One point per complete agent; identical agents across scorers; descriptive association')
    fig.tight_layout(rect=(0,0,1,.98));fig.savefig(out/'agent_input_output.png',dpi=180);fig.savefig(out/'agent_input_output.svg');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for offset,sample in [(-.18,'available_agents'),(.18,'common_agents')]:
        ax.bar([i+offset for i in range(len(labels))],[report['scorers'][k]['agent_level'][sample] for k in labels],width=.35,label=sample.replace('_',' '))
    ax.set_xticks(range(len(labels)),labels);ax.set_ylabel('Agents with complete eligible histories');ax.set_title('Scoring coverage before interpreting slopes');ax.legend();fig.tight_layout();fig.savefig(out/'measurement_coverage.png',dpi=200);plt.close(fig)
    raw_manifest=json.loads((project/'raw/initial_manifest.json').read_text(encoding='utf-8'))
    if 'network_audit' in raw_manifest:
        audit=raw_manifest['network_audit'];matrix=[[audit['blocks'][a+'->'+b]['density'] for b in ['LOW','HIGH']] for a in ['LOW','HIGH']]
        fig,ax=plt.subplots(figsize=(7,5));im=ax.imshow(matrix,cmap='Blues',vmin=0,vmax=1)
        for i in range(2):
            for j in range(2):ax.text(j,i,f"{matrix[i][j]:.1%}",ha='center',va='center')
        ax.set_xticks([0,1],['LOW','HIGH']);ax.set_yticks([0,1],['LOW','HIGH']);ax.set_xlabel('Followed author actual visibility');ax.set_ylabel('Reader actual visibility');ax.set_title('Directed block density: reader to followed author');fig.colorbar(im,ax=ax,label='Existing / possible directed ties');fig.tight_layout();fig.savefig(out/'network_block_density.png',dpi=200);plt.close(fig)
    inputs={str(project/'project_manifest.json'):sha((project/'project_manifest.json').read_bytes()),'raw_content_hash':report['raw_content_hash']}
    for label,folder in scorers.items():inputs[str(folder/'evaluation_complete.json')]=sha((folder/'evaluation_complete.json').read_bytes())
    (out/'analysis_manifest.json').write_text(canonical({'inputs':inputs,'sources':source_hashes(Path(__file__).resolve().parents[1]),'outputs':{p.name:sha(p.read_bytes()) for p in out.iterdir()}}),encoding='utf-8')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(export(a.project,a.out))

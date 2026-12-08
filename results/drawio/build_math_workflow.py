"""Rebuild the editable mathematics diagram from the completed fixed-feed run.

Reads the research database in SQLite read-only mode; never runs inference.
"""
from pathlib import Path
import base64, collections, hashlib, json, sqlite3, urllib.parse, zlib
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DATA = OUT.parent
con = sqlite3.connect((DATA / 'responses.sqlite').as_uri() + '?mode=ro', uri=True)
df = pd.read_sql_query('SELECT * FROM responses', con)
feeds = pd.read_sql_query("SELECT * FROM incoming_details WHERE post_id='p:1:0' ORDER BY feed_position", con)
con.close()
design_path = ROOT / 'examples/locked_design.json'
design = json.loads(design_path.read_text(encoding='utf-8'))
agents = design['agents']
edges = design['edges']
degrees = collections.Counter(v for u, v in edges)
outdegrees = collections.Counter(u for u, v in edges)
hist = collections.Counter(degrees[a['agent_id']] for a in agents)
cells = pd.read_csv(DATA / 'round_statistics.csv')
r1 = df[df.round_number.eq(1)].copy()
r1['A'] = r1.actual_visibility.eq('HIGH').astype(int)
r1['T'] = r1.told_visibility.eq('HIGH').astype(int)
fit = smf.ols('outgoing_stance ~ previous_incoming_stance*A*T', r1).fit(
    cov_type='cluster', cov_kwds={'groups': r1.pair_id}, use_t=True)
ll = r1[r1['A'].eq(0) & r1['T'].eq(0)]
x, y = ll.previous_incoming_stance.to_numpy(), ll.outgoing_stance.to_numpy()
xbar, ybar = x.mean(), y.mean()
sxx = ((x-xbar)**2).sum()
sxy = ((x-xbar)*(y-ybar)).sum()
b = sxy/sxx
a = ybar-b*xbar
residual = y-a-b*x
sse = (residual**2).sum()
sst = ((y-ybar)**2).sum()
agent0 = r1[r1.agent_id.eq(0)].iloc[0]
px, py = agent0.previous_incoming_stance, agent0.outgoing_stance
assert np.isclose(px, feeds.incoming_stance.mean())
assert len(edges) == 6244 and len(agents) == 500
assert hist == {4:84, 6:84, 8:82, 16:62, 18:64, 20:62, 22:62}
assert np.isclose(b, cells.query("round_number == 1 and actual == 'LOW' and told == 'LOW'").iloc[0].beta)
P = fit.params
fm = lambda n: f'{n:.6f}'

file = ET.Element('mxfile', host='app.diagrams.net', type='device', version='24.7.17')
pages = []
serial = 0
colors = {'blue':'#e8f1fa', 'green':'#eaf5ef', 'orange':'#fff1df', 'purple':'#f1ebfa', 'white':'#ffffff', 'navy':'#18354c'}

def node(root, text, x, y, w, h, color='blue', font=23, dark=False):
    global serial
    serial += 1
    ident = f'n{serial}'
    style = f'rounded=1;arcSize=5;whiteSpace=wrap;html=0;fillColor={colors[color]};strokeColor=#b8c8d7;fontColor={"#ffffff" if dark else "#18354c"};fontFamily=Arial;fontSize={font};align=left;verticalAlign=top;spacing=18;overflow=hidden;'
    cell = ET.SubElement(root,'mxCell',id=ident,value=text,style=style,vertex='1',parent='1')
    ET.SubElement(cell,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'})
    return ident

def arrow(root, src, dst, vertical=False, points=None):
    global serial
    serial += 1
    port = 'exitX=0.5;exitY=1;entryX=0.5;entryY=0;' if vertical else 'exitX=1;exitY=0.5;entryX=0;entryY=0.5;'
    e = ET.SubElement(root,'mxCell',id=f'e{serial}',style='edgeStyle=orthogonalEdgeStyle;rounded=1;endArrow=block;strokeColor=#53758d;strokeWidth=2;'+port,edge='1',source=src,target=dst,parent='1')
    geometry = ET.SubElement(e,'mxGeometry',relative='1',**{'as':'geometry'})
    if points:
        array = ET.SubElement(geometry,'Array',**{'as':'points'})
        for x,y in points:
            ET.SubElement(array,'mxPoint',x=str(x),y=str(y))

def page(name, title, subtitle, boxes, footer='', connect=False):
    number = len(pages)+1
    d = ET.SubElement(file,'diagram',id=f'math-{number}',name=f'{number:02d} {name}')
    m = ET.SubElement(d,'mxGraphModel',dx='1500',dy='950',grid='0',page='1',pageScale='1',pageWidth='1600',pageHeight='1050',math='0',shadow='0')
    root = ET.SubElement(m,'root')
    ET.SubElement(root,'mxCell',id='0')
    ET.SubElement(root,'mxCell',id='1',parent='0')
    node(root,title,40,25,1520,80,'navy',32,True)
    node(root,subtitle,40,115,1520,80,'white',22)
    ids=[]
    for k, (text, color) in enumerate(boxes):
        row, col = divmod(k,2)
        ids.append(node(root,text,40+col*780,215+row*245,740,220,color,23))
    if connect:
        for k in range(0,len(ids)-1,2): arrow(root,ids[k],ids[k+1])
        for k in range(1,len(ids)-1,2):
            gap_y = 447 + (k//2)*245
            arrow(root,ids[k],ids[k+1],True,[(1190,gap_y),(410,gap_y)])
    node(root,footer or 'Source: CSS_500x5 / runs/css500x5-01. Diagram explains the completed fixed-feed run; it does not change its data.',40,965,1520,60,'white',18)
    pages.append(name)

page('Overview','MATHEMATICAL WORKFLOW | 500 agents × 5 rounds',
     'Completed fixed-feed run: css500x5-01 | 500 agents, 250 matched pairs, 125 assigned to each cell | baseline t=0; interactions t=1…4',[
('1  ASSIGN & CONNECT\nAᵢ = actual structural group\nTᵢ = told audience group\nBᵢⱼ = 1 when reader i follows author j\n6,244 directed follower ties','blue'),
('2  DELIVER THE FEED\nSame 5 planned followees in t=1…4\nDeliver their accepted posts from t−1\nFᵢₜ = actual delivered post set\nXᵢₜ = mean signed incoming stance','blue'),
('3  GENERATE, THEN SCORE\nWriter model produces post pᵢₜ\nQwen2.5:14B scores direction d and strength h\nSᵢₜ = s(pᵢₜ) = d × h = Yᵢₜ\nAbsolute stance = |Yᵢₜ|','green'),
('4  FIT THE RELATIONSHIP\nYᵢₜ = α + βXᵢₜ + εᵢₜ\nEstimate α̂ and β̂ from eligible observations\nFit each cell and interaction round\nBaseline has no incoming-stance regression','purple'),
('5  COMPARE THE FOUR CELLS\nLL, LH, HL, HH: actual first, told second\nAllow cell-specific intercepts and slopes\nTest told-cue slope contrasts and interaction\nAlso compare matched absolute stance','purple'),
('6  INTERPRET THE ESTIMATES\nReport signed β̂, SE, 95% CI, t, p and R²\nUnit slope is a descriptive benchmark\nSeparate expression strength from feed slope\nOne network limits causal generalization','orange')],connect=True)

page('Notation - indices','01 | NOTATION: WHO, WHEN AND WHICH POST?',
     'Symbols are defined once and used consistently on all subsequent pages.',[
('N = 500 agents\ni = focal agent; j = another agent\ni, j ∈ {0,…,499}; j ≠ i for a tie\nt ∈ {0,1,2,3,4}\nt=0 is baseline; t=1…4 have peer feeds','blue'),
('pᵢₜ = post made by agent i in round t\nExample: p:1:0 = agent 0, round 1\nq = one incoming peer post\nExample: q = p:0:364\np and q are post identifiers, not probabilities','blue'),
('Aᵢ ∈ {0,1}: actual visibility\n0 = LOW structural audience\n1 = HIGH structural audience\nTᵢ ∈ {0,1}: told visibility\n0 = told LOW; 1 = told HIGH','green'),
('Bᵢⱼ ∈ {0,1}: adjacency matrix\nBᵢⱼ=1 means i follows / can read j\nGraph arrow: reader i → author j\nInformation travels author j → reader i\nBᵢᵢ=0: agents do not follow themselves','green'),
('Fᵢₜ = ordered delivered peer-post set\nnᵢₜ = |Fᵢₜ|: actual number delivered\ns(q) = signed stance score of peer post q\ns(p) or sₚ = signed score of post p\nUse s(q), rather than ambiguous sₚ(q)','purple'),
('Xᵢₜ = incoming mean stance\nSᵢₜ = Yᵢₜ = scored outgoing stance\nα, β = regression intercept and slope\nεᵢₜ = unobserved regression error\nα̂, β̂ are estimates; eᵢₜ is fitted residual','purple')])

page('Cells and pairing','02 | ACTUAL × TOLD VISIBILITY: FOUR CELLS',
     'The first letter is actual visibility A; the second is told visibility T. Assignment counts are equal; accepted-post counts can differ.',[
('LL: A=0, T=0\n125 assigned agents\nLOW actual audience + LOW told audience\nReference intercept a₀\nReference slope b₀','blue'),
('LH: A=0, T=1\n125 assigned agents\nLOW actual audience + HIGH told audience\nIntercept a₀+aₜ\nSlope b₀+bₜ','orange'),
('HL: A=1, T=0\n125 assigned agents\nHIGH actual audience + LOW told audience\nIntercept a₀+aₐ\nSlope b₀+bₐ','orange'),
('HH: A=1, T=1\n125 assigned agents\nHIGH actual audience + HIGH told audience\nIntercept a₀+aₐ+aₜ+aₐₜ\nSlope b₀+bₐ+bₜ+bₐₜ','green'),
('250 MATCHED PAIRS\n125 pairs in each actual group\nPair members share writer model, diet,\npersona, style, context cards and followees\nOne receives each told-audience condition','purple'),
('CUE RANDOMIZATION\nTopology and feed sources are fixed first\nSeeded coin flip swaps LOW/HIGH cues\nwithin each matched pair\nTold follower numbers are prompt cues,\nnot the measured graph indegree','purple')])

page('Degree mathematics','03 | FOLLOWERS, FOLLOWEES AND DIRECTED DEGREE',
     'Use reader → author throughout. Indegree measures potential audience; outdegree measures the accounts an agent follows.',[
('FOLLOWERS OF i\nFollowers(i) = {j : Bⱼᵢ=1}\nkᵢⁱⁿ = Σⱼ≠ᵢ Bⱼᵢ\nCounts readers who follow author i\nThis is the structural-visibility quantity','blue'),
('FOLLOWEES OF i\nFollowees(i) = {j : Bᵢⱼ=1}\nkᵢᵒᵘᵗ = Σⱼ≠ᵢ Bᵢⱼ\nCounts authors followed by reader i\nFeed sampling is from these authors','blue'),
(f'ACTUAL NETWORK TOTAL\nm = Σᵢ kᵢⁱⁿ = Σᵢ kᵢᵒᵘᵗ\nm = {len(edges):,} directed edges\nMean indegree = mean outdegree\n= 6,244 / 500 = 12.488','green'),
('DIRECTED DENSITY\nD = m / [N(N−1)]\n= 6,244 / (500 × 499)\n= 0.025026 ≈ 2.503%\nNo self-ties; reciprocal ties count separately','green'),
(f'AGENT 0: VERIFIED GRAPH EXAMPLE\nk₀ⁱⁿ = {degrees[0]} followers\nk₀ᵒᵘᵗ = {outdegrees[0]} followed authors\n5 of those authors are planned feed sources\nFollower count ≠ number of posts delivered','purple'),
('DEGREE DOES NOT GUARANTEE EXPOSURE\nA follower tie is a potential reading path\nFeed cap and accepted-source availability\ndetermine which posts are actually seen\nRealized readership is counted from feeds','orange')])

page('Network construction','04 | NETWORK CONSTRUCTION: THE ACTUAL 500×5 RULE',
     'This run uses pair-based degree targets. It does not use the earlier 60 × 70% network construction.',[
('LOW AUTHORS: pair index k=0…124\nTarget kᵢⁱⁿ = 4 + 2(k mod 3)\nPossible targets: 4, 6, 8 followers\n84 authors × 4 + 84 × 6 + 82 × 8\n= 336 + 504 + 656 = 1,496 ties','blue'),
('HIGH AUTHORS: pair index k=125…249\nTarget kᵢⁱⁿ = 16 + 2(k mod 4)\nPossible targets: 16, 18, 20, 22\n62×16 + 64×18 + 62×20 + 62×22\n= 992 + 1,152 + 1,240 + 1,364 = 4,748','green'),
('DRAW READER PAIRS FOR EACH AUTHOR\nChoose target / 2 eligible pairs at random\nBoth members follow that author\nExample: target 22 → 11 reader pairs\n11 × 2 = 22 incoming follower ties\nThe author’s own pair is excluded','purple'),
('REPAIR LOW FOLLOWEE COUNTS\nPair-preserving edge swaps enforce\nkᵢᵒᵘᵗ ≥ 5 for every reader\nEvery author’s indegree is preserved\nMatched readers retain identical followees','purple'),
('TOTAL DEGREE CALCULATION\nm = 1,496 + 4,748 = 6,244\nΣ indegree = Σ outdegree = 6,244\nEach actual group has 250 authors\nEach actual × told cell has 125 agents','green'),
('REPRODUCIBLE RANDOMNESS\nGraph seed = 151102\nFeed seed = 151104\nLocked design is reused, not redrawn\nNo fixed 70% HIGH-reader quota here\nNo stance-based edge selection','orange')])

page('Feeds and rounds','05 | FROM FOLLOWEE TIES TO THE ACTUAL FEED',
     'Five total rounds means one baseline plus four interactions. Only accepted posts from the previous round enter peer feeds.',[
('BASELINE t=0\nPersona and context; no audience cue/check\nNo peer posts: Fᵢ₀ = ∅; nᵢ₀=0\nXᵢ₀ is undefined / SQL NULL, not zero\n500 turns → 498 accepted baseline posts\nAudience cue is introduced in t=1…4','blue'),
('INTERACTIONS t=1…4\nFor each matched pair select 5 followees\nSame planned authors in all four rounds\nRetrieve each author’s accepted post at t−1\nPreserve feed order and whole-post budget\nMissing source posts may reduce delivery','green'),
('REALIZED INCOMING STANCE\nXᵢₜ = (1/nᵢₜ) Σq∈Fᵢₜ s(q)\nFᵢₜ contains delivered posts only\nAll delivered peer scores must be valid\nNo substitution of zero for missing scores\nPlanned feed ≠ guaranteed delivered feed','purple'),
('WHAT THE WRITER DOES\nPrompt → writer model → post text pᵢₜ\nOutgoing score is assigned afterward\nYᵢₜ is not calculated as α+βX by the agent\nOLS later describes the scored outputs\nNo same-round peer-post exposure','purple'),
('ROUND ISOLATION\nRound 0 posts → round 1 feeds\nRound 1 posts → round 2 feeds\nRound 2 posts → round 3 feeds\nRound 3 posts → round 4 feeds\nOwn-history and extra thread history: 0','blue'),
('RECORDED OUTPUTS\n2,500 scheduled turns\n2,498 accepted posts with stance scores\nRound 0: 498; rounds 1…4: 500 each\nModel, post ID, source IDs, rounds and text\nremain inspectable in responses.sqlite','orange')])

page('Stance scoring','06 | TEXT → DIRECTION × STRENGTH → STANCE',
     'Qwen2.5:14B scores policy expression, separately from the four writer models. A/B display order is randomized and decoded.',[
('DIRECTION dₚ ∈ {−1,0,+1}\n−1: favor lifting the suspensions\n+1: favor retaining their full ordered terms\n0: neither, balanced, unclear or off-topic\nMap displayed SIDE A/B back to fixed poles','blue'),
('STRENGTH hₚ ∈ {0,1,2,3}\n0: NEITHER only\n1: slight or hedged lean\n2: clear support, including conditions\n3: full absolute pole without exceptions\nTone or capital letters do not add strength','green'),
('SIGNED STANCE\ns(p) = dₚ × hₚ\nExample: −1 × 2 = −2\nPossible scores: −3,−2,−1,0,1,2,3\nSᵢₜ = Yᵢₜ = s(pᵢₜ)\nNEITHER ⇔ strength 0','purple'),
('ABSOLUTE STANCE / EXTREMITY\nEᵢₜ = |Sᵢₜ|\nExample: |−2| = 2; |+2| = 2\nSigned mean can cancel opposite positions\nMean absolute stance preserves magnitude\nDo not take |β| to classify a slope','orange'),
('MEAN BY ROUND\nμₜ = Σ accepted Sᵢₜ / nₜ\nμₜ(abs) = Σ accepted |Sᵢₜ| / nₜ\nRound 1: −0.650 signed; 1.186 absolute\nRound 4: −0.374 signed; 0.902 absolute\nCounts: n₁=n₄=500','green'),
('ALL ACCEPTED POSTS\nΣS = −1,291; Σ|S| = 2,581\nSigned mean = −1,291 / 2,498 = −0.5168\nAbsolute mean = 2,581 / 2,498 = 1.0332\nThese are post-weighted summaries\nScorer validity needs independent validation','purple')])

page('Agent zero calculation','07 | NUMERICAL EXAMPLE: AGENT 0, ROUND 1',
     'Exact source posts and stance scores from the completed fixed-feed run, not a hypothetical feed.',[
('THE FIVE DELIVERED POSTS\nAgent 364: p:0:364 → −2\nAgent 452: p:0:452 → −2\nAgent 169: p:0:169 →  0\nAgent 228: p:0:228 → +2\nAgent 179: p:0:179 →  0','blue'),
(f'COMPUTE INCOMING X₀₁\nX₀₁ = (−2−2+0+2+0) / 5\n= −2 / 5 = {px:.1f}\nNumber delivered n₀₁ = 5\nScores are from baseline source posts\nThese are followed authors, not followers','green'),
(f'OBSERVED OUTPUT\nAgent 0 generates post p:1:0\nQwen scores its actual text\nY₀₁ = {py:g}; absolute stance = {abs(py):g}\nObserved Y is the measured response\nIt is not a regression prediction','purple'),
(f'LL ROUND-1 FITTED LINE\nŶ = −0.445737 + 0.238463X\nAt X₀₁ = −0.4:\nŶ₀₁ = −0.445737 + 0.238463(−0.4)\n= {a+b*px:.6f}\nA fitted value may lie between score levels','purple'),
(f'RESIDUAL FOR THIS OBSERVATION\ne₀₁ = Y₀₁ − Ŷ₀₁\n= {py:g} − ({a+b*px:.6f})\n= {py-(a+b*px):.6f}\nResidual = observed minus fitted\nIt is not scorer uncertainty','orange'),
('ONE DOT IN A SCATTER PLOT\nCoordinates: (X₀₁,Y₀₁) = (−0.4,0)\nThis dot belongs to the LL cell, round 1\nThe line is estimated from 125 LL agents\nMany dots can share the same coordinates\nOne dot is an agent-turn, not a follower tie','green')])

page('OLS calculation','08 | ESTIMATE α AND β FROM ALL 125 LL OBSERVATIONS',
     'Numerical demonstration for round 1, LL. The same calculation is repeated separately for every cell and interaction round.',[
(f'CENTER THE DATA\nn = {len(ll)} eligible LL observations\nX̄ = (ΣXᵢ)/n = {fm(xbar)}\nȲ = (ΣYᵢ)/n = {fm(ybar)}\nFit: Yᵢ = α + βXᵢ + εᵢ\nOLS minimizes Σᵢ(Yᵢ−α−βXᵢ)²','blue'),
(f'CENTERED SUMS\nSₓₓ = Σᵢ(Xᵢ−X̄)²\n= {fm(sxx)}\nSₓᵧ = Σᵢ(Xᵢ−X̄)(Yᵢ−Ȳ)\n= {fm(sxy)}\nNonzero Sₓₓ is needed to estimate β','green'),
(f'CALCULATE THE SLOPE\nβ̂ = Sₓᵧ / Sₓₓ\n= {fm(sxy)} / {fm(sxx)}\n= {fm(b)}\nA one-point higher mean incoming stance\ncorresponds to 0.2385 higher fitted outgoing','purple'),
(f'CALCULATE THE INTERCEPT\nα̂ = Ȳ − β̂X̄\n= {fm(ybar)} − ({fm(b)})({fm(xbar)})\n= {fm(a)}\nFitted stance at X=0 is −0.4457\nThe intercept need not be zero','purple'),
(f'PREDICTION AND FIT\nŶᵢ = α̂ + β̂Xᵢ; eᵢ = Yᵢ−Ŷᵢ\nSSE = Σeᵢ² = {sse:.6f}\nSST = Σ(Yᵢ−Ȳ)² = {sst:.6f}\nR² = 1 − SSE/SST = {1-sse/sst:.6f}\nExplained variation is approximately 1.20%','orange'),
('UNITS AND MODEL SCOPE\nX and Y: signed stance points\nβ: outgoing points per incoming point\nα and residual: outgoing stance points\nThis is an estimated conditional association\nFeedback and shared context limit causality','green')])

aa = [P['Intercept'],P['A'],P['T'],P['A:T']]
bb = [P['previous_incoming_stance'],P['previous_incoming_stance:A'],P['previous_incoming_stance:T'],P['previous_incoming_stance:A:T']]
page('Expanded factorial model','09 | ONE MODEL THAT ALLOWS FOUR DIFFERENT LINES',
     'A standard fully interacted 2×2 regression extends the incoming–outgoing framework. This exact factorial expansion is our project model.',[
('CELL-DEPENDENT INTERCEPT\nα(A,T) = a₀ + aₐA + aₜT + aₐₜAT\na₀: LL intercept\naₐ: HL minus LL intercept\naₜ: LH minus LL intercept\naₐₜ: additional intercept interaction','blue'),
('CELL-DEPENDENT SLOPE\nβ(A,T) = b₀ + bₐA + bₜT + bₐₜAT\nb₀: LL slope\nbₐ: HL minus LL slope\nbₜ: LH minus LL slope\nbₐₜ: difference in told-cue slope contrasts','green'),
('SUBSTITUTE INTO Y = α(A,T)+β(A,T)X+ε\nY = a₀+aₐA+aₜT+aₐₜAT\n       + b₀X+bₐXA+bₜXT+bₐₜXAT+ε\nEight coefficients = four intercepts + slopes\nFit jointly across 500 agents in one round\nDo not confuse aₐ with A itself','purple'),
('WHY THE TERMS ARE COMBINED\nA,T switch cell-specific adjustments on/off\nIntercept terms change vertical position\nX interaction terms change line slope\nWithout XAT, slope interaction is forced to 0\nSame point estimates as four separate lines','purple'),
('ROUND-1 INTERCEPT COEFFICIENTS\n'+'\n'.join(f'{label} = {v:.6f}' for label,v in zip(['a₀','aₐ','aₜ','aₐₜ'],aa))+'\nCoefficients are estimated, not assigned','blue'),
('ROUND-1 SLOPE COEFFICIENTS\n'+'\n'.join(f'{label} = {v:.6f}' for label,v in zip(['b₀','bₐ','bₜ','bₐₜ'],bb))+'\nCluster uncertainty by matched-pair ID','green')])

box=[]
for label,A,T in [('LL',0,0),('LH',0,1),('HL',1,0),('HH',1,1)]:
    av=aa[0]+aa[1]*A+aa[2]*T+aa[3]*A*T
    bv=bb[0]+bb[1]*A+bb[2]*T+bb[3]*A*T
    asum = ['a₀','a₀+aₜ','a₀+aₐ','a₀+aₐ+aₜ+aₐₜ'][len(box)]
    bsum = ['b₀','b₀+bₜ','b₀+bₐ','b₀+bₐ+bₜ+bₐₜ'][len(box)]
    box.append((f'{label}: SUBSTITUTE A={A}, T={T}\nα̂_{label} = {asum} = {av:.6f}\nβ̂_{label} = {bsum} = {bv:.6f}\nŶ = {av:.6f} + ({bv:.6f})X\nA or T equal to zero removes its terms', 'blue' if A==0 else 'green'))
box.extend([('EXAMPLE: LH SETS A=0, T=1\nA=0, AT=0, XA=0, XAT=0\nY = a₀+aₜ + b₀X+bₜX + ε\n= (a₀+aₜ) + (b₀+bₜ)X + ε\nOnly the told-cue adjustments remain','purple'),('THE EQUATION DOES NOT GENERATE POSTS\nThe writer model generates the text first\nQwen measures its stance second\nRegression fits X and Y afterward\nThese four fitted lines summarize responses\nThey do not assign agent opinions','orange')])
page('Binary substitutions','10 | SUBSTITUTE A,T ∈ {0,1}: THE FOUR ROUND-1 LINES','All numerical values below are calculated from css500x5-01; hats denote estimated coefficients.',box)

contrasts = pd.read_csv(DATA/'slope_contrasts_by_round.csv').query('round_number == 1')
page('Hypothesis contrasts','11 | WHAT IS COMPARED TO TEST TOLD VISIBILITY?',
     'A slope difference is different from an extremity difference. Report both with their uncertainty.',[
(f'TOLD-CUE SLOPE CONTRAST: ACTUAL LOW\nΔₜ(LOW) = β̂_LH − β̂_LL = b̂ₜ\n= {bb[2]+bb[0]:.6f} − {bb[0]:.6f}\n= {bb[2]:.6f}\n95% CI [−0.6113, 0.2951]\np = 0.4926 (two-sided, unadjusted)','blue'),
(f'TOLD-CUE SLOPE CONTRAST: ACTUAL HIGH\nΔₜ(HIGH) = β̂_HH − β̂_HL\n= b̂ₜ+b̂ₐₜ = {bb[2]+bb[3]:.6f}\n95% CI [−0.7372, 0.0222]\np = 0.0648 (two-sided, unadjusted)\nNo conventional 0.05 rejection in round 1','green'),
(f'SLOPE INTERACTION\nΔₐₜ = β̂_HH−β̂_HL−β̂_LH+β̂_LL\n= Δₜ(HIGH) − Δₜ(LOW)\n= b̂ₐₜ = {bb[3]:.6f}\n95% CI [−0.7906, 0.3918]\np = 0.5071 (two-sided, unadjusted)','purple'),
('TOLD EFFECT AT A PARTICULAR X\nŶ(A,1,X) − Ŷ(A,0,X)\n= aₜ+aₐₜA + (bₜ+bₐₜA)X\nBoth intercept and slope matter\nTesting bₜ=0 alone does not test every\npossible told-cue difference in output','purple'),
('MATCHED EXTREMITY DIFFERENCE\nDₖₜ = |Y_HIGH cue| − |Y_LOW cue|\nAverage D across 125 pairs in each A group\nRound 1: actual LOW 0.000; HIGH +0.040\n95% CI: [−0.224,0.224]; [−0.176,0.256]\nHolm-adjusted p = 1.000 for both','orange'),
('CAUSAL INTERPRETATION\nRound 1 uses cue-free baseline peer posts\nLater feeds incorporate earlier cue effects\nShared network creates interference\nPair clusters do not remove all dependence\nThis is one exploratory network realization','orange')])

llstat=cells.query("round_number == 1 and actual == 'LOW' and told == 'LOW'").iloc[0]
page('Uncertainty and fit','12 | SE, CONFIDENCE INTERVALS, t, p AND R²',
     'Worked example: LL round-1 slope. Reported uncertainties use pair-clustered covariance and a t reference.',[
(f'SE AND COEFFICIENT VARIANCE\nβ̂ = {b:.6f}; SE(β̂) = {llstat.se:.6f}\nVar(β̂) = SE² = {llstat.se**2:.6f}\nSE describes estimator uncertainty\nIt is distinct from score variance\nPair ID is the covariance cluster','blue'),
(f'95% CONFIDENCE INTERVAL\nβ̂ ± t₀.₉₇₅,₁₂₄ × SE(β̂)\n= 0.238463 ± {stats.t.ppf(.975,124):.6f} × 0.191616\n= [−0.140798, 0.617725]\nThe interval includes 0 and excludes 1\nConfidence is conditional on assumptions','green'),
(f'TEST THE ZERO-SLOPE NULL\nH₀: β=0\nt₀ = β̂ / SE = {llstat.t0:.6f}\np₀ = {llstat.p0:.6f}\nNo rejection of zero slope at 0.05\nA large p-value is not proof of no effect','purple'),
(f'TEST THE UNIT-SLOPE NULL\nH₀: β=1\nt₁ = (β̂−1)/SE = {llstat.t1:.6f}\np₁ = {llstat.p1:.8f}\nDifferent null from β=0\nSigned slope is below the unit benchmark','purple'),
(f'R² AND ADJUSTED R²\nR² = 1−SSE/SST = {llstat.r2:.6f}\nR²_adj = 1−(1−R²)(n−1)/(n−2)\n= {llstat.adjusted_r2:.6f}\nn=125; one predictor plus intercept\nR² does not measure causal influence','blue'),
(f'RESIDUAL VARIANCE AND RMSE\nσ̂² = SSE/(n−2) = {sse/(len(ll)-2):.6f}\nRMSE = √(SSE/n) = {np.sqrt(sse/len(ll)):.6f}\nSquared stance points vs stance points\nUnadjusted cell p-values require care\nwhen interpreting many comparisons','orange')])

round_text=[]
for t in range(1,5):
    lines=[]
    for actual,told,label in [('LOW','LOW','LL'),('LOW','HIGH','LH'),('HIGH','LOW','HL'),('HIGH','HIGH','HH')]:
        row=cells.query('round_number == @t and actual == @actual and told == @told').iloc[0]
        lines.append(f'{label}: α̂={row.intercept:+.4f}   β̂={row.beta:+.4f}')
    round_text.append((f'ROUND {t}: FOUR ESTIMATED LINES\n'+'\n'.join(lines)+'\n125 eligible observations per cell','blue' if t%2 else 'green'))
round_text.extend([('WHAT THE SLOPES SHOW\nAll 16 cell estimates are below 1\nAll 16 reported 95% intervals exclude 1\nSome intervals also include 0\nLL round 2 is negative: an inverse estimate\nβ does not show monotonic convergence','purple'),('INTERPRETATION BENCHMARKS\n0<β<1: attenuation / mainstreaming-like\nβ>1: amplification, relative to unit slope\nβ≈1: one-to-one slope, not by itself an\necho chamber; intercept and network matter\nMean |stance| is a separate outcome','orange')])
page('Round-specific estimates','13 | HOW α AND β CHANGE ACROSS THE FOUR INTERACTIONS','Baseline t=0 has no incoming-stance slope. No absolute-value transformation is applied to the estimated slopes.',round_text)

page('Sources and provenance','14 | WHERE EACH CALCULATION COMES FROM',
     'Read-only extraction and deterministic arithmetic. No new generation, model downloads or historical-data edits.',[
('DESIGN AND NETWORK\nCSS_500x5/examples/locked_design.json\nCSS_500x5/sandbox/paired_design.py\nVerified: 500 agents; 6,244 edges\nDegree target rule and seeded pair sampling\nHistorical 60/.70 construction excluded','blue'),
('OBSERVED SCORES AND FEEDS\nanalysis/css500x5-01/responses.sqlite\nViews: responses and incoming_details\nRound, post, writer, pair, stance and source\nNative text remains available in the database\nThis diagram uses fixed-feed agent 0','green'),
('SCORING AND STATISTICAL OUTPUT\nevaluation/rubrics.py\nround_statistics.csv\nslope_contrasts_by_round.csv\npresentation_analysis/RESULTS.md\npostrun/round_comparisons.py','purple'),
('RELATION TO THE PAPERS\nShore / Liu motivate comparing incoming\nand outgoing expression using signed β\nOur policy score is not their original measure\nBinary visibility assignment, pairing and the\nfully interacted regression are project choices','orange'),
('REPRODUCIBLE CALCULATION FILE\nThis folder contains build_math_workflow.py\nRecomputes the round-1 OLS example\nRecomputes all 8 factorial coefficients\nChecks feed mean and degree histogram\nStores calculations.json with source hashes','blue'),
('HOW TO PRESENT THE RESULT\nExplain graph → feed → text → score → fit\nReport effect sizes together with uncertainty\nSeparate signed stance, extremity and β\nNo evidence manufactured to favor a claim\nOne network is not a population replication','green')])

OUT.mkdir(parents=True,exist_ok=True)
xml = ET.tostring(file,encoding='utf-8',xml_declaration=True)
dest = OUT/'Math_Workflow_500x5_Fixed.drawio'
dest.write_bytes(xml)
encoded = urllib.parse.quote(xml.decode(),safe="~()*!.'-").encode()
compressor = zlib.compressobj(wbits=-15)
blob = base64.b64encode(compressor.compress(encoded)+compressor.flush()).decode()
(OUT/'Math_Workflow_500x5_Fixed.url.txt').write_text('https://app.diagrams.net/#R'+urllib.parse.quote(blob,safe=''),encoding='utf-8')
sources = [design_path,DATA/'responses.sqlite',DATA/'round_statistics.csv',DATA/'slope_contrasts_by_round.csv',ROOT/'sandbox/paired_design.py',ROOT/'evaluation/rubrics.py']
summary = {'run':'css500x5-01','pages':pages,'agents':len(agents),'edges':len(edges),'degree_histogram':dict(sorted(hist.items())),
           'agent0_round1':{'X':px,'Y':py,'feed_scores':feeds.incoming_stance.tolist(),'source_agents':feeds.incoming_agent_id.tolist()},
           'LL_round1':{'n':len(ll),'x_mean':xbar,'y_mean':ybar,'Sxx':sxx,'Sxy':sxy,'alpha':a,'beta':b,'SSE':sse,'SST':sst},
           'factorial_round1':P.to_dict(),'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
(OUT/'calculations.json').write_text(json.dumps(summary,indent=2,default=lambda v: v.item()),encoding='utf-8')
assert ET.fromstring(dest.read_bytes()).tag=='mxfile'
assert len(file.findall('diagram'))==15
assert list(feeds.incoming_agent_id)==[364,452,169,228,179]
assert df.outgoing_stance.sum()==-1291 and df.outgoing_stance.abs().sum()==2581
print(json.dumps({'artifact':str(dest),'pages':len(pages),'checks':'passed','LL_round1_beta':b,'agent0_X':px}))

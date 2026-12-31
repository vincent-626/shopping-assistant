def box(x,y,w,h,t,*l,c=''):
    n=len(l); cy=y+h/2-(n*18)/2+5
    s=f'<rect class="b {c}" x="{x}" y="{y}" width="{w}" height="{h}" rx="4"/><text class="t {c}" x="{x+w/2}" y="{cy}">{t}</text>'
    for i,q in enumerate(l): s+=f'<text class="s {c}" x="{x+w/2}" y="{cy+18*(i+1)}">{q}</text>'
    return s
def ar(d,c=''): return f'<path class="a {c}" d="{d}" marker-end="url(#{"r" if c else "k"})"/>'
def lb(x,y,t,a='middle'): return f'<text class="l" x="{x}" y="{y}" text-anchor="{a}">{t}</text>'
S=''.join([
'<rect class="band1" x="10" y="10" width="940" height="390"/><rect class="band2" x="10" y="430" width="940" height="380"/>',
'<text class="h" x="30" y="42">Serving: every chat turn</text><text class="h" x="315" y="462">Improvement loop: every change</text>',
box(30,130,130,90,'Shopper','chat window'),
box(260,90,200,170,'Shopping agent','LLM with two tools','asks when vague,','searches, compares,','explains',c='key'),
ar('M160 155H256'),lb(208,147,'message'),ar('M260 200H164'),lb(212,192,'reply'),
'<rect class="g" x="580" y="60" width="350" height="190" rx="4"/><text class="t" style="text-anchor:start" x="596" y="85">Search engine</text>',
box(596,100,120,50,'BM25','keywords'),box(596,180,120,50,'Embeddings','meaning'),box(790,130,125,70,'Reranker','best first'),
ar('M716 125L786 152'),ar('M716 205L786 178'),lb(748,170,'candidates'),
ar('M460 130H576'),lb(518,122,'search()'),ar('M580 185H464'),lb(522,177,'top products'),
box(596,310,319,60,'Product catalogue','title, description, bullets, brand, colour'),
ar('M656 310V254'),lb(666,287,'indexed into','start'),
ar('M360 260V340H592'),lb(478,332,'product_details()'),
ar('M95 220V486'),lb(105,320,'clicks, carts, ratings','start'),
ar('M300 260V415H180V486'),lb(310,385,'queries, tool calls, replies','start'),
box(30,490,190,80,'Trace log','what happened, turn by turn'),
box(290,490,170,80,'Label failures','human + LLM judge'),
box(540,490,170,80,'Make a change','reranker, prompt, tool'),
box(770,490,160,80,'A/B test','live shoppers'),
ar('M220 530H286'),lb(252,522,'failures'),ar('M460 530H536'),lb(498,522,'patterns'),
ar('M375 570V676'),lb(385,630,'new cases','start'),
box(30,680,190,90,'ESCI dataset','train part tunes reranker,','held-out part is for tests'),
box(290,680,170,90,'Test sets','ESCI queries +','real failed chats'),
ar('M220 725H286'),lb(252,717,'held out'),ar('M460 725H536'),lb(498,717,'run on'),
'<rect class="b key" x="540" y="650" width="390" height="140" rx="4"/><text class="t key" x="735" y="674">Offline evaluation gate</text>',
box(553,688,176,90,'Search suite','recall for retrieval,','NDCG for reranker'),
box(741,688,176,90,'Conversation suite','simulated shoppers,','LLM judge'),
ar('M590 570V646'),lb(582,615,'test it','end'),ar('M660 650V574'),lb(668,615,'regression','start'),
ar('M850 650V574','r'),lb(860,615,'pass','start'),ar('M850 490V404','r'),lb(840,480,'ship the winner','end'),
])
open('index.html','w').write('''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Shopping assistant architecture</title>
<meta name="claude:search" content="High-level architecture diagram of an e-commerce shopping assistant: a chat agent calling a hybrid search engine, with an offline and online evaluation loop underneath. Read the system design diagram, follow one example request, and see the build order and data gaps. White page with slate and red accents.">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Source+Serif+4:wght@600&display=swap">
<style>
:root{color-scheme:light dark;--bg:light-dark(#fff,#10191e);--ink:light-dark(#121212,#eef3f5);--panel:light-dark(#e3ecf0,#1b2a32);--slate:light-dark(#2e6f8e,#7fb9d3);--key:light-dark(#22566f,#2e6f8e);--red:light-dark(#d50f08,#ff6a5f)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
main{max-width:1240px;margin:auto;padding:0 20px 56px}
header:before{content:"";display:block;width:56px;height:14px;background:#e3120b;margin-bottom:22px}
h1,h2{font-family:"Source Serif 4",Georgia,serif;font-weight:600;line-height:1.08;margin:0}
h1{font-size:clamp(32px,4.4vw,46px)}h2{font-size:26px;margin-bottom:12px}
p{max-width:70ch;margin:12px 0}figure{margin:24px 0 40px}.scroll{overflow-x:auto}
svg{display:block;width:100%;min-width:680px;height:auto;font-family:Inter,system-ui,sans-serif}
figcaption{margin-top:10px;font-size:14px;max-width:80ch}
.band1{fill:var(--panel)}.band2{fill:none;stroke:var(--slate);stroke-width:1.5}
.b{fill:var(--bg);stroke:var(--ink);stroke-width:1.2}.b.key{fill:var(--key);stroke:none}
.g{fill:none;stroke:var(--slate);stroke-width:1.5;stroke-dasharray:5 4}
text{fill:var(--ink)}.t{font-size:15px;font-weight:600;text-anchor:middle}.s{font-size:13px;text-anchor:middle}text.key{fill:#fff}
.l{font-size:13px;fill:var(--slate)}.h{font:600 20px "Source Serif 4",Georgia,serif}
.a{fill:none;stroke:var(--ink);stroke-width:1.5}.a.r{stroke:var(--red);stroke-width:2.5}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:36px;border-top:1px solid;padding-top:24px}
ol,ul{margin:0;padding-left:20px}li{margin-bottom:10px}
</style></head><body><main><header><h1>Shopping assistant architecture</h1>
<p>An agent talks to the shopper and calls a search engine to find products. Everything it does is logged, and those logs feed the tests that each new version must pass.</p></header>
<figure><div class="scroll" tabindex="0" role="region" aria-label="Architecture diagram"><svg viewBox="0 0 960 820" role="img" aria-label="The shopper chats with an agent, which calls a hybrid search engine and a product catalogue. Traces from each chat feed failure labelling, changes, offline evaluation and an A/B test, which ships winners back to serving."><defs><marker id="k" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L8 4L0 8Z" style="fill:var(--ink)"/></marker><marker id="r" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="11" markerHeight="11" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L8 4L0 8Z" style="fill:var(--red)"/></marker></defs>'''+S+'''</svg></div>
<figcaption>The red path is the only way a change reaches all shoppers: pass offline, then win the A/B test.</figcaption></figure>
<div class="cols">
<section><h2>One request, end to end</h2><ol><li>The shopper types “running shoes for flat feet, in blue”.</li><li>The agent calls search() with that query and a colour filter.</li><li>BM25 and embeddings each return candidates. The reranker orders the merged list.</li><li>The agent checks details on the top few, then replies with a short comparison.</li><li>The whole turn goes to the trace log. If the shopper rephrases or leaves, it becomes a candidate for review.</li></ol></section>
<section><h2>Build order</h2><ol><li>Index the catalogue with BM25 and score it. This is the baseline.</li><li>Add embeddings, then the reranker. Keep each only if its metric improves.</li><li>Wrap search in the agent with its two tools.</li><li>Add simulated shoppers, and check the LLM judge against chats you labelled by hand.</li><li>Put it in front of real users, then turn on log review and A/B tests.</li></ol></section>
<section><h2>What the data can’t do yet</h2><ul><li>ESCI has no prices, stock or images. “Something cheaper” needs another data source.</li><li>It has no conversations, so the first conversation tests are synthetic.</li><li>A/B tests need real traffic. Until then, the offline gate and your own review decide what ships.</li></ul></section>
</div></main></body></html>''')

/* Showcase UI only: uses the same capture session and server-returned votes. */
(()=>{
'use strict';
const el=id=>document.getElementById(id), names=['RF','SVM','kNN'];
const labels={mrt:'捷運',bus:'公車',car:'汽車／計程車'};
let mode='showcase',onChange=null,live=null,final=null,phase='idle',lastKind=null,lock=null,lockPending=false,lockEpoch=0,completedLocal=0,lastTimelineData=null,lastTimelineModel=null;
const visible=()=>mode==='showcase'&&!el('live').hidden;
const text=(id,v)=>{const n=el(id);if(n.textContent!==v)n.textContent=v;};
const primary=()=>el('liveModel').value==='all'?'RF':el('liveModel').value;
const pct=m=>Number.isFinite(m?.vote_ratios?.[m.prediction])?(100*m.vote_ratios[m.prediction]).toFixed(1)+'%':'—';
const normalize=v=>String(v??'').toLowerCase();
const kind=m=>Object.hasOwn(labels,normalize(m?.prediction))?normalize(m.prediction):'unknown';
function clock(sec){const t=Math.max(0,Math.floor(sec||0));return `${String(Math.floor(t/60)).padStart(2,'0')}:${String(t%60).padStart(2,'0')}`;}
function render(){if(!visible())return;const d=final??live,q=d?.quality,models=d?.models||{},m=models[primary()],k=kind(m),isFinal=!!final;
  text('showcasePhase',`${isFinal?'最終累積辨識':phase==='finalizing'?'完整分析中 · 暫時結果':phase==='stopped'?'已停止 · 暫時結果':phase==='idle'?'等待錄製':'累積辨識'} · ${primary()}`);
  text('showcaseLabel',labels[k]||(isFinal?'無有效結果':'等待辨識'));text('showcaseTie',m?.tie?'平票，採近期類別':q?.total_windows&&!q.latest_window_valid?'最新視窗無效 · 歷史結果':'');text('showcaseRatio',pct(m));el('showcaseFill').style.width=pct(m)==='—'?'0%':pct(m);el('showcaseHero').dataset.kind=k;
  if(lastKind!==k){lastKind=k;const art=el('showcaseArt');if(k!=='unknown'&&typeof transportScene==='function')art.replaceChildren(transportScene(k,true));else{const empty=document.createElement('div');empty.className='showcase-empty-art';empty.textContent='◈';art.replaceChildren(empty);}}
  const total=q?.total_windows||0,valid=q?.valid_windows||0,invalid=total-valid;
  const awaiting=phase==='running'||phase==='finalizing'?Math.max(0,completedLocal-total):0;
  text('showcaseValid',total?`${(100*valid/total).toFixed(1)}%`:'—');
  text('showcaseCounts',q?`${valid} / ${total} 已分析`:'等待資料');
  text('showcaseQualityDetail',`無效 ${invalid} · 待分析 ${awaiting}`);
  const host=el('showcaseTimeline');
  if(d!==lastTimelineData||primary()!==lastTimelineModel||!host.childElementCount){
    if(total){const strip=predictionStrip(host,primary(),m||{windows:[]},q);if(host.firstElementChild!==strip)host.replaceChildren(strip);}
    else{host.replaceChildren();const empty=document.createElement('div');empty.className='showcase-timeline-empty';empty.textContent='等待完整2秒視窗';host.append(empty);}
    lastTimelineData=d;lastTimelineModel=primary();
  }
  text('showcaseHistoryRange',total?`共 ${total} 格 · 每秒一格`:'每1秒一格');
  for(const name of names){const c=el('showcaseModels').querySelector(`[data-model="${name}"]`),r=models[name];c.dataset.kind=kind(r);c.querySelector('b').textContent=labels[kind(r)]||'—';c.querySelector('small').textContent=pct(r);}
  const votes=names.map(n=>kind(models[n])).filter(k=>k!=='unknown');text('showcaseAgreement',votes.length===3?`${Math.max(...votes.map(v=>votes.filter(x=>x===v).length))}/3 模型一致`:isFinal?'無有效結果':'等待結果');
}
async function wake(active){if(!active){lockEpoch++;if(lock){const old=lock;lock=null;try{await old.release()}catch(_){}}return;}if(lock||lockPending||!navigator.wakeLock||document.hidden)return;const token=lockEpoch;lockPending=true;try{const w=await navigator.wakeLock.request('screen');if(token!==lockEpoch||!visible()||phase!=='running'||document.hidden){await w.release();return;}lock=w;w.addEventListener('release',()=>{if(lock===w)lock=null;});}catch(_){}finally{lockPending=false;}}
function sync(state){phase=state.phase;completedLocal=state.completed||0;const rec=el('showcaseClock').parentElement;rec.dataset.recording=String(phase==='running');text('showcaseState',({running:'REC',idle:'待機',finalizing:'分析中',stopped:'已停止'})[phase]||'待機');text('showcaseClock',clock(state.duration));text('showcaseHz',state.hasSamples?`${state.accHz.toFixed(1)} / ${state.gyroHz.toFixed(1)}`:'—');
  for(const [a,b] of [['showcaseStart','liveStart'],['showcaseStop','liveStop'],['showcaseExport','liveExport'],['showcaseSensor','liveSensorPreference']])el(a).disabled=el(b).disabled;
  el('showcaseModel').value=el('liveModel').value;el('showcaseSensor').value=el('liveSensorPreference').value;
  const status=el('livePredictionStatus').textContent, message=el('liveMessage').textContent;
  const compactStatus=status.replace('初步／累積辨識已更新','已更新').replace('｜下一視窗等待資料','').replace('最近已完成視窗無效','最新視窗無效');
  // Keep errors and stale-result warnings visible; do not relabel prior live results as final.
  text('showcaseStatus',phase==='idle'?(message.startsWith('請以 HTTPS')?'請使用 HTTPS，允許動作感測器權限。':message):phase==='finalizing'?'完整行程分析中…':phase==='stopped'?(final?compactStatus:`${compactStatus}｜${message}`):compactStatus);
  el('showcaseDisclosure').hidden=phase!=='idle';render();if(visible()&&phase==='running')wake(true);else if(lock||lockPending)wake(false);
}
function setMode(next){mode=next;el('liveShowcase').hidden=mode!=='showcase';el('liveAnalysis').hidden=mode!=='analysis';el('showcaseTab').setAttribute('aria-pressed',String(mode==='showcase'));el('analysisTab').setAttribute('aria-pressed',String(mode==='analysis'));page();window.scrollTo(0,0);onChange?.();}
function page(){document.body.classList.toggle('showcase-page',visible());if(!visible())wake(false);else{render();if(phase==='running')wake(true);}}
function init(){el('showcaseTab').addEventListener('click',()=>setMode('showcase'));el('analysisTab').addEventListener('click',()=>setMode('analysis'));for(const [a,b] of [['showcaseStart','liveStart'],['showcaseStop','liveStop'],['showcaseExport','liveExport'],['showcaseClear','liveClear']])el(a).addEventListener('click',()=>el(b).click());for(const [a,b] of [['showcaseModel','liveModel'],['showcaseSensor','liveSensorPreference']])el(a).addEventListener('change',()=>{el(b).value=el(a).value;el(b).dispatchEvent(new Event('change'));});window.addEventListener('hashchange',page);document.addEventListener('visibilitychange',()=>{if(document.hidden)wake(false);});page();}
window.LiveShowcase={visible,analysisVisible:()=>mode==='analysis'&&!el('live').hidden,bind:fn=>{onChange=fn;},sync,publish:(d,type)=>{if(type==='trip')final=d;else live=d;render();},reset:()=>{live=final=null;lastKind=null;lastTimelineData=null;lastTimelineModel=null;completedLocal=0;resetPredictionTimeline(el('showcaseTimeline'));el('showcaseTimeline').replaceChildren();render();},refresh:render};init();
})();

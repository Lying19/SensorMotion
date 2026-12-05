# Optional offline Chromium test: pip install playwright; playwright install chromium
# Run python tests/showcase_browser_mock.py (simulated sensors/API, not real phone).
from playwright.sync_api import sync_playwright
from pathlib import Path
import re, os
ROOT=Path(__file__).resolve().parents[1]/'frontend'
html=(ROOT/'index.html').read_text();html=re.sub(r'<script\b[^>]*>.*?</script>','',html,flags=re.S);html=re.sub(r'<link\b[^>]*>','',html)
css='\n'.join((ROOT/'css'/x).read_text() for x in ['style.css','showcase.css'])
html=html.replace('</head>','<style>'+css+'</style></head>')
setup=r'''
location.hash='live';Object.defineProperty(window,'isSecureContext',{value:true});window.__sensorCount=0;window.__plotCalls=0;window.__requests=[];window.Plotly={react(){window.__plotCalls++;return Promise.resolve()},purge(){}};
class FakeSensor extends EventTarget{constructor(opts){super();this.opts=opts;}start(){window.__sensorCount++;this.timer=setInterval(()=>{this.timestamp=performance.now();this.x=.2;this.y=.1;this.z=.3;this.dispatchEvent(new Event('reading'))},16);}stop(){window.__sensorCount--;clearInterval(this.timer)}};window.LinearAccelerationSensor=FakeSensor;window.Gyroscope=FakeSensor;window.GravitySensor=FakeSensor;
window.fetch=async function(url,o){const p=JSON.parse(o.body);window.__requests.push(p);const ack=Object.fromEntries(['acc','gyro','gravity'].map(k=>[k,p.base[k]+p[k].length]));const n=Math.max(1,Math.floor(ack.acc/60)-1), valid=Array.from({length:n},(_,i)=>i).filter(i=>i!==1);const models={};for(const [j,name] of ['RF','SVM','kNN'].entries()){const k=(p.mode==='trip'?['car','car','bus']:['bus','MRT','bus'])[j], ws=valid.map(i=>({window_index:i,prediction:k,start_offset_sec:i}));models[name]={prediction:k,label:{bus:'公車',MRT:'捷運',car:'汽車／計程車'}[k],vote_counts:Object.fromEntries(['MRT','bus','car'].map(c=>[c,c===k?ws.length:0])),vote_ratios:Object.fromEntries(['MRT','bus','car'].map(c=>[c,c===k?1:0])),tie:false,windows:ws};}const q={total_windows:n,valid_windows:valid.length,valid_pct:Math.round(1000*valid.length/n)/10,latest_window_valid:valid.includes(n-1),recording_duration_seconds:n+2,analysis_duration_seconds:n+2,gap_windows:n-valid.length,nonfinite_windows:0,insufficient_windows:0,gravity_valid_windows:valid.length};return {ok:true,status:200,json:async()=>({ack,status:'ok',quality:q,models,motion:null})}};
'''
html=html.replace('</body>','<script>'+setup+'</script>'+''.join('<script>'+ (ROOT/'js'/n).read_text()+'</script>' for n in ['app.js','showcase.js','live.js'])+'</body>')
with sync_playwright() as p:
 b=p.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH') or ('/usr/bin/chromium' if Path('/usr/bin/chromium').exists() else None),headless=True,args=['--no-sandbox'])
 for width,height in [(390,844),(360,640),(320,568),(1280,800)]:
  pg=b.new_page(viewport={'width':width,'height':height},device_scale_factor=1);errors=[];pg.on('pageerror',lambda e:errors.append(str(e)))
  pg.set_content(html);pg.wait_for_selector('#showcaseStart');assert pg.locator('#liveAnalysis').is_hidden();assert pg.locator('#liveModel').input_value()=='RF';assert pg.locator('#showcaseStart').is_enabled()
  print(width,height,'idle',pg.evaluate('({h:document.documentElement.scrollHeight,w:document.documentElement.scrollWidth,buttons:document.querySelector(".showcase-actions").getBoundingClientRect().bottom})'),flush=True)
  pg.click('#showcaseStart');pg.wait_for_function("document.querySelector('#showcaseLabel').textContent==='公車'",timeout=9000)
  assert pg.evaluate('window.__plotCalls')==0
  pg.wait_for_timeout(1200);requests=pg.evaluate('window.__requests');assert len(requests)>=2;assert all(x['model']=='all' for x in requests)
  assert pg.locator('#showcaseModels [data-model=SVM] b').inner_text()=='捷運';assert pg.locator('#showcaseTimeline .timeline-cell').count()==int(pg.locator('#showcaseCounts').inner_text().split('/')[1].split()[0]);assert pg.locator('#showcaseTimeline [data-kind=unknown]').count()>0;assert pg.locator('#showcaseAgreement').inner_text()=='2/3 模型一致'
  pg.evaluate('window.scrollTo(0,0)'); assert pg.evaluate('document.documentElement.scrollHeight<=innerHeight && document.documentElement.scrollWidth<=innerWidth');
  if os.environ.get('SHOWCASE_SCREENSHOTS'): pg.screenshot(path=str(Path(os.environ['SHOWCASE_SCREENSHOTS'])/f'showcase_{width}_{height}.png'))
  print(width,height,'live',pg.evaluate('({h:document.documentElement.scrollHeight,w:document.documentElement.scrollWidth,buttons:document.querySelector(".showcase-actions").getBoundingClientRect().bottom})'),flush=True)
  pg.click('#analysisTab');assert pg.locator('#liveAnalysis').is_visible();assert '公車' in pg.locator('#livePredictionRows').inner_text();assert pg.evaluate('window.__sensorCount')==3;assert pg.evaluate('window.__plotCalls')>0
  pg.select_option('#liveModel','SVM');assert '捷運' in pg.locator('#livePredictionRows').inner_text();pg.click('#showcaseTab');assert pg.locator('#showcaseLabel').inner_text()=='捷運';assert pg.locator('#showcaseModel').input_value()=='SVM';assert pg.evaluate('window.__sensorCount')==3
  assert pg.locator('#showcaseTimeline [data-kind=mrt]').count()>0;assert pg.locator('#showcaseArt .transport-scene-mrt').count()==1;assert pg.locator('#showcaseRatio').inner_text()=='100.0%';pg.click('#showcaseStop');pg.wait_for_function("document.querySelector('#showcasePhase').textContent.includes('最終累積辨識')");assert pg.evaluate('window.__sensorCount')==0;assert pg.locator('#showcaseLabel').inner_text()=='汽車／計程車';assert pg.locator('#showcaseExport').is_enabled();requests=pg.evaluate('window.__requests');assert requests[-1]['mode']=='trip';assert len({x['session'] for x in requests})==1; pg.evaluate('window.scrollTo(0,0)'); print('final',width,height,pg.evaluate('document.documentElement.scrollHeight'),flush=True);assert pg.evaluate('document.documentElement.scrollHeight<=innerHeight && document.documentElement.scrollWidth<=innerWidth');
  if os.environ.get('SHOWCASE_SCREENSHOTS'): pg.screenshot(path=str(Path(os.environ['SHOWCASE_SCREENSHOTS'])/f'showcase_final_{width}_{height}.png'))
  pg.click('#analysisTab');assert pg.locator('#liveFinalRows .prediction-card').count()==3;pg.click('#showcaseTab');assert pg.locator('#showcasePhase').inner_text().startswith('最終');pg.click('#showcaseClear');assert pg.locator('#showcaseLabel').inner_text()=='等待辨識';assert not pg.locator('#showcaseExport').is_enabled();assert not errors,errors;pg.close();print('PASS',width,height,flush=True)
 b.close()

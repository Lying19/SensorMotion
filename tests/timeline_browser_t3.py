"""Standalone Chromium regression; simulated API results, no actual phone required."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import re, os
root=Path(__file__).resolve().parents[1]/'frontend'
html=re.sub(r'<script\b[^>]*>.*?</script>|<link\b[^>]*>','',(root/'index.html').read_text(),flags=re.S)
html=html.replace('</head>','<style>'+''.join((root/'css'/f).read_text() for f in ['style.css','showcase.css'])+'</style></head>')
html=html.replace('</body>',"<script>location.hash='live';</script>"+''.join('<script>'+(root/'js'/f).read_text()+'</script>' for f in ['app.js','showcase.js','live.js'])+'</body>')
fixture="""n=>{const models={};for(const name of ['RF','SVM','kNN']){const k=name==='SVM'?'MRT':'bus';models[name]={prediction:k,label:k==='MRT'?'捷運':'公車',vote_counts:{[k]:n},vote_ratios:{[k]:1},windows:Array.from({length:n},(_,i)=>({window_index:i,prediction:i%3===0?'MRT':k}))};}return {status:'ok',quality:{total_windows:n,valid_windows:n,valid_pct:100,latest_window_valid:true},models};}"""
with sync_playwright() as p:
 b=p.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH') or ('/usr/bin/chromium' if Path('/usr/bin/chromium').exists() else None),args=['--no-sandbox'])
 for width,height in [(320,568),(360,640),(390,844),(1280,800)]:
  page=b.new_page(viewport={'width':width,'height':height});errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.set_content(html);page.wait_for_selector('#showcaseStart');page.evaluate('window.fixture='+fixture)
  assert page.locator('.showcase-version').count()==0
  assert 'v0.9.2-T3' not in page.locator('#liveShowcase').inner_text()
  assert '每1秒更新' in page.locator('.showcase-history b').inner_text()
  strip=page.locator('#showcaseTimeline .timeline-strip');cells=page.locator('#showcaseTimeline .timeline-cell')
  page.evaluate("LiveShowcase.publish(fixture(19),'live')");page.wait_for_timeout(50)
  assert page.locator('#showcaseHistoryRange').inner_text()=='共 19 格 · 每秒一格'
  assert cells.count()==19 and cells.first.get_attribute('data-tick')=='0s' and cells.first.get_attribute('data-kind')=='mrt'
  assert page.locator('#showcaseTimeline [data-kind=unknown]').count()==0
  assert page.locator('#showcaseModels [data-model=SVM] b').inner_text()=='捷運'
  assert strip.evaluate('(e)=>e.scrollLeft')==0
  page.evaluate("LiveShowcase.publish(fixture(20),'live')");assert cells.count()==20
  page.evaluate("LiveShowcase.publish(fixture(100),'live')");page.wait_for_timeout(50)
  assert cells.count()==100 and strip.evaluate('(e)=>e.scrollLeft')==0
  strip.evaluate('(e)=>e.scrollLeft=100');page.evaluate("LiveShowcase.publish(fixture(101),'live')");page.wait_for_timeout(50)
  assert strip.evaluate('(e)=>e.scrollLeft')==100
  page.evaluate("renderModelCards(document.querySelector('#livePredictionRows'),fixture(101))")
  assert page.locator('#livePredictionRows .timeline-strip').first.locator('.timeline-cell').evaluate_all('(es)=>es.map(e=>e.dataset.kind)')==cells.evaluate_all('(es)=>es.map(e=>e.dataset.kind)')
  assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
  assert not errors,errors
  print('PASS',width,height);page.close()
 b.close()

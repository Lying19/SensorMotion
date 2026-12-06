const $=id=>document.getElementById(id);
let datasets={},currentPage='home',maps={}, latestInference=null;
let sensorRenderGeneration=0;
const SENSOR_ORDER=['Accelerometer','Gyroscope','Gravity','Location','TotalAcceleration','Orientation','AccelerometerUncalibrated','GyroscopeUncalibrated','Battery','Annotation','Metadata'];
const SENSOR_INFO={Gravity:['重力感測器','手機重力向量，可輔助判讀手機方向。'],TotalAcceleration:['總加速度','包含重力影響的加速度；與線性加速度不可直接混用。'],Battery:['電池狀態','觀察電量、充電狀態與蒐集期間耗電。'],Accelerometer:['線性加速度','三軸加速度及 Magnitude，觀察振動、加減速。'],AccelerometerUncalibrated:['未校正加速度','未校正訊號可能含偏移或重力，請核對 Sensor Logger 平台與單位。'],Gyroscope:['陀螺儀','三軸旋轉角速度，可觀察轉彎及姿態變化。'],GyroscopeUncalibrated:['未校正陀螺儀','原始角速度訊號可能存在偏移。'],Orientation:['方向姿態','Roll、Pitch、Yaw 與四元數；不同欄位不可混為同一單位。'],Location:['GPS 定位','繪製紀錄位置的路線、起終點與速度；GPS 可能缺失或漂移。'],Annotation:['人工註記','顯示錄製時的註記；空檔案屬正常情況。'],Metadata:['錄製資訊','顯示平台、裝置與錄製設定；不顯示裝置識別碼。']};
function navigate(){const name=(location.hash||'#home').slice(1);currentPage=document.getElementById(name)?.hasAttribute('data-view')?name:'home';document.querySelectorAll('[data-view]').forEach(e=>e.hidden=e.id!==currentPage);document.querySelectorAll('[data-page]').forEach(a=>{a.classList.toggle('active',a.dataset.page===currentPage);if(a.dataset.page===currentPage)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')});$('mainNav').classList.remove('open');$('menuToggle').setAttribute('aria-expanded','false');window.scrollTo(0,0);requestAnimationFrame(()=>{if(currentPage==='sensors'&&Object.keys(datasets).length)renderSensors();if(currentPage==='predictions')renderTimeline();});}
window.addEventListener('hashchange',navigate);$('menuToggle').addEventListener('click',()=>{const open=$('mainNav').classList.toggle('open');$('menuToggle').setAttribute('aria-expanded',String(open))});
const fileInput=$('fileInput'),uploadButton=$('uploadButton'),dropzone=$('dropzone');
function setMessage(s,error=false){$('message').textContent=s;$('message').className=error?'error':s?'success':''}
let trips=[];
function setFiles(files){if(!files.length)return;const dt=new DataTransfer();for(const file of files){if(!/\.(zip|csv|json)$/i.test(file.name)){setMessage('只支援 ZIP、CSV、JSON。',true);return;}dt.items.add(file)}fileInput.files=dt.files;$('fileName').textContent=[...files].map(f=>f.name).join('、');uploadButton.disabled=false;setMessage('')}
fileInput.addEventListener('change',()=>setFiles([...fileInput.files]));['dragenter','dragover'].forEach(t=>dropzone.addEventListener(t,e=>{e.preventDefault();dropzone.classList.add('dragging')}));['dragleave','drop'].forEach(t=>dropzone.addEventListener(t,e=>{e.preventDefault();dropzone.classList.remove('dragging')}));dropzone.addEventListener('drop',e=>setFiles([...e.dataTransfer.files]));
const LABELS={mrt:'捷運',bus:'公車',car:'汽車／計程車'};
function selectTrip(){const data=trips[Number($('tripSelect').value)];if(!data)return;datasets=data.datasets||{};latestInference=data.inference||null;resetPredictionTimeline($('predictionRows'));$('tripLabel').textContent=data.name;renderPredictionRows();renderTimeline();$('sensorSelect').replaceChildren();for(const sensor of SENSOR_ORDER){const opt=document.createElement('option');opt.value=sensor;opt.textContent=sensor+(datasets[sensor]?'':'（未提供）');$('sensorSelect').appendChild(opt)}$('sensorSelect').value=data.sensors?.find(s=>s==='Accelerometer')||data.sensors?.[0]||'Accelerometer';$('results').hidden=!!data.error;$('sensorEmpty').hidden=!data.error;$('uploadSummaryText').textContent=data.error||`成功讀取 ${data.sensors.length} 種資料：${data.sensors.join('、')}。原始行程總時長：${formatDuration(recordingDuration())}。${Object.keys(data.skipped||{}).length?'略過：'+Object.keys(data.skipped).join('、'):''}`;renderCheckboxes();}
$('tripSelect').addEventListener('change',selectTrip);
uploadButton.addEventListener('click',async()=>{if(!fileInput.files.length)return;uploadButton.disabled=true;uploadButton.textContent='分析中…';setMessage('正在解析檔案…');try{const form=new FormData();for(const file of fileInput.files)form.append('file',file);const res=await fetch('/api/upload',{method:'POST',body:form});const data=await res.json();if(!res.ok)throw new Error(data.error||'上傳失敗');trips=data.trips;$('tripSelect').replaceChildren();trips.forEach((t,i)=>{const opt=document.createElement('option');opt.value=i;opt.textContent=t.name+(t.error?'（讀取失敗）':'');$('tripSelect').append(opt)});$('uploadSummary').hidden=false;selectTrip();const ok=trips.filter(t=>!t.error).length;const failed=trips.length-ok;setMessage(`成功讀取 ${ok} 趟行程。${failed?` ${failed} 趟讀取失敗。`:''}`,ok===0)}catch(e){setMessage(e.message,true)}finally{uploadButton.disabled=false;uploadButton.textContent='讀取資料'}});
$('goSensors').addEventListener('click',()=>location.hash='#sensors');$('sensorSelect').addEventListener('change',renderSensors);$('timeRange').addEventListener('change',renderSensors);$('sensorMode').addEventListener('change',()=>{$('singleSensorWrap').hidden=$('sensorMode').value==='multi';$('sensorCheckboxes').hidden=$('sensorMode').value!=='multi';renderSensors()});
function renderCheckboxes(){const box=$('sensorCheckboxes');box.replaceChildren();for(const sensor of SENSOR_ORDER){const label=document.createElement('label');label.className='sensor-option';const c=document.createElement('input');c.type='checkbox';c.value=sensor;c.checked=!!datasets[sensor]&&['Accelerometer','Gyroscope','Location'].includes(sensor);c.disabled=!datasets[sensor];c.addEventListener('change',renderSensors);label.append(c,document.createTextNode(' '+sensor+(datasets[sensor]?'':'（未提供）')));box.append(label)}}
function plot(target,traces,layout){const el=typeof target==='string'?$(target):target;if(typeof Plotly==='undefined'){el.textContent='圖表元件尚未載入，請確認網路可連線至 Plotly CDN。';return;}return Plotly.newPlot(el,traces,{margin:{l:65,r:14,t:25,b:58},paper_bgcolor:'#fff',plot_bgcolor:'#fff',font:{family:'Arial, Microsoft JhengHei',color:'#6e7c95',size:12},xaxis:{title:'相對時間（秒）',gridcolor:'#edf0f6'},yaxis:{gridcolor:'#edf0f6'},legend:{orientation:'h',y:1.17},...layout},{responsive:true,displaylogo:false});}
function unitFor(s,field){if(s==='Battery')return field==='batteryLevel'?'比例（0–1）':'依原始欄位';if(s==='Orientation')return field.startsWith('q')?'四元數（無單位）':'弧度（請核對裝置）';if(['Accelerometer','TotalAcceleration','Gravity','AccelerometerUncalibrated'].includes(s))return 'm/s²（依平台設定）';if(s.startsWith('Gyroscope'))return 'rad/s';return ''}
function escapeHtml(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function renderSensors(){const generation=++sensorRenderGeneration;const multi=$('sensorMode').value==='multi';const names=multi?[...$('sensorCheckboxes').querySelectorAll('input:checked')].map(c=>c.value):[$('sensorSelect').value];const host=$('sensorPanels');host.classList.toggle('multi-layout',multi);host.classList.toggle('single-layout',!multi);for(const oldChart of host.querySelectorAll('.js-plotly-plot')){if(typeof Plotly!=='undefined')Plotly.purge(oldChart)}for(const oldMap of Object.values(maps)){try{oldMap.remove()}catch(e){console.warn('Leaflet cleanup:',e)}}maps={};host.replaceChildren();if(!names.length){host.innerHTML='<div class="panel pad">請至少選擇一種感測器。</div>';return;}for(const s of names){const d=datasets[s],panel=document.createElement('article');panel.className='panel pad sensor-detail';panel.dataset.sensor=s;host.append(panel);const [zh,desc]=SENSOR_INFO[s];const head=document.createElement('div');head.innerHTML=`<h2>${escapeHtml(s)} <span class="sensor-zh">${escapeHtml(zh)}</span></h2><p>${escapeHtml(desc)}</p>`;panel.append(head);if(!d){panel.insertAdjacentHTML('beforeend','<p class="notice">這次上傳沒有此感測器資料。</p>');continue;}const metrics=document.createElement('div');metrics.className='mini-metrics';metrics.textContent=`資料筆數：${d.count.toLocaleString()}　｜　紀錄時間：${d.duration_seconds===null?'—':d.duration_seconds+' 秒'}　｜　估計取樣率：${d.estimated_hz===null?'—':d.estimated_hz+' Hz'}`;panel.append(metrics);if(d.kind==='metadata'){const table=document.createElement('table');for(const [k,v] of Object.entries(d.metadata)){const row=table.insertRow();row.insertCell().textContent=k;row.insertCell().textContent=v}panel.append(table);continue;}if(d.kind==='empty'){panel.insertAdjacentHTML('beforeend','<p class="note">此感測器檔案為空，沒有事件或數值可顯示。</p>');continue;}const limit=$('timeRange').value;const within=t=>limit==='all'||t<=Number(limit);if(d.kind==='events'){const events=d.events.filter(e=>within(e.t));const table=document.createElement('table');table.innerHTML='<thead><tr><th>相對時間（秒）</th><th>內容</th></tr></thead>';const body=table.createTBody();for(const e of events.slice(0,100)){const row=body.insertRow();row.insertCell().textContent=e.t;row.insertCell().textContent=e.value}panel.append(table);if(events.length>100)panel.insertAdjacentHTML('beforeend','<p class="note">僅列出前 100 筆事件。</p>');continue;}if(d.kind==='location'){const points=d.points.filter(p=>within(p.t));const mapDiv=document.createElement('div');mapDiv.className='route-map';panel.append(mapDiv);const caption=document.createElement('p');caption.className='note';caption.textContent=points.length?`有效 GPS 點：${d.valid_location_count}。起點：${points[0].lat}, ${points[0].lon}；終點：${points[points.length-1].lat}, ${points[points.length-1].lon}。GPS 首尾點不一定是實際上下車位置。`:'此時間範圍沒有有效 GPS 位置。';panel.append(caption);if(points.length&&typeof L!=='undefined'){const map=L.map(mapDiv,{scrollWheelZoom:false});maps[s]=map;L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{attribution:'© OpenStreetMap contributors',maxZoom:19}).addTo(map);const coords=points.map(p=>[p.lat,p.lon]);L.polyline(coords,{color:'#526dd2',weight:4}).addTo(map);L.marker(coords[0]).addTo(map).bindPopup('GPS 紀錄起點');L.marker(coords[coords.length-1]).addTo(map).bindPopup('GPS 紀錄終點');if(coords.length===1){map.setView(coords[0],15)}else{map.fitBounds(L.latLngBounds(coords).pad(.15),{maxZoom:16})}requestAnimationFrame(()=>requestAnimationFrame(()=>{if(generation!==sensorRenderGeneration||!mapDiv.isConnected||maps[s]!==map)return;try{map.invalidateSize({pan:false})}catch(e){console.warn('Leaflet resize skipped:',e)}}))}else if(points.length){mapDiv.textContent='地圖元件尚未載入，請確認網路可連線至 Leaflet 與地圖圖磚。'}else{mapDiv.hidden=true;}if(d.series.length){const div=document.createElement('div');div.id=`chart-${s}`;div.className='chart';panel.append(div);const idx=d.time.map((t,i)=>i).filter(i=>within(d.time[i]));queueSensorPlot(div,d.series.map(ser=>({x:idx.map(i=>d.time[i]),y:idx.map(i=>ser.values[i]*3.6),name:'速度（km/h）',mode:'lines'})),{yaxis:{title:'km/h',gridcolor:'#edf0f6'}})}continue;}if(d.kind==='numeric'){const idx=d.time.map((t,i)=>i).filter(i=>within(d.time[i]));const groups=s==='Orientation'?[d.series.filter(a=>['roll','pitch','yaw'].includes(a.name)),d.series.filter(a=>a.name.startsWith('q'))].filter(g=>g.length):s==='Battery'?[d.series.filter(a=>a.name==='batteryLevel'),d.series.filter(a=>a.name!=='batteryLevel')].filter(g=>g.length):[d.series.filter(a=>a.name!=='Magnitude'),d.series.filter(a=>a.name==='Magnitude')].filter(g=>g.length);for(let j=0;j<groups.length;j++){const div=document.createElement('div');div.className='chart';div.id=`chart-${s}-${j}`;panel.append(div);const group=groups[j],unit=unitFor(s,group[0].name);queueSensorPlot(div,group.map(ser=>({x:idx.map(i=>d.time[i]),y:idx.map(i=>ser.values[i]),name:ser.name,mode:'lines'})),{yaxis:{title:unit,gridcolor:'#edf0f6'},hovermode:'x unified'})}if(s==='Battery'&&d.states?.length){const st=document.createElement('p');st.className='note';st.textContent='充電狀態（前幾筆）：'+[...new Set(d.states.map(e=>e.value))].slice(0,5).join('、');panel.append(st)}}}}
function queueSensorPlot(div,traces,layout){
  const generation=sensorRenderGeneration;
  requestAnimationFrame(()=>requestAnimationFrame(()=>{
    if(generation!==sensorRenderGeneration || !div.isConnected)return;
    try{plot(div,traces,layout)}catch(error){div.textContent='圖表繪製失敗：'+error.message;console.error(error)}
  }));
}
navigate();

const RESULT_COLORS={mrt:'#526dd2',bus:'#319b79',car:'#d99042',unknown:'#dce1ea'};
function resultEl(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;}
function formatDuration(seconds){if(seconds==null||!Number.isFinite(Number(seconds)))return "—";const n=Math.max(0,Math.round(Number(seconds))),h=Math.floor(n/3600),m=Math.floor(n%3600/60);return (h?h+"小時":"")+(m||h?m+"分":"")+(n%60)+"秒";}
function recordingDuration(){const values=Object.values(datasets).map(d=>d.duration_seconds).filter(v=>typeof v==="number"&&Number.isFinite(v));return values.length?Math.max(...values):null;}
const predictionTimelines=new WeakMap();
function resetPredictionTimeline(host){predictionTimelines.delete(host);if(host.id==='predictionRows')for(const name of ['RF','SVM','kNN'])delete host.dataset[name];}
function predictionStrip(host,name,m,q){
  let state=predictionTimelines.get(host);if(!state){state=new Map();predictionTimelines.set(host,state);}
  let item=state.get(name);if(!item){item={strip:resultEl('div','timeline-strip'),values:[]};state.set(name,item);}
  const strip=item.strip,old=item.values;
  // Preserve scroll position in both the live showcase and detached research cards.
  if(strip.isConnected&&strip.clientWidth>0)item.offset=strip.scrollLeft;
  const offset=item.offset??0;
  // Start at zero, append left-to-right and preserve manual scroll. Never auto-jump to newest.
  const bins=new Map((m?.windows||[]).map(w=>[w.window_index,String(w.prediction).toLowerCase()])),frag=document.createDocumentFragment();
  if(old.length>q.total_windows){strip.replaceChildren();old.length=0;}
  for(let i=0;i<q.total_windows;i++){const k=bins.get(i)||'unknown';let cell=strip.children[i];if(!cell){cell=resultEl('span','timeline-cell');if(i%5===0)cell.dataset.tick=i+'s';frag.append(cell);}if(old[i]!==k||i>=old.length){cell.dataset.kind=k;cell.style.background=RESULT_COLORS[k]||RESULT_COLORS.unknown;cell.title=`${i}秒起：${LABELS[k]||'無有效視窗'}`;}old[i]=k;}
  strip.append(frag);requestAnimationFrame(()=>{if(strip.isConnected)strip.scrollLeft=offset;});return strip;
}

/* Comparison-only transport scene: static artwork with a one-shot arrival. */
const TRANSPORT_ART={
  mrt:{
    scenery:`<rect width="320" height="126" fill="#eaf0fe"/>
      <path d="M0 76V35Q0 9 28 9H292Q320 9 320 35V76" fill="#d3dff2" stroke="#b4c4e1" stroke-width="2"/>
      <path d="M15 72V39Q15 25 29 25H291Q305 25 305 39V72" fill="#e9effb"/>
      <path d="M32 17H288" stroke="#ffffff" stroke-width="3" stroke-linecap="round"/>
      <path d="M0 73H320" stroke="#afbbd0" stroke-width="3"/>
      <rect y="77" width="320" height="17" fill="#c0cadb"/>
      <path d="M0 79H320" stroke="#edbd55" stroke-width="3" stroke-dasharray="12 5"/>
      <rect y="94" width="320" height="32" fill="#526079"/>
      <path d="M0 109H320" stroke="#b5c0d2" stroke-width="17" stroke-dasharray="5 16"/>
      <path d="M0 101H320M0 117H320" stroke="#e2e8f0" stroke-width="3"/>
      <rect x="244" y="31" width="48" height="17" rx="4" fill="#526dd2"/>
      <text x="268" y="43" fill="#fff" font-size="10" font-weight="700" text-anchor="middle">MRT</text>`,
    body:`<g transform="translate(41 40)">
      <ellipse cx="119" cy="64" rx="115" ry="4" fill="#26324a" opacity=".19"/>
      <path d="M5 6H103V55H5Q0 55 0 49V13Q0 6 5 6Z" fill="#f8fafc" stroke="#697994" stroke-width="1.5"/>
      <rect x="103" y="10" width="7" height="43" rx="1" fill="#74839a"/>
      <path d="M110 6H201Q218 6 229 23L237 35V49Q237 55 230 55H110Z" fill="#f8fafc" stroke="#697994" stroke-width="1.5"/>
      <path d="M1 40H103M110 40H235" stroke="#526dd2" stroke-width="12"/>
      <path d="M218 12Q227 18 234 35H212V12Z" fill="#293b55"/>
      <path d="M216 15H220L229 31H216Z" fill="#a8cee7"/>
      <g fill="#466680" stroke="#d7e4ed" stroke-width="1.4">
      <rect x="8" y="13" width="21" height="18" rx="2"/><rect x="34" y="13" width="17" height="18" rx="2"/>
      <rect x="57" y="13" width="17" height="18" rx="2"/><rect x="79" y="13" width="16" height="18" rx="2"/>
      <rect x="117" y="13" width="18" height="18" rx="2"/><rect x="140" y="13" width="18" height="18" rx="2"/>
      <rect x="163" y="13" width="18" height="18" rx="2"/><rect x="186" y="13" width="20" height="18" rx="2"/>
      </g><path d="M31 10V53M54 10V53M137 10V53M160 10V53" stroke="#8393a7" stroke-width="1.2"/>
      <rect x="226" y="44" width="8" height="5" rx="2" fill="#ffdf84"/>
      <g fill="#26324a"><circle cx="21" cy="57" r="6"/><circle cx="81" cy="57" r="6"/><circle cx="133" cy="57" r="6"/><circle cx="207" cy="57" r="6"/></g>
      </g>`},
  bus:{
    scenery:`<rect width="320" height="126" fill="#edf8f3"/>
      <g fill="#cce5de"><rect x="7" y="32" width="41" height="46" rx="2"/><rect x="54" y="16" width="41" height="62" rx="2"/><rect x="105" y="39" width="28" height="39" rx="2"/><rect x="203" y="22" width="43" height="56" rx="2"/><rect x="252" y="34" width="32" height="44" rx="2"/></g>
      <g stroke="#f6fcfa" stroke-width="3" stroke-dasharray="6 5"><path d="M14 43H43M14 56H43M62 29H87M62 42H87M62 55H87M211 35H239M211 48H239M259 48H277"/></g>
      <path d="M0 77H320V91H0Z" fill="#cbded6"/><path d="M0 88H320" stroke="#fff" stroke-width="2"/>
      <rect x="293" y="30" width="3" height="47" rx="1" fill="#7d9c93"/>
      <rect x="280" y="27" width="29" height="20" rx="4" fill="#319b79"/><text x="294.5" y="40" fill="#fff" font-size="10" text-anchor="middle" font-weight="700">BUS</text>
      <rect y="91" width="320" height="35" fill="#68758b"/>
      <path d="M0 109H320" stroke="#fff" stroke-width="2" stroke-dasharray="21 14" opacity=".85"/>
      <path d="M0 123H320" stroke="#c2cbd8" stroke-width="2"/>`,
    body:`<g transform="translate(58 25)">
      <ellipse cx="102" cy="73" rx="103" ry="5" fill="#26324a" opacity=".19"/>
      <path d="M4 4Q0 4 0 13V58Q0 65 8 65H194Q204 65 204 55V24Q204 4 188 4Z" fill="#f9fcfb" stroke="#50766c" stroke-width="1.6"/>
      <rect x="1" y="42" width="202" height="15" fill="#319b79"/>
      <path d="M9 12H173V38H9Z" fill="#426a7e"/>
      <g fill="#a8cfda"><rect x="13" y="15" width="26" height="20" rx="2"/><rect x="44" y="15" width="24" height="20" rx="2"/><rect x="73" y="15" width="25" height="20" rx="2"/><rect x="103" y="15" width="26" height="20" rx="2"/><rect x="134" y="15" width="35" height="20" rx="2"/></g>
      <path d="M177 12H188Q198 12 198 27V38H177Z" fill="#304a60"/>
      <path d="M180 15H188Q195 15 195 27V35H180Z" fill="#b4d5e6"/>
      <path d="M71 12V59M100 12V59M132 12V59M171 12V59" stroke="#74968f" stroke-width="1.4"/>
      <rect x="2" y="50" width="6" height="7" rx="2" fill="#e17465"/>
      <rect x="194" y="50" width="8" height="6" rx="2" fill="#ffe5a1"/>
      <g fill="#26324a"><circle cx="35" cy="64" r="12"/><circle cx="169" cy="64" r="12"/></g>
      <g fill="#b8c4cd"><circle cx="35" cy="64" r="5"/><circle cx="169" cy="64" r="5"/></g></g>`},
  car:{
    scenery:`<rect width="320" height="126" fill="#fff5e9"/>
      <path d="M0 69L42 43 82 69 125 35 175 70 224 40 277 69 320 45V84H0Z" fill="#f3ddc1"/>
      <g fill="#e6d5bb"><rect x="20" y="50" width="34" height="28" rx="2"/><rect x="73" y="40" width="38" height="38" rx="2"/><rect x="239" y="33" width="38" height="45" rx="2"/></g>
      <path d="M0 78H320V91H0Z" fill="#d5dbe2"/><path d="M0 80H320" stroke="#f8fafc" stroke-width="3"/>
      <path d="M18 78V35H35M275 78V35H292" fill="none" stroke="#a5aebd" stroke-width="3" stroke-linecap="round"/>
      <rect y="91" width="320" height="35" fill="#68758b"/>
      <path d="M0 109H320" stroke="#fff" stroke-width="2" stroke-dasharray="21 14" opacity=".85"/>
      <path d="M0 123H320" stroke="#c2cbd8" stroke-width="2"/>`,
    body:`<g transform="translate(69 39)">
      <ellipse cx="92" cy="59" rx="92" ry="5" fill="#26324a" opacity=".19"/>
      <path d="M2 36Q2 28 19 24L39 20 57 6Q65 0 77 0H113Q124 0 135 10L151 23 168 26Q181 30 183 40V49Q181 53 173 53H9Q0 53 0 46Z" fill="#d99042" stroke="#9a632b" stroke-width="1.5"/>
      <path d="M46 21 63 8Q68 5 78 5H91V23H46ZM96 5H111Q121 5 131 14L141 23H96Z" fill="#435c75"/>
      <path d="M52 19 65 10Q70 7 79 7H87V19Z" fill="#b4d3e6"/>
      <path d="M99 8H111Q121 8 133 20H99Z" fill="#b4d3e6"/>
      <path d="M94 25V46M43 25L39 44M144 26L147 43" stroke="#ac702e" stroke-width="1.4"/>
      <path d="M99 31H109M54 31H64" stroke="#f9e2c3" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M4 32H17V38H3" fill="#df5c52"/><path d="M168 31Q177 34 180 39H165Z" fill="#fff3c5"/>
      <g fill="#26324a"><circle cx="37" cy="51" r="12"/><circle cx="148" cy="51" r="12"/></g>
      <g fill="#b8c4cd"><circle cx="37" cy="51" r="5"/><circle cx="148" cy="51" r="5"/></g></g>`}
};
function transportScene(kind,arrive){
  const scene=resultEl('div','transport-scene');
  scene.setAttribute('aria-hidden','true');
  const art=TRANSPORT_ART[kind];
  if(!art)return scene;
  scene.classList.add('transport-scene-'+kind);
  scene.innerHTML=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 126" focusable="false">
    ${art.scenery}<g class="transport-vehicle${arrive?' transport-arrive':''}">${art.body}</g></svg>`;
  return scene;
}

function renderModelCards(host,inf){
  const prior=predictionTimelines.get(host);if(prior)for(const item of prior.values()){if(item.strip.isConnected&&item.strip.clientWidth>0)item.offset=item.strip.scrollLeft;}
  host.replaceChildren();
  const q=inf?.quality;
  if(q)host.append(resultEl('div','panel pad prediction-quality',`原始感測器時長 ${formatDuration(q.recording_duration_seconds)}｜共同網格分析時長 ${formatDuration(q.analysis_duration_seconds)}｜有效視窗 ${q.valid_windows}/${q.total_windows}（${q.valid_pct}%）｜間隔異常 ${q.gap_windows}｜無效特徵 ${q.nonfinite_windows}｜不足視窗 ${q.insufficient_windows??0}｜重力有效 ${q.gravity_valid_windows??0}/${q.valid_windows}${q.latest_window_valid?'':'｜最近已完成視窗無效，顯示歷史累積結果'}`));
  if(inf?.status!=='ok'){host.append(resultEl('div','panel pad prediction-quality',inf?.message||'等待有效資料'));return;}
  for(const name of ['RF','SVM','kNN']){
    const m=inf.models[name];if(!m)continue;
    const card=resultEl('article','panel pad prediction-card');host.append(card);
    const tied=Object.keys(m.vote_counts).filter(k=>m.vote_counts[k]===Math.max(...Object.values(m.vote_counts)));
    const label=m.label+(m.tie?'（平票，取近期類別）':'');
    const verdict=resultEl('h3','prediction-result',`累積辨識：${label}`);
    const kind=String(m.prediction||'').toLowerCase(),arrive=host.dataset[name]!==m.prediction;
    let vehicle;
    if(host.id==='predictionRows'&&TRANSPORT_ART[kind]){
      vehicle=transportScene(kind,arrive);
    }else{
      vehicle=resultEl('div','vehicle-icon',({mrt:'🚇',bus:'🚌',car:'🚗'})[kind]||'');
      vehicle.setAttribute('aria-hidden','true');if(arrive)vehicle.classList.add('vehicle-enter');
    }
    host.dataset[name]=m.prediction;card.append(vehicle);
    verdict.style.color=m.tie?'inherit':(RESULT_COLORS[String(m.prediction||'').toLowerCase()]||'inherit');
    const ratio=m.vote_ratios?.[m.prediction];
    const confidence=Number.isFinite(ratio)?`${(ratio*100).toFixed(1)}%`:'—';
    card.append(resultEl('h2','',name+(name==='RF'&&host.id!=='predictionRows'?'（預設）':'')),verdict,resultEl('p','prediction-confidence',`投票一致比例：${confidence}${m.tie?'（平票）':''}`));    for(const [key,p] of Object.entries(m.vote_ratios)){
      const k=key.toLowerCase(),row=resultEl('div','prediction-bar'),track=resultEl('div','prediction-track'),fill=resultEl('div','prediction-fill');fill.style.width=`${p*100}%`;fill.style.background=RESULT_COLORS[k];track.append(fill);row.append(resultEl('span','',LABELS[k]),track,resultEl('span','prediction-percent',`${m.vote_counts[key]}票 ${(p*100).toFixed(1)}%`));card.append(row);
    }
    card.append(resultEl('h3','','2秒視窗時間軸（每1秒起始）'));
    card.append(predictionStrip(host,name,m,q));card.append(resultEl('p','note','每1秒一格 · 左右滑動查看完整歷程 · 灰色＝無有效視窗；刻度從共同網格開始。'));
    const legend=resultEl('div','prediction-legend');for(const k of ['mrt','bus','car','unknown']){const label=resultEl('span'),dot=resultEl('i');dot.style.background=RESULT_COLORS[k];label.append(dot,document.createTextNode(LABELS[k]||'無有效視窗'));legend.append(label);}card.append(legend);
  }
}
function renderPredictionRows(){
  $('predictionMeta').textContent=`原始行程總時長：${formatDuration(recordingDuration())} · 2秒視窗 · 50 Hz · 多數決`;$('predictionWarning').hidden=true;
  renderModelCards($('predictionRows'),latestInference);renderMotion($('uploadMotion'),latestInference?.motion,true);
}
function renderTimeline(){const panel=$('timelinePanel'),target=$('predictionSignal'),d=datasets.Accelerometer,mag=d?.series?.find(s=>s.name==='Magnitude');panel.hidden=latestInference?.status!=='ok';if(typeof Plotly!=='undefined'&&target.classList.contains('js-plotly-plot'))Plotly.purge(target);target.replaceChildren();if(panel.hidden||currentPage!=='predictions')return;if(!mag||!d.time?.length){target.textContent='未提供可顯示的加速度強度資料。';return;}plot(target,[{x:d.time,y:mag.values,type:'scatter',mode:'lines',line:{color:'#526dd2',width:1},connectgaps:false}],{yaxis:{title:'Magnitude（原始資料單位）',gridcolor:'#edf0f6'},showlegend:false});}

const MOTION_LABELS={acc_robust_iqr:['加速度 IQR','m/s²'],acc_vec_rate_p95:['加速度變化率 P95','m/s³'],acc_vertical_std:['垂直加速度中心化 RMS','m/s²'],acc_horizontal_rms:['水平加速度 RMS','m/s²'],gyr_robust_median:['角速度合量中位數','rad/s'],gyr_vec_rate_p95:['角速度變化率 P95','rad/s²']};
function renderMotion(host,m,median=false){host.replaceChildren();if(!m){host.append(resultEl('p','note','尚無有效運動指標'));return}if(!median&&!m.latest_window_valid)host.append(resultEl('p','notice','最新視窗無效；以下是最後有效視窗，非當下數值。'));for(const [k,[label,unit]] of Object.entries(MOTION_LABELS)){const val=(median?m.median_values:m.values)[k],node=resultEl('div','motion-metric');node.append(resultEl('span','',label),resultEl('strong','',Number.isFinite(val)?`${val.toFixed(4)} ${unit}`:'無資料'));host.append(node)}}

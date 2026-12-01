/* SensorMotion — browser motion monitor and live inference. */
(()=>{
'use strict';
const el=id=>document.getElementById(id);
let running=false, records=[], startAt=0, lastEvent=0, recent=[], plotBusy=new Set(), lastPaint=0, accSource='none', gotAcc=0,gotGyro=0, warningTimer=null;
let session=null, firstAcc=null,firstGyro=null,readyAt=null,lastAcc=null,lastGyro=null;
const READY_TIMEOUT=10, REQUEST_TIMEOUT=30000;
let selectionVersion=0, pendingSwitch=false;
let generation=0, busy=false, lastSent=-Infinity, pendingFinal=false;
const LIMIT=180000, WINDOW=20, RAD=Math.PI/180;
const finite=n=>typeof n==='number'&&Number.isFinite(n)?n:null;
const axes=obj=>obj&&['x','y','z'].every(k=>finite(obj[k])!==null)?[obj.x,obj.y,obj.z]:null;
const magnitude=a=>a?Math.hypot(...a):null;
const pretty=a=>a?a.map(x=>x.toFixed(3)).join(' / '):'無資料';
function msg(text){el('liveMessage').textContent=text}
function environment(){const secure=window.isSecureContext;const supported='DeviceMotionEvent' in window;el('liveEnvironment').textContent=`${secure?'安全連線 ✓':'非安全連線（需要 HTTPS）'} ｜ ${supported?'瀏覽器支援 DeviceMotionEvent':'瀏覽器不支援 DeviceMotionEvent'} ｜ 請保持螢幕開啟`;el('liveStart').disabled=!secure||!supported;}
function controls(){el('liveStart').disabled=running||!window.isSecureContext||!('DeviceMotionEvent' in window);el('liveStop').disabled=!running;el('liveExport').disabled=records.length===0;el('liveState').textContent=running?'讀取中':'已停止';}
function onMotion(e){if(!running)return;const now=performance.now();const t=(now-startAt)/1000;lastEvent=now;recent.push(now);while(recent.length&&now-recent[0]>5000)recent.shift();
 let linear=axes(e.acceleration), total=axes(e.accelerationIncludingGravity),acc=linear||total,source=linear?'linear':total?'with_gravity':'none';const gravity=linear&&total?total.map((v,i)=>v-linear[i]):null;
 const rot=e.rotationRate;let gyr=null;if(rot&&[rot.beta,rot.gamma,rot.alpha].every(v=>finite(v)!==null))gyr=[rot.beta*RAD,rot.gamma*RAD,rot.alpha*RAD];
 if(acc)gotAcc++;if(gyr)gotGyro++;if(acc)accSource=source;
 records.push({t,acc,gyr,gravity,source,interval:finite(e.interval)});
 if(linear){lastAcc=t;if(firstAcc===null)firstAcc=t;}if(gyr){lastGyro=t;if(firstGyro===null)firstGyro=t;}if(readyAt===null&&firstAcc!==null&&firstGyro!==null){readyAt=Math.max(firstAcc,firstGyro);el("liveReadiness").textContent=`感測器已就緒：開始後 ${readyAt.toFixed(3)} 秒；再蒐集2秒，另計傳輸與推論耗時。`;}
 if(records.length>=LIMIT){stop();msg('已達 180,000 筆記錄上限，自動停止。請下載 CSV。');return}
 if(readyAt!==null&&t>=readyAt+2&&t-lastAcc<=3&&t-lastGyro<=3&&t-lastSent>=1&&!busy){lastSent=t;sendPrediction("live");}
 if(now-lastPaint>250){lastPaint=now;render();}
}
function series(which){const arr=records.filter(r=>r.t>=Math.max(0,records[records.length-1].t-WINDOW)&&r[which]);const x=arr.map(r=>r.t),a=arr.map(r=>r[which]);return ['X','Y','Z','Magnitude'].map((name,i)=>({x,y:a.map(v=>i<3?v[i]:magnitude(v)),name,mode:'lines',type:'scatter',line:{width:1.6}}));}
function draw(id,which,unit){const node=el(id);if(typeof Plotly==='undefined'){node.textContent='無法載入 Plotly 圖表；請檢查網路。';return}if(plotBusy.has(id))return;plotBusy.add(id);Promise.resolve(Plotly.react(node,series(which),{margin:{l:52,r:12,t:16,b:48},xaxis:{title:'錄製時間（秒）'},yaxis:{title:unit},legend:{orientation:'h',y:1.2},paper_bgcolor:'#fff',plot_bgcolor:'#fff',uirevision:'live'},{responsive:true,displaylogo:false})).catch(e=>{node.textContent='圖表更新失敗：'+e.message}).finally(()=>plotBusy.delete(id))}
function render(){const last=records[records.length-1];el('liveDuration').textContent=(last?.t||0).toFixed(1)+' 秒';el('liveCounts').textContent=`${records.length.toLocaleString()} / ${gotAcc.toLocaleString()} / ${gotGyro.toLocaleString()}`;const hz=recent.length>=2?(recent.length-1)*1000/(recent[recent.length-1]-recent[0]):0;el('liveHz').textContent=hz?hz.toFixed(1)+' Hz':'— Hz';el('liveAccValues').textContent=pretty(last?.acc);el('liveGyroValues').textContent=pretty(last?.gyr);el('liveAccSource').textContent=accSource==='linear'?'線性加速度（不含重力） · m/s²':accSource==='with_gravity'?'注意：目前使用含重力加速度 · m/s²，與原訓練資料可能不一致':'尚未收到有效加速度資料';if(records.length){draw('liveAccChart','acc','m/s²');draw('liveGyroChart','gyr','rad/s');draw('liveGravityChart','gravity','m/s²')}controls()}
async function start(){if(running)return;environment();if(!window.isSecureContext){msg('請透過 HTTPS 開啟網站；手機無法直接用電腦的 localhost 連線。');return}if(!('DeviceMotionEvent' in window)){msg('此瀏覽器不支援 DeviceMotionEvent。');return}
 try{if(typeof DeviceMotionEvent.requestPermission==='function'){const permission=await DeviceMotionEvent.requestPermission();if(permission!=='granted'){msg('未取得動作感測器權限。');return}}
 generation++;session=globalThis.crypto?.randomUUID?.()||`${Date.now()}-${Math.random()}`;pendingFinal=false;pendingSwitch=false;lastSent=-Infinity;el("livePredictionRows").replaceChildren();el("liveFinalRows").replaceChildren();el("livePredictionStatus").textContent="等待感測器就緒及2秒資料";firstAcc=firstGyro=readyAt=lastAcc=lastGyro=null;el("liveReadiness").textContent="等待線性加速度與陀螺儀（最多10秒）";el("liveMotion").replaceChildren();el("liveFinalMotion").replaceChildren();running=true;records=[];recent=[];gotAcc=0;gotGyro=0;accSource='none';startAt=performance.now();lastEvent=0;lastPaint=0;window.addEventListener('devicemotion',onMotion);controls();msg('正在讀取。請輕微移動手機，確認三軸數值與取樣率有變化。');clearInterval(warningTimer);warningTimer=setInterval(()=>{if(!running)return;const t=(performance.now()-startAt)/1000;if(readyAt===null&&t>=READY_TIMEOUT){stop();msg('10秒內線性加速度或陀螺儀未就緒，已停止。請檢查感測器權限及裝置支援。');el('liveReadiness').textContent='感測器就緒逾時';return;}if(t>3&&(!lastEvent||performance.now()-lastEvent>3000||(readyAt!==null&&(t-lastAcc>3||t-lastGyro>3)))){msg('超過3秒未收到必要感測器資料；保留歷史結果，並非目前辨識。');el('livePredictionStatus').textContent='資料中斷，結果可能已過時';}},1000);
 }catch(e){running=false;controls();msg('無法啟動感測器：'+(e?.message||String(e)))}
}
function stop(){if(!running)return;pendingSwitch=false;running=false;window.removeEventListener('devicemotion',onMotion);clearInterval(warningTimer);warningTimer=null;render();msg(`已停止，共 ${records.length.toLocaleString()} 筆事件。可下載 CSV。`);pendingFinal=true;if(!busy)sendPrediction("trip");}
function clear(){generation++;pendingFinal=false;pendingSwitch=false;if(running){running=false;window.removeEventListener("devicemotion",onMotion);clearInterval(warningTimer);}el("livePredictionRows").replaceChildren();el("liveFinalRows").replaceChildren();el("livePredictionStatus").textContent="等待錄製";firstAcc=firstGyro=readyAt=lastAcc=lastGyro=null;el('liveReadiness').textContent='等待感測器就緒';el('liveMotion').replaceChildren();el('liveFinalMotion').replaceChildren();records=[];recent=[];gotAcc=0;gotGyro=0;accSource='none';el('liveHz').textContent='— Hz';el('liveDuration').textContent='0.0 秒';el('liveCounts').textContent='0 / 0 / 0';el('liveAccValues').textContent='—';el('liveGyroValues').textContent='—';el('liveAccSource').textContent='等待資料（單位 m/s²）';for(const id of ['liveAccChart','liveGyroChart','liveGravityChart']){if(typeof Plotly!=='undefined')try{Plotly.purge(el(id))}catch(_){}el(id).replaceChildren()}controls();msg('紀錄已清除。')}
async function sendPrediction(mode){
 if(busy)return;busy=true;const token=generation, version=selectionVersion, model=mode==='trip'?'all':el('liveModel').value;if(mode==='trip')pendingFinal=false;else pendingSwitch=false;
 const acc=records.filter(r=>r.acc&&r.source==='linear').map(r=>[r.t,...r.acc]);
 const gyro=records.filter(r=>r.gyr).map(r=>[r.t,...r.gyr]);
 const gravity=records.filter(r=>r.gravity).map(r=>[r.t,...r.gravity]);
 const began=performance.now();const ctrl=new AbortController();const timer=setTimeout(()=>ctrl.abort(),REQUEST_TIMEOUT);
 const status=el('livePredictionStatus');
 try{
  if(!acc.length||!gyro.length)throw new Error('缺少線性加速度或陀螺儀；含重力加速度不送入模型');
  status.textContent=mode==='trip'?'完整行程分析中…':'即時辨識中…';
  const res=await fetch('/api/live/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode,acc,gyro,gravity,session,model}),signal:ctrl.signal});
  const data=await res.json();if(!res.ok)throw new Error(data.error||'辨識失敗');
  if(token!==generation||(mode==='live'&&version!==selectionVersion))return;
  renderModelCards(el(mode==='trip'?'liveFinalRows':'livePredictionRows'),data);
  renderMotion(el(mode==='trip'?'liveFinalMotion':'liveMotion'),data.motion,mode==='trip');
  const q=data.quality;status.textContent=data.status!=='ok'?(data.message||'等待有效視窗'):`${mode==='trip'?'完整行程分析完成':'初步／累積辨識已更新'}｜請求耗時 ${((performance.now()-began)/1000).toFixed(2)} 秒${q&&!q.latest_window_valid?'｜最新視窗無效':''}`;
 }catch(e){if(token===generation&&(mode==='trip'||version===selectionVersion))status.textContent=e.message;}
 finally{clearTimeout(timer);busy=false;if(pendingFinal&&!running)sendPrediction('trip');else if(pendingSwitch&&running){lastSent=records.at(-1)?.t||0;sendPrediction('live');}}
}
function csvValue(v){return v===null||v===undefined?'':String(v)}
function exportCsv(){if(!records.length)return;const header=['seconds_elapsed','acc_x_m_s2','acc_y_m_s2','acc_z_m_s2','acc_magnitude_m_s2','acc_source','gyro_x_rad_s','gyro_y_rad_s','gyro_z_rad_s','gyro_magnitude_rad_s','event_interval_ms','gravity_x_m_s2','gravity_y_m_s2','gravity_z_m_s2'];const lines=[header.join(',')];for(const r of records){lines.push([r.t.toFixed(4),...(r.acc||[null,null,null]).map(csvValue),csvValue(magnitude(r.acc)),r.source,...(r.gyr||[null,null,null]).map(csvValue),csvValue(magnitude(r.gyr)),csvValue(r.interval),...(r.gravity||[null,null,null]).map(csvValue)].join(','))}const blob=new Blob(['\ufeff',lines.join('\r\n')],{type:'text/csv;charset=utf-8'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='SensorMotion_live_'+new Date().toISOString().replace(/[:.]/g,'-')+'.csv';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1500)}
function changeModel(){selectionVersion++;el('livePredictionRows').replaceChildren();if(!running)return;const t=records.at(-1)?.t||0;if(readyAt===null||t<readyAt+2){el('livePredictionStatus').textContent='等待感測器就緒及2秒資料';return;}el('livePredictionStatus').textContent='切換模型，補算歷史視窗…';pendingSwitch=true;if(!busy){lastSent=t;sendPrediction('live');}}
function init(){environment();el('liveModel').addEventListener('change',changeModel);el('liveStart').addEventListener('click',start);el('liveStop').addEventListener('click',stop);el('liveClear').addEventListener('click',clear);el('liveExport').addEventListener('click',exportCsv);document.addEventListener('visibilitychange',()=>{if(document.hidden&&running){stop();msg('網頁已進入背景，已自動停止錄製以避免資料不連續。')}});window.addEventListener('pagehide',()=>{if(running)stop()});controls()}
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();
})();

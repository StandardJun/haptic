const $=id=>document.getElementById(id);
const canvas=$('organ'),ctx=canvas.getContext('2d'),chart=$('curve'),cc=chart.getContext('2d');
let scene=null,render=null,result=null,displayId=null,selection=null,step=0,busy=false,timer=null,referenceMaterial=null;
let yaw=-.6,pitch=.48,zoom=1,pointer=null,dragDistance=0,width=1,height=1,viewCenter=null,focusAnimation=null,focused=false;
const camera=()=>({width,height,yaw,pitch,zoom,target_mm:viewCenter});
function resize(c){const r=c.getBoundingClientRect(),d=devicePixelRatio||1;c.width=Math.round(r.width*d);c.height=Math.round(r.height*d);c.getContext('2d').setTransform(d,0,0,d,0,0);return r;}
function project(p){const a=p.map((v,j)=>v-viewCenter[j]);const x=Math.cos(yaw)*a[0]-Math.sin(yaw)*a[1],y=Math.sin(yaw)*a[0]+Math.cos(yaw)*a[1],s=Math.min(width,height)*.43/scene.radius_mm*zoom;return [width/2+s*x,height*.53-s*(Math.cos(pitch)*a[2]+Math.sin(pitch)*y),Math.cos(pitch)*y-Math.sin(pitch)*a[2]];}
function cancelFocus(){if(focusAnimation!==null)cancelAnimationFrame(focusAnimation);focusAnimation=null;}
function panCamera(dx,dy){const s=Math.min(width,height)*.43/scene.radius_mm*zoom,right=[Math.cos(yaw),-Math.sin(yaw),0],up=[Math.sin(pitch)*Math.sin(yaw),Math.sin(pitch)*Math.cos(yaw),Math.cos(pitch)];
const next=viewCenter.map((v,j)=>v-dx/s*right[j]+dy/s*up[j]),offset=next.map((v,j)=>v-scene.center_mm[j]),distance=Math.hypot(...offset),limit=scene.radius_mm*1.99;
viewCenter=distance>limit?scene.center_mm.map((v,j)=>v+offset[j]*limit/distance):next;}
function updateCursor(){canvas.style.cursor=pointer?'grabbing':busy?'progress':'crosshair';}
function focusSelection(done){cancelFocus();const start=performance.now(),from=viewCenter.slice(),fromZoom=zoom,to=selection.position_mm.slice(),toZoom=Math.max(3,Math.min(6,scene.radius_mm/28));focused=true;
function tick(now){const t=Math.min(1,(now-start)/450),ease=t*t*(3-2*t);viewCenter=from.map((v,j)=>v+(to[j]-v)*ease);zoom=fromZoom+(toZoom-fromZoom)*ease;draw();if(t<1)focusAnimation=requestAnimationFrame(tick);else{focusAnimation=null;done();}}
focusAnimation=requestAnimationFrame(tick);}
function status(text,error=false){$('status').textContent=text;$('status').classList.toggle('error',error);}
function stop(){if(timer)clearInterval(timer);timer=null;$('play').textContent='▶ 재생';}
function setBusy(value){busy=value;$('again').disabled=value||!selection;$('depth').disabled=value;updateCursor();}
function setSelection(value){selection=value;$('vertex').textContent=value.vertex_id;$('again').disabled=busy;}
function materialCaption(){const visible=$('internal').checked;const descriptions=scene.inclusions.map(i=>`반지름 ${i.radius_mm.toFixed(1)} mm · 배경의 ${i.ratio.toFixed(1)}배 (${i.E_kPa.toFixed(1)} kPa)`).join(' / ');
$('internalCaption').textContent=!visible?'내부 보기를 켜면 반투명 표면 안의 내포물을 확인할 수 있습니다.':!scene.inclusions.length?'이 장면에는 내포물이 없습니다.':$('elements').checked?(result?`주황: 실제 FEM 재료 요소의 경계 (요소 중심 기준 배정) · ${descriptions}.`:'요소 경계는 FEM 계산 후 표시됩니다.'): `주황: 입력 내포물 경계${result?' · 변형은 FEM 변위 보간값':''} · ${descriptions}. 클릭은 바깥 표면에 적용됩니다.`;}
function draw(){if(!scene)return;const box=resize(canvas);width=box.width;height=box.height;const gain=Number($('gain').value),u=render.u_mm?.[step];
const positions=render.vertices_mm.map((p,i)=>u?p.map((q,j)=>q+gain*u[i][j]):p),projected=positions.map(project);ctx.clearRect(0,0,width,height);
const inside=$('internal').checked,material=$('elements').checked?(result?.material_render):result?result.inclusion_render:referenceMaterial,mu=material?.u_mm?.[step];
const materialPositions=inside&&material?material.vertices_mm.map((p,i)=>mu?p.map((q,j)=>q+gain*mu[i][j]):p):[],mp=materialPositions.map(project);
const order=render.faces.map((f,i)=>[i,f.reduce((s,j)=>s+projected[j][2],0)/3,false]);
if(inside&&material)order.push(...material.faces.map((f,i)=>[i,f.reduce((s,j)=>s+mp[j][2],0)/3,true]));order.sort((a,b)=>b[1]-a[1]);
for(const [i,,isMaterial] of order){const f=isMaterial?material.faces[i]:render.faces[i],points=isMaterial?mp:projected;ctx.beginPath();f.forEach((j,k)=>k?ctx.lineTo(points[j][0],points[j][1]):ctx.moveTo(points[j][0],points[j][1]));ctx.closePath();
if(isMaterial){const [a,b,c]=f.map(j=>materialPositions[j]),ab=b.map((v,j)=>v-a[j]),ac=c.map((v,j)=>v-a[j]),n=[ab[1]*ac[2]-ab[2]*ac[1],ab[2]*ac[0]-ab[0]*ac[2],ab[0]*ac[1]-ab[1]*ac[0]];const light=Math.abs(n[2])/Math.max(Math.hypot(...n),1e-12);ctx.globalAlpha=1;ctx.fillStyle=`hsl(24 88% ${45+12*light}%)`;ctx.fill();ctx.strokeStyle='#a648234a';ctx.lineWidth=.5;ctx.stroke();continue;}
const m=u?f.reduce((s,j)=>s+Math.hypot(...u[j]),0)/3/Math.max(result.max_u_mm,.00001):0;
const excluded=!u&&f.every(j=>!scene.allowed[j]);ctx.globalAlpha=inside ? 0.17 : 1;ctx.fillStyle=excluded?'#b4bcc3':u?`hsl(${195+70*m} 49% ${79-36*m}%)`:'#85b5c3';ctx.fill();ctx.strokeStyle='#35586924';ctx.lineWidth=.4;ctx.stroke();}ctx.globalAlpha=1;
if(selection){let p=selection.position_mm;if(u)p=positions[result.selected_display_index];const a=project(p),b=project(p.map((v,j)=>v+18*selection.normal[j]));ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.strokeStyle='#d54643';ctx.lineWidth=3;ctx.stroke();ctx.beginPath();ctx.arc(a[0],a[1],5,0,Math.PI*2);ctx.fillStyle='#dc4c43';ctx.fill();ctx.strokeStyle='white';ctx.lineWidth=1.5;ctx.stroke();}
ctx.fillStyle='#4c6376';ctx.font='12px system-ui';ctx.fillText(`좌표 단위 mm · 3D 변형 표시 ${gain}×`,16,24);if(u)ctx.fillText(`실제 최대 변위 ${result.max_u_mm.toFixed(3)} mm`,16,43);
$('viewtitle').textContent=(focused?'선택 부위 확대':'3D 장기 표면')+(busy?' · 계산 중':'');materialCaption();}
function drawChart(){const r=resize(chart),w=r.width,h=r.height;cc.clearRect(0,0,w,h);const l=42,t=12,b=29,right=12,pw=w-l-right,ph=h-t-b;
const dx=result?Math.max(...result.depth_mm):Number($('depth').value),fy=result?Math.max(...result.force_mN,...result.hertz_fit.force_mN,.00001)*1.12:1;
cc.font='11px system-ui';cc.lineWidth=1;for(let i=0;i<=4;i++){const y=t+ph*(1-i/4);cc.strokeStyle='#e5edf3';cc.beginPath();cc.moveTo(l,y);cc.lineTo(w-right,y);cc.stroke();cc.fillStyle='#667b8e';cc.fillText((fy*i/4).toFixed(2),0,y+3);cc.fillText((dx*i/4).toFixed(2),l+pw*i/4-10,h-11);}
cc.fillStyle='#536b7e';cc.fillText('mN',2,9);cc.fillText('mm',w-25,h-1);if(!result)return;
const xy=(d,f)=>[l+pw*d/dx,t+ph*(1-f/fy)],fit=result.hertz_fit;
cc.strokeStyle='#df8a20';cc.lineWidth=2;cc.beginPath();fit.depth_mm.forEach((d,i)=>{const p=xy(d,fit.force_mN[i]);i?cc.lineTo(...p):cc.moveTo(...p);});cc.stroke();
const points=result.depth_mm.map((d,i)=>xy(d,result.force_mN[i]));cc.fillStyle='#247497';for(const p of points){cc.beginPath();cc.arc(...p,3,0,Math.PI*2);cc.fill();}
cc.fillStyle='#dd5347';cc.beginPath();cc.arc(...points[step],5,0,Math.PI*2);cc.fill();cc.strokeStyle='white';cc.lineWidth=1.5;cc.stroke();}
function showFrame(i){step=i;$('step').value=i;$('stepLabel').textContent=result?`${i}/${result.depth_mm.length-1}`:'계산 전';$('currentDepth').textContent=result?result.depth_mm[i].toFixed(3):'—';$('currentForce').textContent=result?result.force_mN[i].toFixed(3):'—';draw();drawChart();}
function startPlay(){stop();if(!result)return;if(step>=result.depth_mm.length-1)showFrame(0);$('play').textContent='⏸ 정지';timer=setInterval(()=>{if(step>=result.depth_mm.length-1){stop();return;}showFrame(step+1);},150);}
function resetResult(){stop();result=null;displayId=null;render={vertices_mm:scene.vertices_mm,faces:scene.faces};step=0;$('step').disabled=true;$('play').disabled=true;$('peak').textContent='—';$('apparent').textContent='겉보기 강성: —';$('uncertainty').textContent='피팅 ±1σ: —';$('fitSd').textContent='σ(log₁₀E): —';$('legendMax').textContent='계산 전';showFrame(0);}
async function api(url,body){const response=await fetch(url,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const data=await response.json();if(!response.ok)throw Error(data.error||'요청을 완료하지 못했습니다.');return data;}
async function press(where){if(busy){status('계산 중입니다. 회전하며 기다릴 수 있어요.');return;}cancelFocus();stop();setBusy(true);status('클릭한 표면을 확인하고 있습니다…');
try{const job=await api('/api/press',{...where,depth_mm:Number($('depth').value)});if(job.status==='miss'){setBusy(false);status('장기 표면을 클릭하세요. 드래그하면 회전합니다.');return;}
setSelection(job.selection);resetResult();status(`지점 ${selection.vertex_id} · 클릭과 ${selection.snap_mm.toFixed(2)} mm 거리의 원본 지점으로 대응 · FEM 계산 중…`);draw();poll(job.id);
}catch(e){setBusy(false);status(e.message,true);}}
async function poll(id){try{const job=await api('/api/jobs/'+id);if(job.status==='running'){const [i,n]=job.progress;status(`지점 ${job.selection.vertex_id} · ${i===0?'부피 메시와 접촉 행렬 계산 중…':`압입 ${i}/${n}단계 계산 중…`}`);setTimeout(()=>poll(id),350);return;}
setBusy(false);if(job.status==='error'){status(job.error,true);return;}result=job.result;render=result.render;displayId=id;setSelection(job.selection);$('step').max=result.depth_mm.length-1;$('step').disabled=false;$('play').disabled=false;$('peak').textContent=result.peak_force_mN.toFixed(3);$('apparent').textContent=`겉보기 강성: ${result.apparent_E_kPa.toFixed(2)} kPa`;
const E=result.apparent_E_kPa,sd=result.hertz_fit.sd_logE;$('uncertainty').textContent=`피팅 ±1σ: ${(E*10**(-sd)).toFixed(2)}–${(E*10**sd).toFixed(2)} kPa`;$('fitSd').textContent=`σ(log₁₀E): ${sd.toFixed(3)}`;
$('legendMax').textContent=result.max_u_mm.toFixed(3);showFrame(0);status(`지점 ${selection.vertex_id} 완료 · ${result.elapsed_s.toFixed(1)}초 · 선택 부위를 확대해 재생합니다. 전체 장기는 ‘시점 초기화’로 볼 수 있어요.`);focusSelection(startPlay);
}catch(e){setBusy(false);status('로컬 Python 서버와 연결이 끊겼습니다. 실행 창이 켜져 있는지 확인하세요. '+e.message,true);}}
canvas.addEventListener('pointerdown',e=>{if(!scene||pointer||![0,1,2].includes(e.button))return;e.preventDefault();cancelFocus();pointer={id:e.pointerId,x:e.clientX,y:e.clientY,startX:e.clientX,startY:e.clientY,pan:e.button!==0||e.shiftKey,canPress:e.button===0&&!e.shiftKey};dragDistance=0;canvas.setPointerCapture(e.pointerId);updateCursor();});
canvas.addEventListener('pointermove',e=>{if(!pointer||e.pointerId!==pointer.id)return;const total=Math.hypot(e.clientX-pointer.startX,e.clientY-pointer.startY);dragDistance=Math.max(dragDistance,total);if(dragDistance>5){const dx=e.clientX-pointer.x,dy=e.clientY-pointer.y;if(pointer.pan)panCamera(dx,dy);else{yaw+=dx*.008;pitch=Math.max(-1.45,Math.min(1.45,pitch+dy*.008));}draw();}pointer.x=e.clientX;pointer.y=e.clientY;});
canvas.addEventListener('pointerup',e=>{if(!pointer||e.pointerId!==pointer.id)return;const moved=Math.max(dragDistance,Math.hypot(e.clientX-pointer.startX,e.clientY-pointer.startY)),canPress=pointer.canPress;pointer=null;updateCursor();if(moved>5||!canPress)return;const box=canvas.getBoundingClientRect();press({xy:[e.clientX-box.left,e.clientY-box.top],camera:camera(),display_id:displayId,frame:step,gain:Number($('gain').value)});});
canvas.addEventListener('pointercancel',()=>{pointer=null;updateCursor();});canvas.addEventListener('lostpointercapture',()=>{pointer=null;updateCursor();});canvas.addEventListener('contextmenu',e=>e.preventDefault());
canvas.addEventListener('wheel',e=>{e.preventDefault();cancelFocus();zoom=Math.max(.2,Math.min(8,zoom*Math.exp(-e.deltaY*.001)));draw();},{passive:false});
$('step').oninput=()=>{cancelFocus();stop();showFrame(Number($('step').value));};$('gain').oninput=()=>{$('gainLabel').textContent=$('gain').value+'×';draw();};$('depth').oninput=()=>{$('depthLabel').textContent=Number($('depth').value).toFixed(2)+' mm';drawChart();};
$('internal').onchange=()=>draw();$('elements').onchange=()=>draw();
$('play').onclick=()=>{cancelFocus();timer?stop():startPlay();};$('again').onclick=()=>selection&&press({vertex_id:selection.vertex_id});$('resetView').onclick=()=>{cancelFocus();yaw=-.6;pitch=.48;zoom=1;viewCenter=scene.center_mm.slice();focused=false;draw();};$('original').onclick=()=>{if(busy)return;cancelFocus();resetResult();status('초기 표면입니다. 내부 조건은 그대로 유지됩니다.');};
new ResizeObserver(()=>{draw();drawChart();}).observe(canvas);
try{scene=await api('/api/scene');viewCenter=scene.center_mm.slice();referenceMaterial=scene.inclusion_render;render={vertices_mm:scene.vertices_mm,faces:scene.faces};$('depth').max=scene.depth_limit_mm;$('depth').value=scene.depth_limit_mm;$('depthLabel').textContent=scene.depth_limit_mm.toFixed(2)+' mm';status('표면의 원하는 위치를 클릭하세요. 계산 후 해당 부위를 확대해 재생합니다.');showFrame(0);}catch(e){status(e.message,true);}

const MODES = {depth:'灰度深度图',pose:'人体姿态',depth_pose:'深度 + 姿态',face:'面部 478 点云',all:'以上全部叠加'};
const COLORS = [['yellow','黄色','#FFD400'],['purple','紫色','#9B4DFF'],['green','绿色','#00C853'],['blue','蓝色','#0077FF'],['orange','橙色','#FF6D00'],['magenta','品红色','#F5008B'],['cyan','青色','#00BCD4'],['red','红色','#FF1744']];
const STATUS = {queued:'排队中',running:'正在转换',completed:'已完成',failed:'失败',cancelled:'已取消',interrupted:'已中断',idle:'暂无任务'};
const state = {files:[],projects:[],jobs:[],view:'new',trash:false,currentProject:null,currentMode:null,identityReview:null,uploading:false};
const $ = (s,r=document)=>r.querySelector(s);
const $$ = (s,r=document)=>[...r.querySelectorAll(s)];

async function api(url, options={}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let message = `请求失败 (${response.status})`;
    try { message = (await response.json()).error || message; } catch {}
    throw new Error(message);
  }
  if (response.status === 204) return null;
  return response.json();
}
function escapeHtml(value='') { const d=document.createElement('div'); d.textContent=String(value); return d.innerHTML; }
function formatBytes(n=0){ if(!n)return '0 B'; const u=['B','KB','MB','GB','TB']; const i=Math.min(Math.floor(Math.log(n)/Math.log(1024)),4); return `${(n/1024**i).toFixed(i>1?1:0)} ${u[i]}`; }
function formatTime(seconds){ if(seconds==null||!Number.isFinite(+seconds))return '—'; const s=Math.max(0,Math.round(+seconds)); return s<60?`${s} 秒`:`${Math.floor(s/60)} 分 ${s%60} 秒`; }
function dateText(ts){ return ts?new Date(ts*1000).toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit'}):'—'; }
function showToast(text, bad=false){ const el=$('#toast'); el.textContent=text; el.className=`toast ${bad?'bad':''}`; setTimeout(()=>el.classList.add('hidden'),2800); }
function selectedModes(){ return $$('#modeGrid input:checked').map(input=>input.value); }

function switchView(view){
  state.view=view;
  $$('.nav-item').forEach(x=>x.classList.toggle('active',x.dataset.view===view));
  $$('.view').forEach(x=>x.classList.toggle('active',x.id===`view-${view}`));
  $('#pageTitle').textContent={new:'深度视频转换器',history:'项目历史',queue:'任务队列',storage:'存储管理'}[view];
  if(view==='storage') loadStorage();
  if(view==='history') renderProjects();
}

function renderFiles(){
  const box=$('#selectedFiles');
  if(!state.files.length){ box.className='selected-files empty'; box.innerHTML='<span>尚未选择视频</span>'; }
  else { box.className='selected-files'; box.innerHTML=state.files.map((f,i)=>`<div class="selected-file"><span class="file-index">${String(i+1).padStart(2,'0')}</span><div><b>${escapeHtml(f.name)}</b><small>${formatBytes(f.size)} · 独立项目</small></div><button data-remove-file="${i}">×</button></div>`).join(''); }
  const modes=selectedModes();
  $('#launchSummary').textContent=state.files.length&&modes.length?`${state.files.length} 个视频 · 每个生成 ${modes.length} 种效果 · 共 ${state.files.length*modes.length} 份成片`:'请选择视频和转换模式';
  $('#createBtn').disabled=!state.files.length||!modes.length||state.uploading;
}

function projectCard(p){
  const thumb=p.thumbnail_url?`<img src="${p.thumbnail_url}?v=${Math.round(p.updated_at||0)}" alt="">`:'<div class="thumb-fallback">DEPTH</div>';
  const modes=[...new Set((p.jobs||[]).flatMap(j=>j.modes||[j.mode]).filter(m=>MODES[m]))];
  const deleted=!!p.deleted_at;
  return `<article class="project-card ${p.pinned?'pinned':''}" data-project="${p.id}">
    <div class="project-thumb">${thumb}<span class="project-status ${p.status}">${STATUS[p.status]||p.status}</span>${p.pinned?'<i class="pin">◆</i>':''}</div>
    <div class="project-copy"><h4>${escapeHtml(p.name)}</h4><p>${escapeHtml(p.source_filename)}</p><div class="mode-tags">${modes.slice(0,3).map(m=>`<span>${MODES[m]}</span>`).join('')}${modes.length>3?`<span>+${modes.length-3}</span>`:''}</div><footer><span>${dateText(p.updated_at)}</span><b>${formatBytes(p.size_bytes)}</b></footer></div>
    ${deleted?`<div class="trash-actions"><button data-restore="${p.id}">恢复</button><button data-permanent="${p.id}">永久删除</button></div>`:''}
  </article>`;
}
function filteredProjects(){
  const q=($('#projectSearch')?.value||'').trim().toLowerCase();
  const filter=$('#projectFilter')?.value||'all';
  return state.projects.filter(p=>state.trash?!!p.deleted_at:!p.deleted_at).filter(p=>!q||p.name.toLowerCase().includes(q)||(p.source_filename||'').toLowerCase().includes(q)).filter(p=>filter==='all'||(filter==='failed'?['failed','interrupted','cancelled'].includes(p.status):p.status===filter));
}
function renderProjects(){
  const active=state.projects.filter(p=>!p.deleted_at);
  $('#recentProjects').innerHTML=active.slice(0,4).map(projectCard).join('')||empty('还没有项目，先添加一段视频');
  const shown=filteredProjects();
  $('#projectGrid').innerHTML=shown.map(projectCard).join('')||empty(state.trash?'回收区是空的':'没有找到项目');
  $('#projectCount').textContent=`${shown.length} 个项目`;
  $('#historyHeading').textContent=state.trash?'回收区 · 7 天可恢复':'项目库';
  $('#trashToggle').textContent=state.trash?'返回项目库':'回收区';
}
function empty(text){ return `<div class="empty-state"><span>◇</span><p>${text}</p></div>`; }

function jobItem(j, compact=false){
  const progress=Math.round(j.progress||0); const canMove=j.status==='queued';
  const controls=compact?'':`<div class="task-actions">${canMove?`<button data-move="up" data-job="${j.id}">↑</button><button data-move="down" data-job="${j.id}">↓</button>`:''}${['queued','running'].includes(j.status)?`<button data-cancel="${j.id}">取消</button>`:''}${['failed','cancelled','interrupted'].includes(j.status)?`<button data-retry="${j.id}">重试</button>`:''}</div>`;
  return `<article class="task-item ${j.status}"><div class="task-orb"></div><div class="task-main"><div class="task-title"><div><b>${escapeHtml(j.filename||'视频任务')}</b><span>${escapeHtml(j.mode_label||'')}</span></div><strong>${STATUS[j.status]||j.status}</strong></div><div class="task-progress"><i style="width:${progress}%"></i></div><div class="task-meta"><span>${j.queue_position?`队列第 ${j.queue_position} 位 · `:''}${escapeHtml(j.message||'')}</span><span>${progress}%${j.eta_seconds?` · 约剩 ${formatTime(j.eta_seconds)}`:''}</span></div></div>${controls}</article>`;
}
function renderQueue(){
  const active=state.jobs.filter(j=>['queued','running'].includes(j.status));
  $('#dockQueueList').innerHTML=active.slice(0,5).map(j=>jobItem(j,true)).join('')||'<div class="dock-empty">队列空闲<br><small>新任务会自动出现在这里</small></div>';
  $('#fullQueueList').innerHTML=state.jobs.slice(0,40).map(j=>jobItem(j,false)).join('')||empty('尚无任务');
  const running=active.filter(j=>j.status==='running').length, waiting=active.filter(j=>j.status==='queued').length;
  $('#navQueueCount').textContent=active.length; $('#runningMini').textContent=`运行 ${running}`; $('#waitingMini').textContent=`等待 ${waiting}`;
  $('#queueHeadline').textContent=running?`正在运行 ${running} 个任务，${waiting} 个等待`:(waiting?`${waiting} 个任务等待启动`:'当前没有运行任务');
}

async function refreshData(){
  try {
    const [projects,jobs,health]=await Promise.all([api('/api/projects?deleted=1'),api('/api/jobs'),api('/api/health')]);
    state.projects=projects.items; state.jobs=jobs.items;
    $('#engineText').textContent=health.ok?'本地 AI 引擎在线':'引擎组件不完整';
    const acc=health.accelerator||{}; const mem=acc.memory?` · 显存 ${acc.memory.used_mb}/${acc.memory.total_mb}MB`:'';
    $('#deviceText').textContent=`${acc.name||'CPU'} · ${(acc.type||'cpu').toUpperCase()}${mem}`;
    renderProjects(); renderQueue();
  } catch(e){ $('#engineText').textContent='本地引擎暂时离线'; }
}

async function createProjects(){
  if(state.uploading)return; state.uploading=true; renderFiles();
  const modes=selectedModes(), status=$('#uploadStatus'); status.classList.remove('hidden','error');
  let done=0;
  try {
    for(const file of state.files){
      status.textContent=`正在保存第 ${done+1}/${state.files.length} 个视频：${file.name}`;
      const form=new FormData(); form.append('files',file); form.append('modes',JSON.stringify(modes));
      await api('/api/projects',{method:'POST',body:form}); done++;
    }
    status.textContent=`已建立 ${done} 个独立项目，并按顺序加入智能队列。可以关闭网页，任务和历史不会丢失。`;
    state.files=[]; showToast('全部视频已加入队列'); await refreshData(); switchView('queue');
  } catch(e){ status.classList.add('error'); status.textContent=`已加入 ${done} 个，随后失败：${e.message}`; showToast(e.message,true); }
  finally{ state.uploading=false; renderFiles(); }
}

function detailOutputs(project){
  const result=[];
  (project.jobs||[]).filter(j=>j.status==='completed').forEach(j=>Object.values(j.outputs||{}).forEach(o=>result.push({...o,job:j})));
  return result;
}
async function openProject(id){
  try { state.currentProject=await api(`/api/projects/${id}`); } catch(e){ return showToast(e.message,true); }
  const p=state.currentProject, outputs=detailOutputs(p); state.currentMode=outputs[0]?.mode||null;
  $('#detailName').textContent=p.name; $('#detailMeta').textContent=`${p.source_filename} · ${formatTime(p.duration)} · ${formatBytes(p.size_bytes)}`;
  $('#pinProject').textContent=p.pinned?'取消固定':'固定'; $('#detailSource').src=p.source_url;
  $('#resultSelect').innerHTML=outputs.length?outputs.map((o,i)=>`<option value="${i}">${MODES[o.mode]||o.mode}${o.job.is_preview?' · 2秒预览':''}</option>`).join(''):'<option>暂无成片</option>';
  $('#resultSelect').disabled=!outputs.length; $('#previewBtn').disabled=false; $('#rerunBtn').disabled=!(p.jobs||[]).length;
  setResult(outputs,0); renderQuality(outputs[0]?.job); renderActors(p);
  $('#downloadButtons').innerHTML=outputs.map(o=>`<a href="${o.download_url}">下载${MODES[o.mode]||o.mode}</a>`).join('') + ((p.jobs||[]).find(j=>j.character_pack_url)?`<a href="${(p.jobs||[]).find(j=>j.character_pack_url).character_pack_url}">下载人物骨架包</a>`:'') + (outputs.length?`<a href="/api/projects/${p.id}/bundle">全部打包下载</a>`:'');
  $('#projectModal').classList.remove('hidden'); document.body.classList.add('modal-open');
  loadIdentityReview(p.id);
  $('#resultSelect').onchange=()=>{ const i=+$('#resultSelect').value; setResult(outputs,i); renderQuality(outputs[i]?.job); };
}
async function loadIdentityReview(projectId){
  const box=$('#identityReviewList'); if(!box)return;
  try{
    const review=await api(`/api/projects/${projectId}/identity-review`); state.identityReview=review;
    const corrections=new Map((review.corrections||[]).map(x=>[+x.track_id,+x.color_index]));
    const items=(review.review_segments||[]);
    box.innerHTML=items.length?items.map((item,index)=>{
      const selected=corrections.get(+item.track_id)??item.color_index??0;
      return `<label class="identity-row"><span>争议片段 ${formatTime(item.start_seconds)}–${formatTime(item.end_seconds)} · ${escapeHtml(item.reason||'身份不确定')}</span><select data-identity-track="${item.track_id}">${COLORS.map((c,i)=>`<option value="${i}" ${i===selected?'selected':''}>${c[1]}人物</option>`).join('')}</select></label>`;
    }).join(''):'<div class="empty-state"><p>本次没有需要人工确认的身份片段。</p></div>';
  }catch(e){box.innerHTML='<div class="empty-state"><p>身份检查暂不可用。</p></div>';}
}
function identityCorrections(){return $$('#identityReviewList [data-identity-track]').map(x=>({track_id:+x.dataset.identityTrack,color_index:+x.value}));}
function setResult(outputs,index){ const o=outputs[index]; state.currentMode=o?.mode||state.currentMode; const v=$('#detailResult'); v.src=o?.media_url||o?.download_url||''; if(o)v.load(); }
function renderQuality(job){
  const stats=(job?.stats_by_mode||{})[state.currentMode]||job?.stats||{};
  const coverage=stats.pose_detection_coverage??stats.pose_coverage; const face=stats.face_detection_coverage??stats.face_coverage;
  const items=[['最大同屏人数',stats.max_people??'—'],['稳定人物轨迹',stats.tracked_person_count??'—'],['骨架覆盖率',coverage!=null?`${Math.round(coverage*100)}%`:'—'],['轨迹自动合并',stats.tracklet_merges??'—'],['使用颜色',stats.colors_used??stats.used_color_count??'—'],['身份跟踪',stats.tracker_backend?'BoT-SORT 轻量版':'—'],['面部覆盖率',face!=null?`${Math.round(face*100)}%`:'—'],['输出编码',job?.result?.video_codec?.toUpperCase()||'H.264'],['原声',job?.result?.has_audio?'已保留':'未检测']];
  $('#qualityPanel').innerHTML=items.map(([a,b])=>`<div><small>${a}</small><b>${b}</b></div>`).join('')+(job?.quality_warnings||[]).map(w=>`<div class="quality-warning"><small>质量提示</small><b>${escapeHtml(w)}</b></div>`).join('');
}
function renderActors(p){ const names=p.actor_names||{}; $('#actorFields').innerHTML=COLORS.map(([key,zh,hex])=>`<label><i style="background:${hex}"></i><span>${zh}人物</span><input data-color="${key}" value="${escapeHtml(names[key]||'')}" placeholder="例如：男主"></label>`).join(''); }
function closeModal(){ $('#projectModal').classList.add('hidden'); document.body.classList.remove('modal-open'); $('#detailSource').pause(); $('#detailResult').pause(); }

async function projectAction(kind,id){
  try {
    if(kind==='restore') await api(`/api/projects/${id}/restore`,{method:'POST'});
    if(kind==='permanent'){ if(!confirm('永久删除后无法恢复，确定继续吗？'))return; await api(`/api/projects/${id}?permanent=1`,{method:'DELETE'}); }
    await refreshData(); showToast(kind==='restore'?'项目已恢复':'项目已永久删除');
  }catch(e){showToast(e.message,true);}
}
async function queueAction(kind,id,direction){
  try { await api(`/api/jobs/${id}/${kind}`,{method:'POST',headers:{'Content-Type':'application/json'},body:direction?JSON.stringify({direction}):undefined}); await refreshData(); }
  catch(e){showToast(e.message,true);}
}
async function loadStorage(){ try{ const s=await api('/api/storage'); $('#storageCards').innerHTML=[['项目数据',formatBytes(s.used_by_projects_bytes),'本地占用'],['可用空间',formatBytes(s.free_bytes),'磁盘剩余'],['历史项目',s.project_count,'永久保留'],['回收区',s.trash_count,'保留 7 天']].map(x=>`<div class="storage-card"><small>${x[0]}</small><b>${x[1]}</b><span>${x[2]}</span></div>`).join(''); }catch(e){showToast(e.message,true);} }

function bind(){
  $('#mainNav').onclick=e=>{const b=e.target.closest('[data-view]'); if(b)switchView(b.dataset.view);};
  document.addEventListener('click',async e=>{
    const go=e.target.closest('[data-go]'); if(go)switchView(go.dataset.go);
    const card=e.target.closest('[data-project]'); if(card&&!e.target.closest('.trash-actions'))openProject(card.dataset.project);
    if(e.target.dataset.restore)projectAction('restore',e.target.dataset.restore);
    if(e.target.dataset.permanent)projectAction('permanent',e.target.dataset.permanent);
    if(e.target.dataset.cancel)queueAction('cancel',e.target.dataset.cancel);
    if(e.target.dataset.retry)queueAction('retry',e.target.dataset.retry);
    if(e.target.dataset.move)queueAction('move',e.target.dataset.job,e.target.dataset.move);
    if(e.target.matches('[data-close-modal]'))closeModal();
  });
  const fileInput=$('#fileInput'), drop=$('#dropzone'); drop.onclick=()=>fileInput.click();
  fileInput.onchange=()=>{state.files=[...fileInput.files];renderFiles();};
  ['dragenter','dragover'].forEach(t=>drop.addEventListener(t,e=>{e.preventDefault();drop.classList.add('dragging');}));
  ['dragleave','drop'].forEach(t=>drop.addEventListener(t,e=>{e.preventDefault();drop.classList.remove('dragging');}));
  drop.ondrop=e=>{state.files=[...e.dataTransfer.files].filter(f=>f.type.startsWith('video/')||/\.(mp4|mov|mkv|webm|avi)$/i.test(f.name));renderFiles();};
  $('#selectedFiles').onclick=e=>{if(e.target.dataset.removeFile!=null){state.files.splice(+e.target.dataset.removeFile,1);renderFiles();}};
  $('#modeGrid').onchange=e=>{e.target.closest('.mode-card').classList.toggle('selected',e.target.checked);renderFiles();};
  $('#createBtn').onclick=createProjects;
  $('#projectSearch').oninput=renderProjects; $('#projectFilter').onchange=renderProjects;
  $('#trashToggle').onclick=()=>{state.trash=!state.trash;renderProjects();};
  $('#pinProject').onclick=async()=>{const p=state.currentProject; await api(`/api/projects/${p.id}`,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({pinned:!p.pinned})}); closeModal(); await refreshData(); showToast(p.pinned?'已取消固定':'项目已固定');};
  $('#renameProject').onclick=async()=>{const p=state.currentProject,name=prompt('请输入新的项目名称',p.name);if(!name?.trim())return;await api(`/api/projects/${p.id}`,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:name.trim()})});closeModal();await refreshData();showToast('项目已重命名');};
  $('#deleteProject').onclick=async()=>{const p=state.currentProject;if(!confirm('移到回收区？7 天内可以恢复。'))return;try{await api(`/api/projects/${p.id}`,{method:'DELETE'});closeModal();await refreshData();showToast('已移到回收区');}catch(e){showToast(e.message,true);}};
  $('#openFolder').onclick=()=>api(`/api/projects/${state.currentProject.id}/open-folder`,{method:'POST'}).catch(e=>showToast(e.message,true));
  $('#rerunBtn').onclick=async()=>{const p=state.currentProject,j=p.jobs[0];if(!j)return;await api(`/api/projects/${p.id}/jobs`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({modes:j.modes||[j.mode]})});closeModal();await refreshData();switchView('queue');showToast('已加入队列');};
  $('#previewBtn').onclick=async()=>{const p=state.currentProject,mode=state.currentMode||'all',start=$('#detailSource').currentTime||0;try{await api(`/api/projects/${p.id}/preview`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode,start_seconds:start})});closeModal();await refreshData();switchView('queue');showToast('2 秒测试预览已加入队列');}catch(e){showToast(e.message,true);}};
  $('#saveActors').onclick=async()=>{const names={};$$('#actorFields input').forEach(x=>{if(x.value.trim())names[x.dataset.color]=x.value.trim();});await api(`/api/projects/${state.currentProject.id}`,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({actor_names:names})});state.currentProject.actor_names=names;showToast('人物名称已保存');};
  $('#saveIdentityReview').onclick=async()=>{try{const r=await api(`/api/projects/${state.currentProject.id}/identity-review/corrections`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({corrections:identityCorrections()})});state.identityReview={...(state.identityReview||{}),corrections:r.corrections};showToast('人物颜色修正已保存');}catch(e){showToast(e.message,true);}};
  $('#rerenderIdentityReview').onclick=async()=>{try{await api(`/api/projects/${state.currentProject.id}/identity-review/corrections`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({corrections:identityCorrections()})});const modes=(state.currentProject.jobs||[]).find(j=>j.status==='completed')?.modes||[state.currentMode||'all'];await api(`/api/projects/${state.currentProject.id}/identity-review/rerender`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({modes})});closeModal();await refreshData();switchView('queue');showToast('修正版已加入队列');}catch(e){showToast(e.message,true);}};
  $('#copySeedance').onclick=async()=>{const names={};$$('#actorFields input').forEach(x=>{if(x.value.trim())names[x.dataset.color]=x.value.trim();});const parts=COLORS.filter(c=>names[c[0]]).map(c=>`参考人物图替换${c[1]}骨架人物（${names[c[0]]}）`);const text=(parts.length?parts.join('；'):'请先填写人物名称')+'，保持各自运动轨迹、站位、镜头和遮挡关系。';await navigator.clipboard.writeText(text);showToast('Seedance 替换说明已复制');};
  const sync=(from,to)=>{if(!$('#syncPlayback').checked)return;if(Math.abs(to.currentTime-from.currentTime)>.18)to.currentTime=from.currentTime;};
  $('#detailSource').addEventListener('timeupdate',()=>sync($('#detailSource'),$('#detailResult'))); $('#detailSource').addEventListener('play',()=>{$('#syncPlayback').checked&&$('#detailResult').play().catch(()=>{});}); $('#detailSource').addEventListener('pause',()=>$('#detailResult').pause());
}

function tickClock(){ $('#clockText').textContent=new Date().toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'}); }
bind(); renderFiles(); refreshData(); tickClock(); setInterval(tickClock,30000); setInterval(()=>{if(!document.hidden)refreshData();},2000);

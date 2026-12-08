(() => {
 const $ = id => document.getElementById(id), root = document.querySelector('main');
 const pool = root.dataset.pool, dimension = root.dataset.dimension;
 $('perspectiveInstruction').textContent = pool === 'evoked' ? 'Evoked: judge the emotion the video evokes in you as a viewer.' : 'Expressed: judge the emotion expressed by the people in the video.';
 $('dimensionInstruction').textContent = {valence:'Valence: unpleasant / negative → pleasant / positive.',arousal:'Arousal: calm / low activation → excited / high activation.',dominance:'Dominance: feeling controlled / powerless → feeling in control / powerful.'}[dimension];
 const cues = {valence:'more positive and pleasant',arousal:'more activated and arousing',dominance:'a stronger sense of control and power'};
 let task = null, selected = null, started = 0;
 const buttons = [...document.querySelectorAll('[data-result]')];
 async function api(path,data) {
  const response = await fetch(path,data === undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  const result = await response.json();
  if (!response.ok || !result.success) throw new Error(result.error || 'Request failed');
  return result;
 }
 async function next() {
  $('pair').hidden = $('answers').hidden = true; $('retry').hidden = true; $('submit').disabled = true;
  buttons.forEach(b => b.classList.remove('selected')); selected = null; task = null; $('status').textContent = 'Loading…';
  try {
   const data = await api('/api/get_next_pair');
   $('count').textContent = `Submitted comparisons: ${data.annotator_total_annotations || 0}`;
   if (data.is_complete || data.state === 'complete') { $('status').textContent = data.message || 'This subtask has reached its stopping condition.'; return; }
   if (data.is_waiting || ['waiting','blocked'].includes(data.state)) { $('status').textContent = data.message; $('retry').hidden = false; return; }
   task = data; started = Date.now();
   $('question').textContent = `Which video ${pool === 'evoked' ? 'evokes' : 'expresses'} ${cues[dimension]}?`;
   $('status').textContent = data.is_burn_in ? 'Practice comparison: feedback will follow.' : 'Compare the two videos.';
   $('video1').src = data.video1_url; $('video2').src = data.video2_url;
   $('subtitle1').textContent = $('subtitle2').textContent = ''; $('pair').hidden = $('answers').hidden = false;
   for (const n of [1,2]) { try { const info = await api(`/api/video_info/${pool}/${encodeURIComponent(data['video'+n])}`); $('subtitle'+n).textContent = info.transcript || ''; } catch {} }
  } catch (error) { $('status').textContent = error.message; $('retry').hidden = false; }
 }
 buttons.forEach(button => button.addEventListener('click',() => {
  selected = button.dataset.result; buttons.forEach(b => b.classList.toggle('selected',b === button)); $('submit').disabled = !task;
 }));
 $('submit').addEventListener('click',async () => {
  if (!task || !selected) return; $('submit').disabled = true;
  try {
   const data = await api('/api/submit_comparison',{task_id:task.task_id,result:selected,response_time_ms:Date.now()-started});
   if (data.burn_in_feedback) { const f = data.burn_in_feedback; const answer = {video1_greater:'Video A Higher',draw:'Similar',video2_greater:'Video B Higher'}[f.correct_answer]; window.alert(f.passed ? 'Practice comparison completed.' : `Practice feedback: the reference answer is ${answer}.`); }
   await next();
  } catch (error) { $('status').textContent = error.message; $('submit').disabled = false; $('retry').hidden = false; }
 });
 $('retry').addEventListener('click',next);
 $('logout').addEventListener('click',async () => { await api('/api/logout',{}); location.href = '/'; });
 next();
})();
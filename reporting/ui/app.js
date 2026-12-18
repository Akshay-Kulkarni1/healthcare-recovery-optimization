const views={overview,finance,operations,analyst,model};
const view=document.getElementById('view'),nav=document.getElementById('nav');
document.getElementById('mode').textContent=demo?'Portfolio demo':'Local only';
const printButton=document.getElementById('print');
printButton.innerHTML=icon('print')+'<span>Print view</span>';
printButton.addEventListener('click',()=>window.print());
function drawCharts(){
 for(const chart of view.querySelectorAll('.chart'))plotRecovery(chart,Number(chart.dataset.focus));
}
function render(focus){
 try{
  nav.innerHTML=pages.map(([p,n])=>`<a href="#${p}" ${p===state.page?'aria-current="page"':''}>${icon(p)}${esc(n)}</a>`).join('');
  view.innerHTML=views[state.page]();
  drawCharts();
  const chart=view.querySelector('.chart');
  if(chart){
   const slider=chart.querySelector('input');
   slider.addEventListener('pointermove',evt=>{
    if(evt.pointerType!=='mouse'||evt.buttons)return;
    const rect=slider.getBoundingClientRect();
    const c=Math.round((evt.clientX-rect.left)/rect.width*99)+1;
    plotRecovery(chart,Math.max(1,Math.min(100,c)));
   });
   slider.addEventListener('pointerleave',()=>plotRecovery(chart,+chart.dataset.focus));
   slider.addEventListener('blur',()=>plotRecovery(chart,+chart.dataset.focus));
  }
  if(focus)document.getElementById(focus)?.focus({preventScroll:true});
 }catch(e){
  view.innerHTML=`<div class="err"><h1>Dashboard stopped</h1><p>${esc(e.message)}</p></div>`;
  console.error(e);
 }
}
function route(){
 const target=location.hash.slice(1);
 if(target==='view'&&view.innerHTML){view.focus();return}
 state.page=Object.hasOwn(views,target)?target:'overview';
 render();
 nav.querySelector('[aria-current]')?.scrollIntoView({inline:'nearest',block:'nearest'});
 window.scrollTo(0,0);
}
window.addEventListener('hashchange',route);
window.addEventListener('resize',drawCharts);
window.addEventListener('beforeprint',drawCharts);
window.addEventListener('afterprint',drawCharts);
view.addEventListener('click',event=>{
 const button=event.target.closest('button');
 if(!button)return;
 const {tab,action}=button.dataset;
 if(tab){
  state.tab=tab;
  render();
  view.querySelector('[aria-selected=true]')?.focus({preventScroll:true});
 }
 if(button.dataset.case){
  state.caseRef=button.dataset.case;
  render('caseRef');
  view.querySelector('#caseRef').closest('section').scrollIntoView({block:'nearest'});
 }
 if(action==='defaults'){
  Object.assign(state,{scope:FULL,capacity:10,minutes:S.minutes_per_dispute,hours:S.productive_hours_per_day,days:S.working_days});
  render();
 }
 if(action==='reset'){
  Object.assign(state,{staff:scenario.analyst_count,handling:scenario.minutes_per_case,productive:scenario.productive_minutes/60,analyst:0,queuePage:0,caseRef:null});
  render();
 }
 if(action==='prev'||action==='next'){
  state.queuePage+=action==='prev'?-1:1;
  render();
 }
});
view.addEventListener('input',event=>{
 const field=event.target;
 if(field.type!=='range')return;
 const chart=field.closest('.chart');
 if(chart)plotRecovery(chart,+field.value);
 else field.closest('.control').querySelector('output').textContent=num(+field.value);
});
view.addEventListener('change',event=>{
 const key=event.target.dataset.state;
 if(!key)return;
 state[key]=['scope','caseRef'].includes(key)?event.target.value:+event.target.value;
 if(['analyst','staff','handling','productive'].includes(key)){
  state.queuePage=0;
  state.caseRef=null;
 }
 if(key==='caseRef'){
  const index=simulate().analysts[state.analyst].queue.findIndex(r=>r.case===state.caseRef);
  state.queuePage=Math.floor(index/12);
 }
 render(key);
});
try{assertDefault();route()}
catch(e){
 view.innerHTML=`<div class="err"><h1>Reconciliation failed</h1><p>${esc(e.message)}</p></div>`;
 console.error(e);
}

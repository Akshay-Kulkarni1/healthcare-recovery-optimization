function bars(rows,formatter=usd){
 const max=Math.max(.001,...rows.map(r=>Math.abs(r.value)));
 return rows.map(r=>`<div class="barrow"><div class="barlabel"><span>${esc(r.name)}</span><strong>${esc(formatter(r.value))}</strong></div>
 <div class="bar"><span style="width:${Math.abs(r.value)/max*100}%;background:${r.color}"></span></div></div>`).join('');
}
// All three diagnostic plots use a 0–1 scale on both axes.
function line(curves,{xLabel,yLabel}){
 const x=v=>74+v*482,y=v=>252-v*232;
 let svg='';
 for(let i=0;i<=4;i++){
  const v=i/4,label=i*25+'%';
  svg+=`<line class="chart-grid" x1="74" x2="556" y1="${y(v)}" y2="${y(v)}"/>
  <text class="chart-axis" x="65" y="${y(v)+4}" text-anchor="end">${label}</text>
  <text class="chart-axis" x="${x(v)}" y="272" text-anchor="middle">${label}</text>`;
 }
 for(const curve of curves){
  const points=curve.points.filter(p=>p.every(Number.isFinite));
  const coords=points.map(([u,v])=>x(u).toFixed(2)+','+y(v).toFixed(2)).join(' ');
  svg+=`<polyline fill="none" stroke="${curve.color}" stroke-width="2.6" stroke-linejoin="round" points="${coords}" ${points.length===2?'stroke-dasharray="6 5"':''}/>`;
  if(points.length>2&&points.length<=20){
   for(const [u,v] of points)svg+=`<circle cx="${x(u)}" cy="${y(v)}" r="4" fill="${curve.color}"><title>${esc(curve.name)} · ${pct(u)} / ${pct(v)}</title></circle>`;
  }
 }
 const legend=curves.map(s=>`<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join('');
 return `<div class="plot-wrap"><svg class="plot" viewBox="0 0 580 304" role="img" aria-label="${esc(yLabel+' by '+xLabel)}">${svg}
 <text class="chart-axis" x="315" y="297" text-anchor="middle">${esc(xLabel)}</text>
 <text class="chart-axis" transform="translate(15 136) rotate(-90)" text-anchor="middle">${esc(yLabel)}</text></svg></div>
 <div class="legend">${legend}</div>`;
}
function select(id,label,choices,v){
 const options=choices.map(([key,name])=>`<option value="${esc(key)}" ${String(key)===String(v)?'selected':''}>${esc(name)}</option>`).join('');
 return `<div class="control"><label for="${id}">${esc(label)}</label><select id="${id}" data-state="${id}">${options}</select></div>`;
}
function range(id,label,min,max,step,v){
 return `<div class="control"><label for="${id}">${esc(label)} · <output>${num(v)}</output></label>
 <input id="${id}" data-state="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${v}"></div>`;
}
function scopeSelect(){return select('scope','Evaluation population',Object.entries(scopes),state.scope)}
function capSelect(){return select('capacity','Selection capacity',Array.from({length:100},(_,i)=>[i+1,(i+1)+'%']),state.capacity)}
function comparison(rows,keys){
 return table(['Metric',...rows.map(r=>displayPolicy(r.policy))],keys.map(([label,fn])=>[esc(label),...rows.map(fn)]));
}
function topAnalysts(arr,key){
 return arr.slice().sort((a,b)=>b[key]-a[key]||a.id.localeCompare(b.id)).slice(0,5);
}
function analystList(rows){
 return table(['Analyst','Assigned disputes','Expected recovery','Hours used'],
  rows.map(a=>[esc(a.id),num(a.queue.length),money(a.expected),num(a.used)]));
}

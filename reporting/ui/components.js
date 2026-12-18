const icons={
 overview:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
 finance:'M3 20h18M5 16v-4M12 16V8M19 16V4',
 operations:'M3 4h7v6H3zM14 14h7v6h-7zM6 10v7h8M17 14V7h-7',
 analyst:'M3 5h18v14H3zM3 10h18M9 10v9',
 model:'M12 3l9 4v5c0 5-6 9-9 10-3-1-9-5-9-10V7zM8 12l3 3 5-6',
 dollar:'M12 2v20M17 6H9a3 3 0 0 0 0 6h6a3 3 0 0 1 0 6H6',
 growth:'M3 17l6-6 4 4 8-10m-7 0h7v7',
 check:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M7.5 12l3 3 6-6',
 loss:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M8 12h8',
 team:'M15 21v-2a5 5 0 0 0-5-5H7a5 5 0 0 0-5 5v2M12 7a4 4 0 1 1-8 0 4 4 0 0 1 8 0M16 4q6 3 0 7m1 4q5 1 5 6',
 clock:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 6v6l4 3',
 calendar:'M4 5h16v16H4zM8 3v4m8-4v4M4 10h16M8 14h2m4 0h2M8 17h2',
 print:'M6 9V3h12v6M6 18H3V9h18v9h-3M6 14h12v7H6zM17 11h1',
 up:'M12 20V4M5 11l7-7 7 7',down:'M12 4v16m-7-7 7 7 7-7',
 plus:'M5 12h14M12 5v14',cross:'M5 12h14',right:'M4 12h16m-7-7 7 7-7 7',
 info:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v5m0-9v.5'
};
const icon=id=>`<svg aria-hidden="true" class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[id]}"/></svg>`;
const waves=`<svg class="waves" viewBox="0 0 210 160" preserveAspectRatio="none" fill="none" aria-hidden="true">${Array.from({length:26},(_,i)=>`<path stroke="#61eac9" stroke-opacity="${.1+i*.009}" stroke-width=".9" d="M0 ${180+i*2} C80 ${50+i*5},116 ${215-i*4},214 ${6+i*5}"/>`).join('')}</svg>`;
const badge=(text,kind='')=>`<span class="badge ${kind}">${esc(text)}</span>`;
const access=(id,txt)=>`<a class="action" href="#${id}">${txt} ${icon('right')}</a>`;
function head(title,sub){
 return `<header class="head"><div><h1>${esc(title)}</h1><p class="sub">${esc(sub)}</p></div><span class="pill">${icon('calendar')} Q4 2025</span></header>`;
}
function metric(title,value,note='',raw='',symbol='',direction='',tone='',featured=false){
 const mark=symbol||(/hour|minute/i.test(title)?'clock':/analyst/i.test(title)?'team':/amount|recovery|opportunity|value|score/i.test(title)?'dollar':'finance');
 return `<article class="metric${featured?' hero':''}">${featured?waves:''}
 <div class="metric-top">${esc(title)}<span class="key">${icon(mark)}</span></div>
 <strong title="${esc(raw)}">${direction?`<span class="trend ${tone}">${icon(direction)}</span>`:''}${value}</strong>
 ${note?`<em>${esc(note)}</em>`:''}</article>`;
}
function cards(...items){
 return `<div class="cards" data-size="${items.length}" style="--count:${items.length}">${items.join('')}</div>`;
}
function panel(t,body,note='',tools=''){
 return `<section class="panel"><div class="panel-title"><h2>${esc(t)}</h2>${tools}</div>${body}${note?`<p class="note">${esc(note)}</p>`:''}</section>`;
}
function table(headers,rows){
 return `<div class="scroll" tabindex="0"><table><thead><tr>${headers.map(x=>`<th scope="col">${esc(x)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(x=>`<td>${x}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
function notes(t,a){
 return `<details class="scope"><summary>${esc(t)}</summary><ul>${a.map(x=>`<li>${esc(x)}</li>`).join('')}</ul></details>`;
}
function workload(mark,title,value,caption){
 return `<div class="work"><span class="key">${icon(mark)}</span><div><b>${esc(title)}</b><div class="quiet">${esc(caption)}</div></div><strong>${num(value)}</strong></div>`;
}
function kpis(t,e,overview=false){
 const change=e[R]-t[R],wins=e.provider_wins-t.provider_wins,drop=t.provider_losses-e.provider_losses;
 const trend=(v,dir)=>v===0?'cross':v>0?dir:dir==='up'?'down':'up';
 const tone=v=>v<0?'negative':v===0?'neutral':'';
 return cards(
 metric(overview?'Estimated recovery':'Incremental estimated recovery',money(Math.abs(change)),change<0?'Below traditional selection':change>0?'Above traditional selection':'Same as traditional selection',exact(change),'dollar',change>0?'plus':change<0?'cross':'',tone(change),overview),
 metric('Relative improvement',pct(ratio(Math.abs(change),t[R])),'Compared with traditional selection','','growth',trend(change,'up'),tone(change)),
 metric(wins<0?'Fewer provider wins':'Additional provider wins',num(Math.abs(wins)),'Observed historical outcomes','','check',trend(wins,'up'),tone(wins)),
 metric(drop<0?'More unsuccessful disputes':'Fewer unsuccessful disputes',pct(ratio(Math.abs(drop),t.provider_losses)),'Same number of selected disputes','','loss',trend(drop,'down'),tone(drop)));
}
function intervals(rs){
 const lo=Math.min(0,...rs.map(r=>r.ci_lower_usd)),hi=Math.max(0,...rs.map(r=>r.ci_upper_usd));
 const x=v=>100*(v-lo)/(hi-lo||1);
 const ci=rs.map(r=>`<div class="ci"><div><b>${esc(r.cluster)}</b><small>${esc(r.population)}</small></div>
 <div class="ci-track" aria-hidden="true"><i style="left:${x(0)}%"></i><span style="left:${x(r.ci_lower_usd)}%;width:${x(r.ci_upper_usd)-x(r.ci_lower_usd)}%"></span><b style="left:${x(r.incremental_usd)}%"></b></div>
 <div>${money(r.ci_lower_usd)} to ${money(r.ci_upper_usd)}<small>Estimate ${money(r.incremental_usd)}</small></div></div>`).join('');
 return `<p class="sub">95% confidence intervals for the difference in estimated recovery</p><div class="ci-block">${ci}</div>`+
 table(['Population / cluster','Estimate','95% CI (USD)','95% CI (%)','Direction'],rs.map(r=>[esc(r.population+' / '+r.cluster),money(r.incremental_usd),`${money(r.ci_lower_usd)} to ${money(r.ci_upper_usd)}`,`${pct(r.ci_lower_rate)} to ${pct(r.ci_upper_rate)}`,badge(r.direction,'amber')]))+
 (rs.every(r=>r.ci_lower_usd<=0&&r.ci_upper_usd>=0)?`<div class="callout">${icon('info')} All intervals include zero. The historical comparison is inconclusive.</div>`:'');
}

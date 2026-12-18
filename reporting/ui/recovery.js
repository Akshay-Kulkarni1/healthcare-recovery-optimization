// Draw in CSS pixels. A transparent range input supports touch, pointer and keyboard.
function chartShell(scope,focus,mode='gap'){
 return `<div class="chart" data-scope="${scope}" data-mode="${mode}" data-focus="${focus}">
 <div class="canvas"></div><input type="range" aria-label="Explore selection capacity" min="1" max="100" value="${focus}">
 <div class="recovery-values" aria-live="polite"></div></div>`;
}
function plotRecovery(box,capacity){
 const {scope,mode}=box.dataset, gap=mode==='gap',w=box.clientWidth||580,h=w<500?190:217;
 const l=gap?47:65,r=w-25,b=h-30,top=26;
 const model=series(scope,E,v=>v[R]/1e6),base=series(scope,T,v=>v[R]/1e6);
 const diff=model.map(([i,v],k)=>[i,v-base[k][1]]);
 const lines=gap?[diff]:[base,model];
 const values=lines.flat().map(p=>p[1]);
 const step=Math.max(1,Math.ceil((Math.max(...values)-Math.min(0,...values))/4));
 const min=Math.floor(Math.min(...values,0)/step)*step,max=Math.ceil(Math.max(...values)/step)*step||step;
 const x=v=>l+(v-1)/99*(r-l),y=v=>b-(v-min)/(max-min)*(b-top);
 const path=pts=>pts.map(([i,v],k)=>(k?'L':'M')+x(i).toFixed(2)+' '+y(v).toFixed(2)).join(' ');
 const label=(cx,cy,txt,anchor='middle')=>`<text class="chart-axis" text-anchor="${anchor}" x="${cx}" y="${cy}">${esc(txt)}</text>`;
 const t=at(scope,capacity,T),e=at(scope,capacity,E),delta=e[R]-t[R];
 let svg=`<defs><linearGradient id="wash" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#28b795" stop-opacity=".29"/><stop offset="100%" stop-color="#37be9d" stop-opacity=".025"/></linearGradient></defs>`;
 for(let tick=min;tick<=max;tick+=step){
  svg+=`<line class="chart-grid" x1="${l}" x2="${r}" y1="${y(tick)}" y2="${y(tick)}"/>`+label(l-8,y(tick)+4,tick===0?'$0':`$${num(tick)}M`,'end');
 }
 for(const tick of (w<420?[1,25,50,75,100]:[1,20,40,60,80,100]))svg+=label(x(tick),b+20,tick+'%');
 if(gap)svg+=`<path fill="url(#wash)" d="${path(diff)}L${r} ${y(0)}H${l}Z"/>`;
 for(const pts of lines){
  const color=pts===base?colors[T]:colors[E];
  svg+=`<path d="${path(pts)}" fill="none" stroke="${color}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" ${pts===base?'stroke-dasharray="6 5"':''}/>`;
 }
 const cx=x(capacity),cy=y(lines.at(-1)[capacity-1][1]),tag=`${capacity}% · ${delta>0?'+':''}${usd(delta)}`;
 const tx=Math.max(l+55,Math.min(r-60,cx)),ty=cy<58?cy+28:cy-26;
 svg+=`<line x1="${cx}" x2="${cx}" y1="${top}" y2="${b}" stroke="#4b7574" stroke-dasharray="4 4"/>
 <circle cx="${cx}" cy="${cy}" r="9" fill="#17b89a" opacity=".18"/><circle cx="${cx}" cy="${cy}" r="5.5" fill="#00816c" stroke="white" stroke-width="2.5"/>
 <rect x="${tx-59}" y="${ty-13}" width="118" height="26" rx="7" fill="#073e40"/>
 <text x="${tx}" y="${ty+4}" text-anchor="middle" fill="white" font-size="12" font-weight="600">${tag}</text>`;
 box.querySelector('.canvas').innerHTML=`<svg height="${h}" style="height:${h}px" viewBox="0 0 ${w} ${h}" role="img" aria-label="${gap?'Difference in estimated recovery':'Estimated recovery by policy'} across selection capacities from 1 to 100 percent. ${tag}">${svg}</svg>`;
 const slider=box.querySelector('input');
 slider.style.left=l+'px';
 slider.style.width=(r-l)+'px';
 slider.style.height=b+'px';
 slider.value=capacity;
 slider.setAttribute('aria-valuetext',tag);
 const value=(label,v,color)=>`<div><span class="dot" style="background:${color}"></span>${label}<b title="${exact(v)}">${usdM(v)}</b></div>`;
 box.querySelector('.recovery-values').innerHTML=value('Traditional',t[R],colors[T])+value('ML + financial',e[R],colors[E])+value('Gap at '+capacity+'%',delta,'#164545');
}
function recoveryPanel(scope,cap,overview=false){
 const e=at(scope,cap,E),t=at(scope,cap,T),amount=(e[R]-t[R])/t.selected_cases;
 const title=overview?'Estimated recovery comparison':'Estimated recovery across selection capacities';
 const copy=overview?'ML advantage over traditional selection at each selection capacity':'Estimated recovery by selection capacity · USD millions';
 return panel(title,`<p class="sub">${copy}</p>`+chartShell(scope,cap,overview?'gap':'total')+
 (overview?`<p class="callout">${icon('growth')}<span>At ${cap}% capacity, the difference averages <b>$${num(Math.round(amount))} more per selected dispute.</b></span></p>`:''),
 '',overview?access('finance','Explore'):'');
}
function outcomePanel(t,e){
 const wt=t.provider_wins/t.selected_cases,we=e.provider_wins/e.selected_cases;
 const rate=(label,p,c)=>`<div class="rate"><span>${label}</span><strong>${pct(p)}</strong></div><div class="bar"><span style="width:${100*p}%;background:${c}"></span></div>`;
 return `<section class="panel outcomes"><div class="panel-title"><h2>Historical outcomes</h2>${badge('+'+((we-wt)*100).toFixed(2)+' pp')}</div>
 <p class="sub">Provider win rate</p>${rate(displayPolicy(T),wt,colors[T])}${rate(displayPolicy(E),we,colors[E])}
 ${table(['Metric','Traditional','ML + financial'],[
 ['Provider wins',num(t.provider_wins),num(e.provider_wins)],
 ['Unsuccessful disputes',num(t.provider_losses),num(e.provider_losses)],
 ['Win rate',pct(wt),pct(we)],
 ['Estimated recovery',usdM(t[R]),usdM(e[R])]])}</section>`;
}
function overview(){
 const t=at(FULL,10,T),e=at(FULL,10,E),hours=t.selected_cases*S.minutes_per_dispute/60;
 const staff=Math.ceil(hours/(S.productive_hours_per_day*S.working_days));
 return head('Executive overview',`10% selection capacity  ·  ${num(t.selected_cases)} disputes per policy  ·  ${num(t.pool_size)} eligible disputes`)
 +kpis(t,e,true)
 +`<div class="split">${recoveryPanel(FULL,10,true)}${outcomePanel(t,e)}</div>`
 +`<div class="workload">${workload('team','Estimated analysts required',staff,`${S.productive_hours_per_day} productive hours per day for ${S.working_days} days`)}${workload('clock','Total processing hours',hours,`${S.minutes_per_dispute} minutes per dispute`)}</div>`
 +panel('Statistical validation at 10% capacity',intervals(D.statistical.intervals.filter(r=>r.population===scopes[FULL])),'',badge(D.statistical.intervals.find(r=>r.population===scopes[FULL]).direction,'amber'))
 +notes('Evaluation scope',OVERVIEW_SCOPE);
}
function compare(t,e,financial=false){
 const rows=[['Selected disputes',r=>num(r.selected_cases)],['Estimated recovery',r=>usdM(r[R])],['Expected recovery',r=>usdM(r[X])]];
 if(financial)rows.push(['Potential amount',r=>usdM(r[A])]);
 rows.push(['Provider wins',r=>num(r.provider_wins)],['Unsuccessful disputes',r=>num(r.provider_losses)]);
 return panel('Traditional selection model vs. ML + Financial Decision Engine',comparison([t,e],rows));
}
function finance(){
 const {scope,capacity,minutes,hours,days}=state,t=at(scope,capacity,T),e=at(scope,capacity,E),all=at(scope,100,E);
 const h=t.selected_cases*minutes/60,staff=Math.ceil(h/(hours*days));
 const delta=e[R]-t[R],stats=D.statistical.intervals.filter(r=>r.population===scopes[scope]);
 return head('Financial recovery','Compare historical recovery estimates and plan staffing for the selected portfolio.')
 +panel('Capacity and workforce assumptions',`<div class="controls">${scopeSelect()}${capSelect()}${range('minutes','Minutes per dispute',10,120,5,minutes)}${range('hours','Productive hours per analyst/day',2,8,.5,hours)}${range('days','Working days in planning window',5,90,1,days)}</div>`,'',`<button class="reset" data-action="defaults">Reset assumptions</button>`)
 +cards(metric('Total opportunity',money(all[A]),'Entire eligible pool'),metric('Estimated value',money(all[R]),'Entire eligible pool'),metric('Selected disputes',num(t.selected_cases),capacity+'% selection capacity'),metric('Estimated analysts required',num(staff),days+' working days'),metric('Total analyst hours',num(h),minutes+' minutes per dispute'))
 +cards(metric('Incremental estimated recovery',money(delta),'Compared with traditional selection','','dollar','','',true),metric('Relative improvement',pct(ratio(delta,t[R])),'Compared with traditional selection','','growth'))
 +recoveryPanel(scope,capacity)+compare(t,e,true)
 +panel('Financial uncertainty at 10% capacity',intervals(stats))
 +notes('Financial evaluation scope',FINANCIAL_SCOPE);
}
function policy(){
 const {scope,capacity}=state,t=at(scope,capacity,T),e=at(scope,capacity,E);
 return panel('Policy comparison controls',`<div class="controls">${scopeSelect()}${capSelect()}</div>`)
 +kpis(t,e)+compare(t,e)+recoveryPanel(scope,capacity)+notes('Financial evaluation scope',FINANCIAL_SCOPE);
}

// Dependency-free numerical and markup checks. Run from the repository root.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const files=['docs/index.html','outputs/reporting/index.html'].filter(x=>fs.existsSync(x));
assert(files.length,'Build a dashboard first');
for(const file of files){
 const html=fs.readFileSync(file,'utf8');
 const data=html.split('id="data" type="application/json">')[1].split('</script>')[0];
 const js=html.split('<script>')[1].split('</script>')[0];
 const isPublic=file.startsWith('docs');
 assert.equal(!!JSON.parse(data).public_demo,isPublic);
 if(isPublic)assert(!/"(?:case|queue|ranking|workload|analyst_id|queue_position)"\s*:|C0[0-9]{4}/.test(data));
 const stub=()=>({innerHTML:'',addEventListener(){},querySelector(){return null},querySelectorAll(){return []}});
 const dom={view:stub(),nav:stub(),print:stub(),mode:stub(),data:{textContent:data}};
 const ctx=vm.createContext({
  console:{error:e=>{throw e}},document:{getElementById:id=>dom[id]},
  window:{addEventListener(){},scrollTo(){}},location:{hash:''}
 });
 const run=code=>vm.runInContext(code,ctx,{timeout:20000});
 run(js);
 const overview=dom.view.innerHTML;
 for(const value of ['Estimated recovery','$9.12 M','0.86%','1,185','21.83%','15,772','>41<','$289','$1,059.75 M','$1,068.87 M','Inconclusive']){
  assert(overview.includes(value),value);
 }
 assert(!overview.includes('More estimated recovery'));
 for(const page of ['overview','operations','finance','analyst','model']){
  for(const tab of page==='model'?['prediction','monetary','policy','statistics']:['prediction']){
   const markup=run(`state.tab='${tab}';views['${page}']()`);
   assert(markup.includes('<h1>'),page);
   assert(!/undefined|NaN|Infinity|class="err"/.test(markup),page+' '+tab);
  }
 }
 ctx.check=assert;
 run(`for(const scope of [FULL,TAIL]){
   state.scope=scope;
   for(let c=1;c<=100;c++){
    state.capacity=c;
    const t=at(scope,c,T),e=at(scope,c,E);
    check(t.selected_cases===e.selected_cases);
    check(!/NaN|Infinity|undefined/.test(finance()+policy()));
    const chart={dataset:{scope,mode:c%2?'gap':'total'},clientWidth:c%3?290:640};
    const parts={'.canvas':{},input:{style:{},setAttribute(){}},'.recovery-values':{}};
    chart.querySelector=k=>parts[k];
    plotRecovery(chart,c);
    check(!/NaN|Infinity|undefined/.test(parts['.canvas'].innerHTML));
    check(parts['.recovery-values'].innerHTML.includes(usdM(e[R]-t[R])));
   }
  }
  for(const staff of [1,40,100])for(const handling of [5,30,120])for(const productive of [2,6,8]){
   Object.assign(state,{staff,handling,productive});
   const sim=simulate(),rows=sim.analysts.flatMap(a=>a.queue);
   check(rows.length===sim.results[E].assigned);
   check(new Set(rows).size===rows.length);
   check(sim.analysts.every(a=>a.remaining>=-1e-9));
   check(!/NaN|Infinity|undefined/.test(analyst()+operations()));
  }
  Object.assign(state,{staff:1,handling:5,productive:8,queuePage:1});
  check(analyst().includes('13–24 of 96'));
  check(analyst().includes('<td>13</td>'));
 `);
 console.log(file+' passed. Five pages, four validation tabs, 200 capacity comparisons and 27 staffing settings.');
}

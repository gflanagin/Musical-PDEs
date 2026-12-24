import { geometryTargets } from './kicktargets.ts';
import { BAND_NAMES, BAND_EDGES } from './bands.ts';

type Id = keyof typeof geometryTargets;
type Mapping = { id: Id | '', amount: number };
export function bandOffsets(routes:Mapping[],level:(i:number)=>number) {
  const sums:Partial<Record<Id,number>> = {};
  routes.forEach(({id,amount},i)=>{
    if (id) sums[id]=(sums[id] || 0)+amount*level(i);
  });
  return sums;
}

export function geometryControls() {
  const rows = document.getElementById('geoRoutes');
  const enabled = document.querySelector<HTMLInputElement>('#geoAudio');
  const routes:Mapping[] = [];
  const controls = BAND_NAMES.map((name,i)=>{
    const row=document.createElement('div'), select=document.createElement('select');
    const label=document.createElement('label'), amount=document.createElement('input');
    row.className='row';
    label.textContent=name;
    label.title=BAND_EDGES[i]+'–'+BAND_EDGES[i+1]+' Hz';
    label.htmlFor=select.id='geoBand'+i;
    select.add(new Option('Off',''));
    for (const [id,spec] of Object.entries(geometryTargets)) {
      const option=new Option(spec.name,id);
      option.title=spec.hint;
      select.add(option);
    }
    amount.type='number';
    amount.id='geoAmount'+i;   // saved with the settings, which are kept by id
    amount.setAttribute('aria-label',name+' geometry offset');
    row.append(label,select,amount); rows.append(row);
    const mapping:Mapping={id:'',amount:0};
    routes.push(mapping);
    function set(id:Mapping['id'], value?:number) {
      select.value=mapping.id=id;
      amount.disabled=!id;
      const spec=id && geometryTargets[id];
      const bound=spec ? spec.max : 1;
      amount.min=String(-bound); amount.max=String(bound);
      amount.step=bound<=3?'0.01':id==='geoBend'?'0.1':'1';
      mapping.amount=value ?? (spec ? +(bound*.2).toFixed(2) : 0);
      if (amount.step==='1') mapping.amount=Math.max(-bound,Math.min(bound,Math.round(mapping.amount)));
      amount.value=id ? String(mapping.amount) : '';
    }
    select.onchange=()=>{set(select.value as Mapping['id']);};
    amount.oninput=()=>{
      mapping.amount=Math.min(+amount.max,Math.max(+amount.min,+amount.value || 0));
    };
    amount.onchange=()=>{amount.value=String(mapping.amount);};
    set('');
    return {select};
  });
  return {
    offsets:(level:(i:number)=>number)=>enabled.checked ? bandOffsets(routes,level) : {},
    refresh:(active:boolean)=>{
      document.getElementById('geoBands').hidden=!active;
      for(const {select} of controls) for(const opt of select.options) {
        if(opt.value) opt.disabled=document.getElementById(opt.value).closest('.row').hasAttribute('hidden');
      }
    }
  };
}

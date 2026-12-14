import { geometryTargets } from './kicktargets.ts';
import { BAND_NAMES, BAND_EDGES } from './bands.ts';

type Id = keyof typeof geometryTargets;
type Mapping = { id: Id | '', amount: number };
type Scene = { values: Record<string,number>, bands: (null | [Id,number])[] };
// One signed offset per frequency band, in the destination's own units.
export const scenes:Record<string,Scene> = {
  'Flat · reset': { values:{}, bands:[] },
  'Helix · cylinder': {
    values:{Shape:1,Fov:88,Speed:14,Lobes:6,Depth:.14,Twists:1,Soft:1.6},
    bands:[['geoFov',15],['geoSpeed',22],['geoDepth',.16],['geoRoll',8],null,['geoDisplace',.09]]
  },
  'Undertow · torus': {
    values:{Shape:2,Fov:94,Speed:7,Bend:3.6,Tiles:3,Displace:.05,Soft:1.8},
    bands:[['geoBend',-1.4],['geoFov',12],['geoSpeed',9],null,['geoRoll',-9],['geoDisplace',.12]]
  },
  'Drift · sphere': {
    values:{Shape:3,Fov:102,Speed:-4,Displace:.1,Soft:2},
    bands:[['geoDisplace',.18],['geoFov',-12],null,['geoRoll',12],['geoSpeed',-8],null]
  },
  'Ribbon · Möbius': {
    values:{Shape:4,Camera:1,Speed:10,Fov:69,Tilt:38,Distance:.98,Displace:.12},
    bands:[['geoDistance',-.12],['geoSpeed',18],['geoTilt',-17],null,['geoRoll',8],['geoDisplace',.14]]
  },
  'Glass orbit · Klein': {
    values:{Shape:5,Camera:1,Speed:8,Tilt:21,Fov:68,Displace:.04,Soft:2},
    bands:[['geoDistance',-.1],['geoTilt',13],['geoSpeed',11],null,['geoDisplace',.09],null]
  },
  'Corkscrew · trefoil': {
    values:{Shape:6,Fov:99,Speed:4,Radius:.52,Tiles:7,Lobes:5,Depth:.15,Twists:2,Soft:2},
    bands:[['geoRadius',.17],['geoSpeed',6],['geoDepth',.15],['geoRoll',-10],['geoFov',8],['geoDisplace',.1]]
  }
};

export function bandOffsets(routes:Mapping[],level:(i:number)=>number) {
  const sums:Partial<Record<Id,number>> = {};
  routes.forEach(({id,amount},i)=>{
    if (id) sums[id]=(sums[id] || 0)+amount*level(i);
  });
  return sums;
}

export function geometryControls(geo:Record<string,number>,resetPhase:()=>void) {
  const preset = document.querySelector<HTMLSelectElement>('#geoPreset');
  const rows = document.getElementById('geoRoutes');
  const enabled = document.querySelector<HTMLInputElement>('#geoAudio');
  const routes:Mapping[] = [];
  const fields = Object.keys(geo).map(key=>document.getElementById('geo'+key) as HTMLInputElement | HTMLSelectElement);
  const defaults = fields.map(el=>el.value);
  const edited = ()=>{ preset.value=''; };
  fields.forEach(el=>el.addEventListener('input',edited));
  enabled.onchange=edited;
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
    select.onchange=()=>{set(select.value as Mapping['id']);edited();};
    amount.oninput=()=>{
      mapping.amount=Math.min(+amount.max,Math.max(+amount.min,+amount.value || 0)); edited();
    };
    amount.onchange=()=>{amount.value=String(mapping.amount);};
    set('');
    return {select,set};
  });
  for (const name in scenes) preset.add(new Option(name,name));
  preset.onchange=()=>{
    const name=preset.value, scene=scenes[name];
    if (!scene) return;
    fields.forEach((el,i)=>{
      el.value=String(scene.values[el.id.slice(3)] ?? defaults[i]);
      el.dispatchEvent(new Event('input',{bubbles:true}));
    });
    controls.forEach(({set},i)=>{const route=scene.bands[i]; if(route)set(...route);else set('');});
    enabled.checked=true;
    resetPhase();
    preset.value=name;
  };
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

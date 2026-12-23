// All dimensions are CSS pixels. The timeline determines the preview height.
// Allocate the remaining width to settings, keeping neighboring tabs together.
const minPane = 250;
const groups = [
  [],
  [['Model','Bands','Look','View','Tools']],
  [['Model','Bands','Tools'],['Look','View']],
  [['Model','Tools'],['Bands'],['Look','View']],
  [['Model','Tools'],['Bands'],['Look'],['View']],
  [['Model'],['Bands'],['Look'],['View'],['Tools']]
];

export function studioLayout(width:number, height:number, stage:number) {
  const picture = width * stage / height;
  const free = width - picture;
  const count = Math.max(1, Math.min(groups.length - 1, Math.floor(free / minPane)));
  const left = Math.ceil(count / 2);
  return { picture, x: free * left / count, left, columns: groups[count] };
}

export function initStudioLayout(panel:HTMLElement) {
  const body = document.body;
  const timeline = document.getElementById('studio');
  const header = document.getElementById('playHeader');
  const transport = document.getElementById('bar');
  const panes = {Model:'pcModel', Bands:'pcBands', Look:'pc3', View:'stView', Tools:'pcEnd'};
  const recent = ['Model','Look','Bands','View','Tools'];
  const tabs:HTMLElement[] = [];
  let count = 0;

  function arrange(columns:string[][], left:number) {
    if (count === columns.length) return;
    count = columns.length;
    for (const tab of tabs) tab.remove();
    tabs.length = 0;
    columns.forEach((names,i)=>{
      const nav = document.createElement('div');
      nav.className = 'stPaneTabs ctTabs';
      const column = String(i < left ? i + 1 : i + 2);
      nav.style.gridColumn = column;
      function select(name:string) {
        names.forEach((key,j)=>{
          const pane = document.getElementById(panes[key]);
          pane.style.gridColumn = column;
          pane.classList.toggle('stShown',key === name);
          if (names.length > 1) nav.children[j].setAttribute('aria-pressed',String(key === name));
        });
      }
      for (const key of names) {
        const item = document.createElement(names.length > 1 ? 'button' : 'b');
        item.textContent = key;
        if (names.length > 1) item.onclick = ()=>{
          recent.splice(recent.indexOf(key),1);
          recent.unshift(key);
          select(key);
        };
        nav.append(item);
      }
      panel.append(nav);
      tabs.push(nav);
      select(recent.find(key=>names.includes(key)));
    });
  }

  function layout() {
    if (!body.matches('.studio.contour')) return;
    const {clientWidth:w,clientHeight:h} = document.documentElement;
    const top = header.offsetHeight;
    // Even at minimum timeline height, leave room for one usable control pane.
    const min = Math.max(164, Math.ceil(minPane * h / w) - top - transport.offsetHeight);
    body.style.setProperty('--st-min',min+'px');
    const stage = timeline.getBoundingClientRect().top - top;
    const {picture,x,left,columns} = studioLayout(w,h,stage);
    const tracks = columns.map(()=>'minmax(0,1fr)');
    tracks.splice(left,0,picture+'px');
    body.style.setProperty('--st-columns',tracks.join(' '));
    body.style.setProperty('--st-width',picture+'px');
    body.style.setProperty('--st-x',x+'px');
    arrange(columns,left);
  }
  new ResizeObserver(layout).observe(timeline);
  window.addEventListener('resize',layout);
  return layout;
}

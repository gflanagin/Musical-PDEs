// The user guide inside the app. docs/USER_GUIDE.md is bundled as text and is the only copy: a ## heading is a page,
// a ### heading a tab on it (a plain heading when the page has only one). The guide opens at the running mode and
// reaction, follows them while one of those pages is showing, and leaves the shortcuts usable.
import source from '../docs/USER_GUIDE.md';
import { $ } from './config.ts';
import { prm } from './state.ts';
import { RD } from './rd.ts';

type Section = { title: string, slug: string, html: string };
type Page = Section & { tabs: Section[] };

// Headings the app opens by itself, by mode and by reaction.
const MODE_PAGE = { gs: 'reaction-diffusion', mfg: 'aggregation-diffusion', cla: 'chladni-plate' };
const KIN_TAB = { gs: 'gray-scott', bru: 'brusselator', bar: 'barkley', cgl: 'complex-ginzburg-landau' };
const EQ = {
  mfg: 'm<sub>t</sub> = ∇·( m ∇ 𝓜∗(ν log m + λm + K∗m) )<br>K̂(k,t) = −max<sub>b</sub> D<sub>b</sub>(t) e<sup>−(|k|−k<sub>b</sub>)²/2s<sub>b</sub>²</sup>',
  cla: 'u<sub>tt</sub> = −DΔ²u − γu<sub>t</sub> + f(t) δ(x − x<sub>0</sub>)<br>A²(x) = Σ<sub>s</sub> W<sub>s</sub>(t) ( Σ<sub>n²+m²=s</sub> φ<sub>nm</sub>(x<sub>0</sub>) φ<sub>nm</sub>(x) )²<br>dX = −χ∇A² dt + √(2κ(A² + ε)) dW',
};
const FLOW = 'ω<sub>t</sub> + u·∇ω = νΔω − μω + Σ<sub>b</sub> A<sub>b</sub>(t) f<sub>b</sub>';
const DOCS = 'https://github.com/gflanagin/Musical-PDEs/blob/main/docs/';

const slugOf = (title: string) => title.toLowerCase().replace(/[^\w\- ]/g, '').replace(/ /g, '-');   // as GitHub's anchors
const keyOf = (map: Record<string, string>, slug: string) => Object.keys(map).find((k) => map[k] === slug);

function inline(text: string) {
  return text.replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\[(.+?)\]\((.+?)\)/g, (_, label, to) => to[0] === '#' ? `<a href="${to}">${label}</a>`
      : `<a href="${new URL(to, DOCS)}" target="_blank" rel="noopener">${label}</a>`);
}
// The Markdown the guide uses: paragraphs, bullet lists, tables, bold and links. Blocks are separated by blank lines.
function render(text: string) {
  return text.split(/\n{2,}/).map((block) => {
    const lines = block.trim().split('\n');
    if (lines[0].startsWith('- ')) return `<ul>${lines.map((l) => `<li>${inline(l.slice(2))}</li>`).join('')}</ul>`;
    if (lines[0][0] === '|') {
      const [head, , ...rows] = lines.map((l) => l.split('|').slice(1, -1).map((c) => inline(c.trim())));
      const row = (cells: string[], tag: string) => `<tr>${cells.map((c) => `<${tag}>${c}</${tag}>`).join('')}</tr>`;
      return `<table>${row(head, 'th')}${rows.map((r) => row(r, 'td')).join('')}</table>`;
    }
    return lines[0] && `<p>${inline(lines.join(' '))}</p>`;
  }).join('');
}
function split(text: string, mark: string) {
  const [intro, ...parts] = ('\n' + text).split('\n' + mark + ' ');
  return { intro, parts: parts.map((part) => {
    const end = (part + '\n').indexOf('\n'), title = part.slice(0, end).trim();
    return { title, slug: slugOf(title), body: part.slice(end) };
  }) };
}
const pages: Page[] = split(source.replace(/\r/g, ''), '##').parts.map(({ title, slug, body }) => {
  const { intro, parts } = split(body, '###');
  return { title, slug, html: render(intro), tabs: parts.map((t) => ({ title: t.title, slug: t.slug, html: render(t.body) })) };
});

function initGuide() {
  const box = $('info'), nav = $('guideNav'), article = $('guideText');
  const openers = document.querySelectorAll<HTMLElement>('#infoBtn,[data-forward=infoBtn]');
  let page = pages[0], tab: Section, from: HTMLElement = null;

  function button(section: Section, current: boolean, go: () => void) {
    const b = document.createElement('button');
    b.textContent = section.title;
    if (current) b.setAttribute('aria-current', 'true');
    b.onclick = go;
    return b;
  }
  function html(text: string, className = '') {
    const el = document.createElement('div');
    el.className = className; el.innerHTML = text;
    return el;
  }
  function pick(id: string, value: string) {
    if ($(id).value === value) return;
    $(id).value = value;
    $(id).dispatchEvent(new Event('change', { bubbles: true }));
  }
  // The equations of a mode or reaction page, and a button to run it when another one is running.
  function model() {
    const mode = keyOf(MODE_PAGE, page.slug), kin = mode === 'gs' && keyOf(KIN_TAB, tab.slug);
    if (!mode) return [];
    const flow = kin === 'gs' ? FLOW : FLOW.replace('u·', 'v·');   // the other reactions call the velocity v
    const eq = html(kin ? RD[kin].eq + '<br>' + flow : EQ[mode], 'eq');
    eq.setAttribute('aria-label', 'Model equations');
    if (mode === prm.mode && (!kin || kin === prm.kin)) return [eq];
    const run = document.createElement('button');
    run.className = 'pri';
    run.textContent = 'Switch to ' + (kin ? tab : page).title;
    run.onclick = () => { if (kin) pick('kin-sel', kin); pick('mode-sel', mode); article.focus(); };
    return [run, eq];
  }
  function show(slug: string, tabSlug = '') {
    const next = pages.find((p) => p.slug === slug || p.tabs.some((t) => t.slug === slug));
    if (!next) { console.warn('No guide page for', slug); return; }
    page = next;
    // A reaction page starts at the running reaction.
    const want = tabSlug || (slug === page.slug ? slug === MODE_PAGE.gs ? KIN_TAB[prm.kin] : '' : slug);
    tab = page.tabs.find((t) => t.slug === want) || page.tabs[0];
    nav.replaceChildren(...pages.map((p) => button(p, p === page, () => show(p.slug))));
    const head = document.createElement('h2');
    head.textContent = page.title;
    const parts: HTMLElement[] = [head, html(page.html)];
    if (page.tabs.length === 1) parts.push(html(`<h3>${tab.title}</h3>`));
    else if (tab) {
      const tabs = html('', 'guideTabs');
      tabs.append(...page.tabs.map((t) => button(t, t === tab, () => {
        const top = article.scrollTop;
        show(page.slug, t.slug);
        article.scrollTop = top;
        article.querySelector('.guideTabs [aria-current]').focus({ preventScroll: true });
      })));
      parts.push(tabs);
    }
    parts.push(...model());
    if (tab) parts.push(html(tab.html));
    article.replaceChildren(...parts);
    article.scrollTop = 0;
    nav.querySelector('[aria-current]').scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
  function open(on: boolean) {
    box.hidden = !on;
    openers.forEach((b) => b.setAttribute('aria-expanded', String(on)));
    if (!on) { from?.focus(); return; }
    from = document.activeElement as HTMLElement;
    show(document.body.classList.contains('studio') ? 'studio' : MODE_PAGE[prm.mode]);
    article.focus();
  }

  $('infoBtn').addEventListener('click', () => open(box.hidden));
  $('infoClose').addEventListener('click', () => open(false));
  article.addEventListener('click', (e: any) => {
    const to = e.target.closest('a')?.getAttribute('href');
    if (to?.[0] === '#') { e.preventDefault(); show(to.slice(1)); }
  });
  // Capture, so Esc closes only the guide. Text fields and the render dialog keep their own Esc.
  addEventListener('keydown', (e: any) => {
    if (e.key !== 'Escape' || !box.offsetWidth || e.target.closest('#renderDlg,input:not([type=range],[type=checkbox])')) return;
    e.stopImmediatePropagation();
    open(false);
  }, true);
  let running = prm.mode + prm.kin;
  new MutationObserver(() => {
    if (running === prm.mode + prm.kin) return;
    running = prm.mode + prm.kin;
    if (!box.hidden && keyOf(MODE_PAGE, page.slug)) show(MODE_PAGE[prm.mode]);
  }).observe(document.body, { attributes: true, attributeFilter: ['class', 'data-kin'] });
}
initGuide();

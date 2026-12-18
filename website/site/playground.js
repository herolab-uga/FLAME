// The playground page: the question console (our laboratory and FLaME-Sim scenes, with a language model the
// visitor chooses) and the interventions editor for FLaME-Sim scenes. One of them is mounted at a time: each
// holds a 3-D view, and the console also holds a model.
import '../src/shared/components.css';
import './style.css';
import { engine } from '../src/engine/client.js';
import { h, $, rovingKeys } from '../src/ui/dom.js';
import { initTracking } from '../src/shared/track.js';

initTracking('playground');
const eng = engine();
const failed = (el, e) => { console.error(e); el.append(h('p', { class: 'note', role: 'alert' }, `Could not load this part: ${e.message}. Reload the page to try again.`)); };

let ask = null, editor = null;
const PANELS = [
  ['ask', 'Ask the robot',
    async () => { ask = (await import('./console.js')).mountConsole($('#ask-console'), { eng }); await ask.ready; },
    () => { ask?.dispose(); ask = null; $('#ask-console').replaceChildren(); }],
  ['edit', 'Interventions',
    async () => { const { SimEditor } = await import('../src/ui/simeditor.js'); editor = new SimEditor($('#simeditor'), { theme: 'light' }); },
    () => { editor?.dispose?.(); editor = null; $('#simeditor').replaceChildren(); }],
];
const row = $('#pg-tabs');
let open = null;
const pick = (k) => {
  if (k === open) return;
  const prev = PANELS.find(([key]) => key === open);
  prev?.[3]();
  open = k;
  for (const b of row.children) { const on = b.dataset.k === k; b.classList.toggle('is-on', on); b.setAttribute('aria-selected', String(on)); b.tabIndex = on ? 0 : -1; }
  for (const [key] of PANELS) $(`#pg-panel-${key}`).hidden = key !== k;
  const [, , mount] = PANELS.find(([key]) => key === k);
  Promise.resolve(mount()).catch((e) => failed($(`#pg-panel-${k}`), e));
  if (history.replaceState) history.replaceState(null, '', k === 'ask' ? location.pathname : `#${k}`);
};
row.replaceChildren(...PANELS.map(([k, label]) => h('button', { type: 'button', role: 'tab', id: `pgtab-${k}`, 'aria-controls': `pg-panel-${k}`, 'data-k': k, onclick: () => pick(k) }, label)));
rovingKeys(row);
pick(location.hash === '#edit' ? 'edit' : 'ask');

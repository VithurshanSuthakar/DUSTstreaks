// What is chosen stays in the address, so that a reload or a shared link shows the same view.
const asked = new URLSearchParams(location.search);
function remember(name, value, section) {
  if (value) asked.set(name, value); else asked.delete(name);
  const query = String(asked);
  try { history.replaceState(null, '', location.pathname + (query && '?' + query) + '#' + section); } catch { /* not allowed in some frames */ }
}

// Rows of buttons that show one of several panels. Without this script all panels are visible.
for (const row of document.querySelectorAll('[data-name]')) {
  const { name } = row.dataset;
  const buttons = [...row.children];
  const panels = [...document.querySelector(`[data-panels="${name}"]`).children];
  const show = chosen => buttons.forEach((button, i) => {
    button.setAttribute('aria-pressed', button === chosen);
    panels[i].hidden = button !== chosen;
  });
  row.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button) return;
    show(button);
    remember(name, button === buttons[0] ? '' : button.value, row.closest('section').id);
  });
  show(buttons.find(button => button.value === asked.get(name)) ?? buttons[0]);
}

const copy = document.querySelector('#copy');
copy.addEventListener('click', async () => {
  const entry = document.querySelector('[data-panels="cite"] > :not([hidden])');
  try {
    await navigator.clipboard.writeText(entry.textContent);
    copy.textContent = 'Copied';
  } catch {
    getSelection().selectAllChildren(entry);
    copy.textContent = 'Now press Ctrl+C';
  }
  setTimeout(() => { copy.textContent = 'Copy BibTeX'; }, 2400);
});

// The links of an author close with Escape or a click elsewhere.
const authors = document.querySelectorAll('.who details');
document.addEventListener('click', event => authors.forEach(author => {
  if (!author.contains(event.target)) author.open = false;
}));
document.addEventListener('keydown', event => {
  if (event.key !== 'Escape') return;
  document.querySelector('.who details[open] summary')?.focus();
  authors.forEach(author => { author.open = false; });
});

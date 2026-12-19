const menu = document.querySelector('.menu-toggle');
const authors = document.querySelectorAll('.authors details');
menu.hidden = false;
menu.addEventListener('click', () => {
  menu.setAttribute('aria-expanded', menu.getAttribute('aria-expanded') !== 'true');
});

function closeMenus(target) {
  if (!menu.contains(target)) menu.setAttribute('aria-expanded', 'false');
  for (const author of authors) {
    if (!author.contains(target)) author.open = false;
  }
}

document.addEventListener('click', event => closeMenus(event.target));
document.addEventListener('focusin', event => {
  if (!event.target.closest('#navigation')) closeMenus(event.target);
});
document.addEventListener('keydown', event => {
  if (event.key !== 'Escape') return;
  if (menu.getAttribute('aria-expanded') === 'true') menu.focus();
  document.querySelector('.authors details[open] summary')?.focus();
  closeMenus(null);
});

function switcher(container, select) {
  const buttons = container.querySelectorAll('button');
  function show(index) {
    buttons.forEach((button, i) => button.setAttribute('aria-pressed', i === index));
    select(index);
  }
  buttons.forEach((button, i) => button.addEventListener('click', () => show(i)));
  show(0);
  container.hidden = false;
}

// Crops are SVG viewBoxes. COCO boxes stay in the original 1024 x 1024 pixel coordinates.
const frames = [
  { id: 46186, crop: '242 296 300 240', description: 'A bright diagonal streak among stars',
    boxes: [[358.98, 379.66, 70.65, 76.18]] },
  { id: 60847, crop: '117 16 390 312', description: 'A dotted streak and a diagonal streak',
    boxes: [[188.45, 153.74, 104.6, 23.31], [378.41, 115.08, 52.03, 102.61]] },
  { id: 63763, crop: '550 388 375 300', description: 'Two streaks of different lengths and orientations',
    boxes: [[754.41, 541.2, 71.74, 30.58], [647.98, 482.4, 39.7, 95.85]] },
  { id: 65950, crop: '316 598 300 240', description: 'Two crossing streaks',
    boxes: [[415.17, 702.83, 99.33, 36.33], [421.39, 663.51, 43.22, 106.45], [939.29, 372.3, 70.81, 26.56]] }
];
const frame = document.querySelector('#frame');
const frameLink = document.querySelector('#frame-link');
const annotations = document.querySelector('#annotations');
const checkbox = document.querySelector('#show-boxes');

switcher(document.querySelector('.viewer .switcher'), index => {
  const { id, crop, description, boxes } = frames[index];
  const src = './images/Image_Sequence_' + id + '.png';
  frameLink.href = src;
  frameLink.textContent = 'Frame ' + id;
  frame.querySelector('image').setAttribute('href', src);
  frame.setAttribute('aria-label', description);
  frame.setAttribute('viewBox', crop);
  annotations.replaceChildren(...boxes.map(values => {
    const rect = document.createElementNS(frame.namespaceURI, 'rect');
    ['x', 'y', 'width', 'height'].forEach((key, i) => rect.setAttribute(key, values[i]));
    return rect;
  }));
});
function showBoxes() {
  annotations.style.display = checkbox.checked ? '' : 'none';
}
checkbox.parentElement.hidden = false;
checkbox.addEventListener('change', showBoxes);
showBoxes();

const plots = document.querySelectorAll('.gallery figure');
switcher(document.querySelector('.gallery .switcher'), index => {
  plots.forEach((plot, i) => { plot.hidden = i !== index; });
});

const copy = document.querySelector('#copy');
const citations = document.querySelectorAll('.bib pre');
let citation;
let resetCopy;
switcher(document.querySelector('.bib .switcher'), index => {
  citations.forEach((entry, i) => { entry.hidden = i !== index; });
  citation = citations[index].querySelector('code');
  clearTimeout(resetCopy);
  copy.textContent = 'Copy BibTeX';
});
copy.hidden = false;
copy.addEventListener('click', async () => {
  const selected = citation;
  try {
    await navigator.clipboard.writeText(selected.textContent);
    if (selected !== citation) return;
    copy.textContent = 'Copied';
  } catch {
    if (selected !== citation) return;
    window.getSelection().selectAllChildren(selected);
    copy.textContent = 'Selected – copy manually';
  }
  clearTimeout(resetCopy);
  resetCopy = setTimeout(() => { copy.textContent = 'Copy BibTeX'; }, 3000);
});

// Small helpers for building the page. Words always go in as text, never as HTML.

const SVG = 'http://www.w3.org/2000/svg';

/** el('p', { className: 'soft' }, 'some words', another_element) */
export function el(tag, properties = {}, ...children) {
  const node = document.createElement(tag);
  const { style, ...rest } = properties;
  Object.assign(node, rest);
  Object.assign(node.style, style);
  node.append(...children);
  return node;
}

export function svg(tag, attributes = {}, ...children) {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

/** 1234567 as 1.23M. */
export function short(number) {
  for (const [size, letter] of [[1e6, 'M'], [1e3, 'K']]) {
    if (number >= size) return `${Number((number / size).toPrecision(3))}${letter}`;
  }
  return `${number}`;
}

export function percent(share) {
  // 99.6% must not read as 100%, because that would claim that every flight landed.
  const rounded = Math.round(share * 100);
  if (rounded === 100 && share < 1) return '99%';
  if (rounded === 0 && share > 0) return '1%';
  return `${rounded}%`;
}

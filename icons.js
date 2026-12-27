// The few icons the site uses, each a sign people already know. Drawn here so that nothing is fetched
// from elsewhere. An icon that stands alone must be named on its control (aria-label and title).

const NS = "http://www.w3.org/2000/svg";

const SHAPES = {
  search: [["circle", { cx: 11, cy: 11, r: 7 }], ["path", { d: "M20.5 20.5 16 16" }]],
  play: [["path", { d: "M8 5.5v13l10.5-6.5z", class: "solid" }]],
  share: [["circle", { cx: 17.5, cy: 5.5, r: 2.7 }], ["circle", { cx: 6, cy: 12, r: 2.7 }], ["circle", { cx: 17.5, cy: 18.5, r: 2.7 }],
    ["path", { d: "m8.4 10.7 6.7-3.9M8.4 13.3l6.7 3.9" }]],
  external: [["path", { d: "M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5" }]],
  left: [["path", { d: "m15 5-7 7 7 7" }]],
  right: [["path", { d: "m9 5 7 7-7 7" }]],
  check: [["path", { d: "m4.5 12.5 5 5L19.5 7" }]],
  cross: [["path", { d: "m6 6 12 12M18 6 6 18" }]],
  person: [["circle", { cx: 12, cy: 8, r: 3.8 }], ["path", { d: "M4.5 20.5c0-4 3.4-6 7.5-6s7.5 2 7.5 6" }]],
  copy: [["rect", { x: 9, y: 9, width: 11, height: 11, rx: 2 }], ["path", { d: "M5 15V5a1 1 0 0 1 1-1h9" }]],
  download: [["path", { d: "M12 4v11M7 10.5l5 5 5-5M5 20h14" }]],
  print: [["path", { d: "M7 8V4h10v4M7 17H4V9h16v8h-3M7 14h10v6H7z" }]],
  speech: [["path", { d: "M4 5h16v11H10l-5 4v-4H4z" }]],
  board: [["rect", { x: 3, y: 4, width: 18, height: 12.5, rx: 1 }], ["path", { d: "m8 21 4-4.5 4 4.5" }]],
  noImage: [["rect", { x: 3, y: 5, width: 18, height: 14, rx: 1 }], ["path", { d: "m4 3 16 18" }]],
};

export function icon(name) {
  const svg = document.createElementNS(NS, "svg");
  for (const [k, v] of Object.entries({ viewBox: "0 0 24 24", class: `icon icon-${name}`, "aria-hidden": "true", focusable: "false" })) svg.setAttribute(k, v);
  for (const [tag, props] of SHAPES[name]) {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(props)) el.setAttribute(k, v);
    svg.append(el);
  }
  return svg;
}

// Group 9 deck for Google Slides, in the style of the instructor's sample talk (grey band with
// the title, blue headings, red highlights and arrows). Brik's part (evaluation and
// benchmarks, results, conclusions) is filled from docs/experiments/; the other parts carry
// their headings and a red TODO for the teammates.
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(
  "/home/autobrik/.claude/skills/synced/2f4b1522-e190-46a6-b232-de46271170c6_3b578dd8-f677-4619-bee4-80cbc41f733c/pptx/scripts/apply_theme.js"
);

const DOCS = "/home/autobrik/Projects/master/ecse-552-project/docs";
const FIG = `${DOCS}/presentation/figures`;
const REP = `${DOCS}/report/figures`;
const GIF = `${DOCS}/presentation/gifs`;
const OUT = `${DOCS}/presentation/group9_slides.pptx`;

const THEME = {
  name: "ECSE 552 Group 9",
  headFontFace: "Arial",
  bodyFontFace: "Arial",
  colors: {
    dk1: "1A1A1A", lt1: "FFFFFF", dk2: "7F7F7F", lt2: "D9D9D9",
    accent1: "0000FF", // headings, as in the sample talk
    accent2: "FF0000", // highlights, arrows to fixes, TODO
    accent3: "2A78D6", // (a) source only, as in the report figures
    accent4: "EB6834", // (e) augmentation
    accent5: "7C4DBD", // (b) unadapted IDM
    accent6: "1BAF7A", // (d) oracle
    hlink: "0000FF", folHlink: "7C4DBD",
  },
};
const HEX = { a: "2A78D6", e: "EB6834", b: "7C4DBD", c: "E87BA4", d: "1BAF7A", grid: "E4E3DD",
  head: "1F86DE", row1: "D6E2F5", row2: "ECF1FA", tint: "F2F2F2", line: "BFBFBF" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Learning to Manipulate a New Object from Action-Free Videos";
pres.author = "ECSE 552 Group 9";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333;
const B1 = "Brik: motivation and problem", G = "Gonzalo: data and method", M = "Myriam: adapting the IDM", Z = "Zheng: benchmarks and results", B2 = "Brik: conclusions";

pres.defineSlideMaster({
  title: "TITLE",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.3, w: 11.7, h: 1.7,
      fontSize: 40, bold: true, color: C.text2, align: "center", valign: "bottom", margin: 0 },
      text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.25, w: 11.7, h: 1.4,
      fontSize: 20, color: C.text1, align: "center", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "BAND",
  background: { color: "FFFFFF" },
  objects: [
    { rect: { x: 0, y: 0, w: W, h: 1.0, fill: { color: C.background2 } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.4, y: 0.08, w: 12.53, h: 0.84,
      fontSize: 34, bold: true, color: C.text2, align: "center", valign: "middle", margin: 0 },
      text: "" } },
  ],
  slideNumber: { x: 12.23, y: 7.05, w: 0.7, h: 0.3, fontSize: 10, color: C.text2, align: "right" },
});

function band(section, title) {
  const s = pres.addSlide({ masterName: "BAND", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
const hl = (text) => ({ text, options: { color: C.accent1 } }); // key number in blue
const red = (text) => ({ text, options: { color: C.accent2 } });
const GT = (o = {}) => [{ text: "G", options: o }, { text: "T", options: { ...o, subscript: true } }];
function message(s, runs, y = 1.22) {
  s.addText(runs.map((r) => (typeof r === "string" ? { text: r } : r)), { x: 0.6, y, w: 12.13,
    h: 0.62, fontSize: 22, color: C.text1, valign: "middle", margin: 0, isTextBox: true,
    objectName: "Main message" });
}
function heading(s, text, x, y, w, size = 22) {
  s.addText(text, { x, y, w, h: 0.45, fontSize: size, color: C.accent1, margin: 0,
    valign: "middle", isTextBox: true, objectName: `Heading ${text}` });
}
function bullets(items, size = 16, gap = 8) {
  return items.map((t, i) => {
    const runs = (Array.isArray(t) ? t : [t]).map((r) => (typeof r === "string" ? { text: r } : r));
    return runs.map((r, j) => ({ text: r.text, options: { ...(r.options || {}),
      ...(j === 0 ? { bullet: { indent: 16 } } : {}),
      ...(j === runs.length - 1 && i < items.length - 1 ? { breakLine: true } : {}),
      fontSize: size, paraSpaceAfter: gap } }));
  }).flat();
}
function source(s, text) {
  s.addText(text, { x: 0.6, y: 7.05, w: 11.3, h: 0.3, fontSize: 10, color: C.text2, margin: 0,
    isTextBox: true, objectName: "Source" });
}
function img(s, path, x, y, w, aspect, alt, name) {
  s.addImage({ path, x, y, w, h: w / aspect, altText: alt, objectName: name });
  return y + w / aspect;
}
function arrow(s, x, y, w, h, color = C.accent1) {
  s.addShape(pres.shapes.LINE, { x, y, w, h, line: { color, width: 1.75, endArrowType: "triangle" },
    objectName: "Arrow" });
}

// A teammate's slide: the sample talk's headings, each with what it should contain.
function todoSlide(section, title, blocks, presenter = "to confirm") {
  const s = band(section, title);
  let y = 1.35;
  const per = Math.min(1.55, 5.4 / blocks.length);
  for (const [head, what] of blocks) {
    if (head) heading(s, head, 0.6, y, 12.13);
    s.addText(`TODO: ${what}`, { x: 0.95, y: y + (head ? 0.5 : 0), w: 11.78, h: per - 0.6,
      fontSize: 16, color: C.accent2, valign: "top", margin: 0, isTextBox: true,
      objectName: `TODO ${head || title}` });
    y += per;
  }
  s.addNotes(`Presenter: ${presenter}. Reference: docs/presentation/main.tex and docs/guidelines.md.`);
  return s;
}


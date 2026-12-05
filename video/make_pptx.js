// Build slides.pptx from the Beamer slides, so they open as a real slideshow in
// PowerPoint or Keynote. Each slide is a full-screen 1920x1080 picture of the matching
// PDF page, and its speaker notes are that slide's lines from script.md.
//
// Usage:  node make_pptx.js <folder with slide01.png ... slide11.png>
// (render the PNGs from slides.pdf first; any PDF-to-PNG tool works)
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const pngDir = process.argv[2];
if (!pngDir) throw new Error("usage: node make_pptx.js <png folder>");
const pngs = fs.readdirSync(pngDir).filter((f) => /^slide\d+\.png$/.test(f)).sort();

// Speaker notes: split script.md at the "### Slide N" headings.
const script = fs.readFileSync(path.join(__dirname, "script.md"), "utf8").split("## How to record")[0];
const notes = {};
for (const block of script.split(/^### /m).slice(1)) {
  const n = parseInt(block.match(/^Slide (\d+)/)[1], 10);
  notes[n] = block
    .replace(/^---\s*$/gm, "")
    .replace(/\*\*/g, "")
    .replace(/\*\(([^)]*)\)\*/g, "($1)")
    .trim();
}

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in, same 16:9 shape as the Beamer slides
pres.title = "How Many Training Notes?";
pres.author = "Maanas Goel, Advit Ranawade";
pres.subject = "ESE 5420 final project video";

pngs.forEach((file, i) => {
  const slide = pres.addSlide();
  slide.addImage({
    path: path.join(pngDir, file),
    x: 0, y: 0, w: 10, h: 5.625,
    altText: `Slide ${i + 1} of the ESE 5420 project talk`,
  });
  if (notes[i + 1]) slide.addNotes(notes[i + 1]);
});

pres.writeFile({ fileName: path.join(__dirname, "slides.pptx") }).then((f) => console.log("wrote", f));

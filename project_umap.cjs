const { UMAP } = require("umap-js");
const fs = require("node:fs");

let state = 20261213;
function random() {
  state = (state + 0x6d2b79f5) | 0;
  let value = Math.imul(state ^ (state >>> 15), state | 1);
  value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
  return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
}

const source = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const model = new UMAP({ nComponents: 2, nNeighbors: 15, minDist: 0.2, nEpochs: 400, random });
const coordinates = model.fit(source.map(record => record.features));
const csv = ["item,exit,umap1,umap2"];
for (let i = 0; i < coordinates.length; i += 1) {
  csv.push([source[i].item, source[i].exit, ...coordinates[i]].join(","));
}
fs.writeFileSync(process.argv[3], csv.join("\n") + "\n");

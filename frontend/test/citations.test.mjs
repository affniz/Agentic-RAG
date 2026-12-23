// Runs the real component through Vite, so no extra test dependency is needed: npm test
import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { createServer } from "vite";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";

let vite, ui;
before(async () => {
  vite = await createServer({ server: { middlewareMode: true, hmr: false, ws: false }, appType: "custom", logLevel: "error",
    optimizeDeps: { noDiscovery: true } });
  ui = await vite.ssrLoadModule("/src/components.tsx");
});
after(() => vite.close());

const render = (text) => renderToStaticMarkup(createElement(ui.Answer, {
  turn: { role: "assistant", text, steps: [], citations: [], usage: null, cost_usd: null, seconds: null, stop: null },
  onCite: () => {},
}));

test("citations of names with brackets become buttons", () => {
  const text = "Budget [plan [1AbCdefg].md#0], see [see [a.md#1]] and [b.md#2, plan [x].md#3].";
  assert.deepEqual(ui.citationOrder(text).map((c) => `${c.source}|${c.index}`),
    ["plan [1AbCdefg].md|0", "a.md|1", "b.md|2", "plan [x].md|3"]);
  const html = render(text);
  assert.match(html, /title="plan \[1AbCdefg\]\.md #0"/);
  assert.match(html, /title="plan \[x\]\.md #3"/);
  assert.doesNotMatch(html, /cite:/);
});

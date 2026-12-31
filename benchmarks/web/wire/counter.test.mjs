import test from "node:test";
import assert from "node:assert/strict";
import { once } from "node:events";
import { connect } from "node:http2";
import { connect as tcp, createServer } from "node:net";
import { setTimeout as wait } from "node:timers/promises";
import { resource } from "../transport.mjs";
import { channel, testOrigin, totals } from "./counter.mjs";
import { measured } from "./collect.mjs";
import { arm, labels, order } from "./design.mjs";
import { checkHost, controls, sources, summary } from "./report.mjs";

const same = assert.deepEqual;
const traffic = (up, down) => ({ up, down, browserRead: up, originRead: down, browserWritten: down,
  originWritten: up, errors: [], pending: 0 });

test("one fresh launch per arm per source and duplicate AVIF and Kino controls", () => {
  for (const [kind, size] of [["kodak", 24]]) {
    const plan = sources(kind), ids = [...plan.items.keys()];
    same(ids.length, size);
    checkHost(plan.host, plan.host);
    for (const edit of [{ flags: ["different"] }, { shell: "0".repeat(64) }, { playwright: "0" },
      { platform: "" }, { os: "different" }, { node: "different" }, { cpu: "different" }])
      assert.throws(() => checkHost(plan.host, { ...plan.host, ...edit }));
    const visits = order(ids);
    same(visits.length, size * 7);
    same(order(ids.toReversed()), visits);
    for (const id of ids) {
      const row = visits.filter(r => r.scene === id);
      same(row.map(r => r.label).sort(), labels.toSorted());
      for (const name of ["avif", "cached"]) same(row.filter(r => arm(r.label) === name).length, 2);
    }
  }
});

test("charge the whole first connection, new connections and only incremental return traffic", () => {
  const first = [traffic(300, 2000)], last = [traffic(450, 2300), traffic(100, 200)];
  same(totals(first), { upload: 300, download: 2000, both: 2300 });
  same(totals(last, first), { upload: 250, download: 500, both: 750 });
  for (const edit of [v => v.up++, v => v.originRead++, v => v.browserWritten++, v => v.originWritten++,
    v => v.errors.push("browser"), v => v.pending++]) {
    const bad = structuredClone(last);
    edit(bad[0]);
    assert.throws(() => totals(bad, first));
  }
  assert.throws(() => totals([traffic(290, 2300)], first));
  assert.throws(() => totals(first, last));
});

test("cutoffs follow tab closure and precede the next tab and context shutdown", async () => {
  const trace = [], cuts = [];
  const meter = { cutoff() { trace.push("count"); return trace.length; } };
  const b = { newContext: async () => ({ on() {},
    newPage() { trace.push("open"); return { close() { trace.push("closed"); } }; },
    close() { trace.push("end"); },
  }) };
  const observer = async browser => {
    const c = await browser.newContext({});
    for (let i = 0; i < 2; i++) await (await c.newPage()).close();
    await c.close();
  };
  await measured(observer, meter, cuts)(b);
  same(trace, ["open", "closed", "count", "open", "closed", "count", "end"]);
  same(cuts, [3, 6]);
});

test("real loopback HTTP/2 stream counts include TLS and framing on both sides", async () => {
  const host = await testOrigin();
  const meter = await host.open();
  const { endpoint } = meter;
  const chunk = Buffer.alloc(96 * 1024, 17);
  endpoint.routes.set("/", resource("application/octet-stream", chunk, false));
  const url = new URL(endpoint.url);
  same(url.hostname, "127.0.0.1");
  // This ephemeral, self-signed test origin has no credentials or user data.
  const client = connect(url, { rejectUnauthorized: false });
  try {
    let previous = [];
    for (let i = 0; i < 2; ++i) {
      const req = client.request({ ":path": "/" });
      const chunks = [];
      req.on("data", c => chunks.push(c));
      req.end();
      await once(req, "end");
      same(Buffer.concat(chunks), chunk);
      same(client.alpnProtocol, "h2");
      const { settled, sockets, requests } = await meter.cutoff();
      assert(settled);
      same(requests.length, i + 1);
      const { upload, download } = totals(sockets, previous);
      assert(upload > 0 && download > chunk.length);
      previous = sockets;
    }
  } finally { client.destroy(); meter.close(); host.close(); }
});

test("calibration is on absolute directional differences on first visits with strict limits", () => {
  const ids = ["a", "b"];
  const bill = both => ({ upload: 20, download: both - 20, both, document: 50, image: 400, decoder: 0,
    common: 0, body: 450, overhead: both - 450 });
  const cases = new Map(ids.map(id => [id, Object.fromEntries(labels.map(k => [k,
    [bill(arm(k) === "cached" ? 800 : 1000), bill(k === "copy" ? 750 : 650)]]))]));
  const q = summary(ids, cases);
  same(q.calibration, true);
  same([q.repeat.control.avif.ok, q.repeat.control.avif.both.net], [null, 200]);
  same(q.cold.comparisons.avif.wins, 2);
  same(q.cold.byLabel.cached.both, 1600);
  same(q.cold.comparisons.webp.bodySaving, 0);
  cases.get("b").copy[0] = bill(1010);
  same(summary(ids, cases).calibration, false);
  // Errors of opposite sign cannot cancel, either across photos or inside one.
  cases.get("b").copy[0] = bill(1005);
  cases.get("a").copy[0] = bill(995);
  const a = controls([...cases.values()], 0, "avif", "copy");
  same([a.both.net, a.both.absolute, a.ok], [0, 10, false]);
  cases.get("b").copy[0] = bill(1000);
  cases.get("a").copy[0] = bill(1000);
  const x = cases.get("a").again[0];
  x.upload += 4;
  x.download -= 4;
  const k = controls([...cases.values()], 0, "cached", "again");
  same([k.both.absolute, k.upload.absolute, k.download.absolute, k.ok], [0, 4, 4, false]);
});

test("one failed open or cutoff cannot become two visits", async () => {
  for (const fail of ["first", "cutoff", "second"]) {
    let calls = 0, cuts = 0, closed = 0;
    const host = { requests: [] };
    const b = { newContext: async () => ({ on() {},
      async newPage() {
        calls++;
        if (fail === (calls === 1 ? "first" : "second")) throw Error("page");
      },
      close() { closed++; },
    }) };
    const meter = { cutoff() { cuts++; if (fail === "cutoff") throw Error("cutoff"); return {}; } };
    const take = async browser => {
      const c = await browser.newContext({});
      try {
        await c.newPage();
        await c.newPage();
      } finally { await c.close(); }
    };
    const records = [];
    await assert.rejects(measured(take, meter, records)(b, host), /page|cutoff/);
    same([cuts, closed, records.length], [Number(fail !== "first"), 1, Number(fail === "second")]);
  }
});

test("clearing each visit's request view keeps the cumulative origin ledger", async () => {
  const host = { requests: [] }, snapshots = [];
  const meter = { cutoff: () => host.requests.slice() };
  const b = { newContext: async () => ({ on() {}, newPage() {}, close() {} }) };
  const observer = async (browser, local) => {
    const c = await browser.newContext({});
    for (const id of [1, 2]) {
      local.requests.length = 0;
      await c.newPage();
      host.requests.push(id);
      same(local.requests.slice(), [id]);
    }
    await c.close();
  };
  await measured(observer, meter, snapshots)(b, host);
  same(snapshots, [[1], [1, 2]]);
});

test("reject requests outside the metered origin even if the pathname matches", async () => {
  const host = { url: "https://127.0.0.1:5312", requests: [] };
  const b = { newContext: async () => ({ on(name, fn) { same(name, "request"); this.emit = fn; },
    newPage() { return this; }, close() {} }) };
  const run = url => measured(async browser => {
    const c = await browser.newContext({});
    const page = await c.newPage();
    page.emit({ url: () => url });
    await c.close();
  }, {}, [])(b, host);
  for (const url of [host.url + "/image.kino", "blob:" + host.url + "/decoder", "data:,"])
    await run(url);
  for (const url of ["https://127.0.0.1:5313/image.kino", "https://example.org/image.kino",
    "blob:https://example.org/decoder"]) await assert.rejects(run(url), /outside the metered origin/);
});

test("a TCP half-close still passes the complete reverse stream", { timeout: 5000 }, async () => {
  const message = Buffer.alloc(512 * 1024, 23);
  const receiver = createServer({ allowHalfOpen: true }, socket => {
    socket.resume();
    socket.on("end", async () => { await wait(10); socket.end(message); });
  });
  const bind = async server => {
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    return server.address().port;
  };
  const port = await bind(receiver);
  let link;
  const meter = createServer({ allowHalfOpen: true }, client => { link = channel(client, port); });
  const client = tcp({ host: "127.0.0.1", port: await bind(meter) });
  const chunks = [];
  try {
    client.on("data", chunk => chunks.push(chunk));
    client.end("end");
    await once(client, "end");
    same(Buffer.concat(chunks), message);
    const total = totals([link.count()]);
    same([total.upload, total.download], [3, message.length]);
  } finally { client.destroy(); link?.shutdown(); meter.close(); receiver.close(); }
});

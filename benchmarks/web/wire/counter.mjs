// Count opaque bytes in a dedicated local test connection. There is
// no configurable network destination, parsing, capture file or TLS key.
import assert from "node:assert/strict";
import { once } from "node:events";
import { connect, createServer } from "node:net";
import { setTimeout as wait } from "node:timers/promises";
import { origin } from "../transport.mjs";

const same = assert.deepEqual;
const loopback = "127.0.0.1";

export function channel(downstream, port) {
  const upstream = connect({ host: loopback, port, allowHalfOpen: true });
  const errors = [];
  let up = 0, down = 0;
  const shutdown = () => { downstream.destroy(); upstream.destroy(); };
  for (const [socket, name] of [[upstream, "origin"], [downstream, "browser"]]) {
    socket.setNoDelay();
    socket.on("error", () => { errors.push(name); shutdown(); });
  }
  downstream.on("data", chunk => { up += chunk.length; });
  upstream.on("data", chunk => { down += chunk.length; });
  downstream.pipe(upstream);
  upstream.pipe(downstream);
  return { shutdown, count: () => ({
    up, down, browserRead: downstream.bytesRead, browserWritten: downstream.bytesWritten,
    originRead: upstream.bytesRead, originWritten: upstream.bytesWritten,
    pending: upstream.writableLength + downstream.writableLength, errors: errors.slice(),
  }) };
}

export function totals(sockets, previous = []) {
  assert(Array.isArray(sockets) && sockets.length > 0 && sockets.length >= previous.length);
  let upload = 0, download = 0;
  for (const [j, s] of sockets.entries()) {
    for (const x of [s.up, s.down]) assert(Number.isSafeInteger(x) && x >= 0);
    same([s.up, s.up, s.down, s.down, s.pending, s.errors],
      [s.browserRead, s.originWritten, s.originRead, s.browserWritten, 0, []]);
    const prior = previous[j];
    if (prior) assert(s.up >= prior.up && s.down >= prior.down);
    upload += s.up - (prior?.up || 0);
    download += s.down - (prior?.down || 0);
  }
  assert(upload > 0 && download > 0);
  return { upload, download, both: upload + download };
}

export async function testOrigin() {
  const host = await origin();
  const url = new URL(host.url);
  same([url.protocol, url.hostname], ["https:", loopback]);
  const port = Number(url.port);
  assert(port > 0 && port <= 65535);
  async function open() {
    const sockets = [];
    host.requests.length = 0;
    const server = createServer({ allowHalfOpen: true }, socket => sockets.push(channel(socket, port)));
    server.listen(0, loopback);
    await once(server, "listening");
    const count = () => sockets.map(s => s.count());
    async function cutoff() {
      let last = count(), quiet = 0;
      for (let i = 1; i <= 25; ++i) {
        await wait(40);
        const next = count();
        const idle = next.length && next.every(s => !s.pending && !s.errors.length) && JSON.stringify(last) === JSON.stringify(next);
        quiet = idle ? quiet + 1 : 0;
        if (quiet === 2 || i === 25) return {
          settled: quiet === 2, intervals: i, sockets: next, requests: host.requests.slice(),
        };
        last = next;
      }
    }
    function close() {
      server.close();
      for (const s of sockets) s.shutdown();
    }
    return { endpoint: { ...host, url: "https://" + loopback + ":" + server.address().port }, cutoff, close };
  }
  return { open, close: host.close };
}

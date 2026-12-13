import { spawn } from "node:child_process";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { once } from "node:events";
import "./arena-build.mjs";
await import("../dist/arena/rounds.js");
await import("../dist/arena/engine.js");
const dir = mkdtempSync(join(tmpdir(), "arena-test-"));
const port = 18550 + Math.floor(Math.random() * 500);
const file = join(dir, "session.json");
const processForTest = spawn(process.execPath, ["scripts/arena-server.mjs"], {
  env: {
    ...process.env,
    PORT: port,
    ARENA_TEST: "1",
    ARENA_IP: "127.0.0.1",
    ARENA_STATE: file,
  },
  stdio: ["ignore", "pipe", "inherit"],
});
try {
  const output = await once(processForTest.stdout, "data");
  const auth = output[0].toString().match(/host=(\w+)/)[1];
  const { readFileSync } = await import("node:fs");
  const code = JSON.parse(readFileSync(file)).code;
  const origin = "http://127.0.0.1:" + port;
  const call = async (identity, id, action, ok = true) => {
    const res = await fetch(origin + "/arena/api", {
      method: "POST",
      headers: { origin, "Content-Type": "application/json" },
      body: JSON.stringify({ code, ...identity, id, action }),
    });
    const data = await res.json();
    assert.equal(res.ok, ok, JSON.stringify(data).slice(0, 100));
    return data;
  };
  const host = { auth };
  const a = { key: (await call({}, 1, { op: "join", name: "A" })).key };
  const b = { key: (await call({}, 1, { op: "join", name: "B" })).key };
  await call({ code: "bad" }, 1, undefined, false);
  await call(a, 1, { op: "start" }, false);
  assert.ok((await call(host, 4, { op: "launch" })).end);
  await call(host, 4, { op: "reset" });
  assert.match(
    await (await fetch(origin + "/arena/")).text(),
    /data-live="true"/,
  );
  assert.equal((await call(b, 1)).reviews, null);
  for (const { id, seconds } of rounds) {
    assert.equal(seconds, 600);
    await call(host, id, { op: "select", id });
    const values = arena.specs[id - 1].fields.map((f) =>
      f.includes("HTTP") ? "200" : "1",
    );
    const submission = {
      op: "submit",
      values,
      answers: [0, 0, 0],
      reason: "Evidence from our lab",
    };
    await call(a, id, submission, false);
    await call(host, id, { op: "start" });
    if (id === 6) {
      await call(a, id, submission, false);
      await call(a, id, { op: "lock", values: values.slice(0, 3) });
      await call(
        a,
        id,
        { ...submission, values: ["changed", ...values.slice(1)] },
        false,
      );
      await call(b, id, { op: "lock", values: values.slice(0, 3) });
    }
    await Promise.all([call(a, id, submission), call(b, id, submission)]);
    assert.equal((await call(a, id)).runs.length, 1);
    await call(host, id, { op: "pause" });
    await call(a, id, submission, false);
    await call(host, id, { op: "extra" });
    await call(host, id, { op: "start" });
    await call(a, id, submission);
    await call(a, id, submission);
    await call(a, id, submission, false);
    const before = (await call(b, id)).teams[0].points;
    await call(host, id, { op: "freeze" });
    let grade = { op: "grade", team: 0, run: 1, grade: [55, 20, 20] };
    await call(b, id, grade, false);
    await call(host, id, grade);
    assert.equal((await call(b, id)).teams[0].points, before);
    assert.equal((await call(a, id)).runs[1].grade, undefined);
    await call(host, id, { op: "freeze" });
    assert.ok((await call(b, id)).teams[0].total >= 95 * Math.min(9, id));
    await call(host, id, { op: "close" });
    await call(b, id, submission, false);
  }
  console.log("12/12 rounds passed with two teams.");
} finally {
  processForTest.kill();
  rmSync(dir, { recursive: true, force: true });
}

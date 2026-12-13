// Local integration test. Install @electric-sql/pglite in a separate test directory and set NODE_PATH to its node_modules.
const { PGlite } = require("@electric-sql/pglite"),
  fs = require("fs"),
  assert = require("node:assert/strict");
(async () => {
  await import("./arena-build.mjs");
  await import("../dist/arena/rounds.js");
  await import("../dist/arena/engine.js");
  const db = new PGlite();
  await db.exec("create role anon;create role authenticated;");
  const sql = fs.readFileSync("supabase/arena.sql", "utf8");
  const res = await db.exec(sql);
  const key = res.at(-1).rows[0].private_instructor_code;
  await db.exec("set role anon");
  await assert.rejects(db.query("select secret from ml_arena.owner_key"));
  let room,
    id = 1;
  const call = async (k, op, extra = {}) =>
    (
      await db.query("select public.ml_arena_v2($1) as data", [
        { key: k, id, room, action: op ? { op, ...extra } : null },
      ])
    ).rows[0].data;
  const users = Array.from({ length: 80 }, () =>
    crypto.randomUUID().replaceAll("-", ""),
  );
  const teams = users.slice(0, 40);
  const batch = (arr, fn) => Promise.all(arr.map(fn));
  const me = teams[0];
  await assert.rejects(call(me, "create"));
  room = (await call(key, "create")).room;
  assert.equal((await call(key, "latest")).room, room);
  await batch(teams, (t, i) => call(t, "join", { name: "Team " + i }));
  await assert.rejects(call(me, "start"));
  const fixtures = [
    ["42", "0", "1", "fare"],
    ["1", ".81", "same IDs"],
    ["0.1", "50", "40", "convergence"],
    ["2", "5", "balanced"],
    [".7", ".5", ".9", ".6", "forest", "path"],
    ["SVM", ".8", ".04", ".8"],
    ["20", "10", "3", "noise"],
    [".08", ".05", ".04", ".05", "PCA"],
    ["falling", "rising", "stop", "lower validation"],
    ["15", "10", "8", "12", "frozen then original", "district 10"],
    [".6", ".8", ".6", ".7", "fixed"],
    [".82", ".82", "200", "422", "success"],
  ];
  const expected = [
    [0, 0, 1],
    [0, 1, 2],
    [1, 2, 0],
    [1, 1, 0],
    [2, 2, 1],
    [2, 0, 2],
    [0, 0, 1],
    [0, 1, 0],
    [1, 1, 0],
    [3, 2, 0],
    [0, 1, 2],
    [0, 1, 2],
  ];
  for (const round of rounds) {
    await call(key, "select", { id: round.id });
    id = round.id;
    await call(key, "predict");
    await batch(users, (t, i) => call(t, "vote", { vote: i % 2 }));
    const voted = await call(key);
    assert.deepEqual(voted.poll.slice(0, 2), [40, 40]);
    await call(key, "start");
    await call(key, "freeze");
    const values = fixtures[id - 1],
      answers = expected[id - 1];
    const local = arena.fresh();
    const apply = (op, args = {}) =>
      arena.apply(local, { op, id, ...args }, true, me);
    apply("select");
    apply("join", { name: "demo" });
    apply("start");
    const submission = { values, answers, reason: "Evidence" };
    if (id === 6) {
      await assert.rejects(call(me, "submit", submission));
      const lock = { values: values.slice(0, 3) };
      apply("lock", lock);
      await batch(teams, (t) => call(t, "lock", lock));
    }
    apply("submit", submission);
    assert.equal(arena.view(local, id, true, me).teams[0].points, 100);
    for (let run = 0; run < 3; run++) {
      const responses = await batch(teams, (t) =>
        call(t, "submit", submission),
      );
      assert.ok(
        responses.every(
          (r) =>
            r.reviews === null &&
            r.scores.filter((x) => x[1] === id).every((x) => !x[2].length),
        ),
      );
    }
    await assert.rejects(call(me, "submit", submission));
    await assert.rejects(
      call(me, "grade", { team: 0, run: 0, grade: [0, 0, 0] }),
    );
    await call(key, "grade", { team: 0, run: 0, grade: [0, 0, 0] });
    const result = await call(key, "debrief");
    assert.equal(result.frozen, false);
    assert.equal(Object.keys(result.reviews).length, 40);
    for (const runs of Object.values(result.reviews))
      assert.deepEqual(runs[2].grade, [60, 20, 20]);
    assert.deepEqual(result.reviews[0][0].grade, [0, 0, 0]);
    await assert.rejects(call(me, "submit", submission));
    console.log("Round", id, "OK");
  }
  await db.close();
})().catch((err) => {
  console.error(err.message, err.where);
  process.exit(1);
});

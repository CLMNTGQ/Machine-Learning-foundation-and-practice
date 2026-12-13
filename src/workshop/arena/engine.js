// One submission is a snapshot of the lab results. Only the instructor awards points.
globalThis.arena = (() => {
  const specs = [
    [
      "Rule vs Tree",
      "Titanic",
      "Passenger ID|Rule prediction|Tree prediction|Decisive feature and split",
    ],
    [
      "Catch the Leak",
      "Titanic",
      "Average precision with leakage|Average precision without leakage|How did you keep validation rows identical?",
    ],
    [
      "Find the Right Step",
      "California Housing",
      "Learning rate|Validation MAE ($)|Baseline MAE ($)|What do the three curves show?",
    ],
    [
      "Catch the Fraud",
      "FinBench CF1",
      "Frauds in default top 20|Frauds in balanced top 20|Which queue would you use?",
    ],
    [
      "Tree Tournament",
      "Titanic",
      "Shallow tree AP|Full tree AP|Forest AP|Boosting AP|Chosen model|One passenger’s path through the shallow tree",
    ],
    [
      "Lock Your Model",
      "Wine",
      "Candidate and settings|CV mean balanced accuracy|CV standard deviation|Held-out balanced accuracy",
    ],
    [
      "Beyond the Clusters",
      "Wine",
      "Noise count at ε = 0.30|Noise count at ε = 0.50|Noise count at ε = 0.70|How do the two assignment plots differ?",
    ],
    [
      "Rank the Anomalies",
      "Wine · FinBench CF1",
      "PCA precision@100|Isolation Forest precision@100|PCA average precision|Isolation Forest average precision|Preferred queue",
    ],
    [
      "Break the Plateau",
      "California Housing",
      "Training curve trend|Validation curve trend|One change to try|Expected curve and direction",
    ],
    [
      "Test the Transfer",
      "California Housing",
      "25 labels · original MAE ($)|25 labels · frozen MAE ($)|100 labels · original MAE ($)|100 labels · frozen MAE ($)|Choice at each budget|District ID and divergent predictions",
    ],
    [
      "Audit the Gap",
      "Adult Census v2",
      "Female TPR before|Male TPR before|Female TPR after|Male TPR after|Which rows did you keep fixed?",
    ],
    [
      "Ship the Pipeline",
      "Titanic",
      "Notebook score|API score for the same row|Null age · HTTP status|Nonnumeric fare · HTTP status|Test evidence or failure diagnosis",
    ],
  ].map(([title, dataset, fields]) => ({
    title,
    dataset,
    fields: fields.split("|"),
  }));
  const fresh = () => ({
    teams: [],
    current: 1,
    rounds: rounds.map((r) => ({
      end: 0,
      left: r.seconds * 1000,
      total: r.seconds * 1000,
      entries: {},
      locks: {},
      frozen: null,
    })),
  });
  const left = (r) => Math.max(0, r.end ? r.end - Date.now() : r.left);
  const score = (e) => e?.grade?.reduce((a, b) => a + b, 0) ?? null;
  const best = (runs) =>
    runs?.reduce(
      (b, e) => ((score(e) ?? -1) >= (score(b) ?? -1) ? e : b),
      null,
    );
  function check(ok, msg = "Invalid request") {
    if (!ok) throw Error(msg);
  }
  function clean(v, max = 400) {
    check(
      typeof v === "string" && v.trim() && v.length <= max,
      "Complete each field within its limit.",
    );
    return v.trim();
  }
  function validate(i, f, v) {
    const text = clean(v),
      n = Number(text);
    const field = specs[i - 1].fields[f];
    if (
      /precision| AP$|TPR|balanced accuracy|standard deviation|score/i.test(
        field,
      )
    )
      check(n >= 0 && n <= 1, "Enter scores as decimals from 0 to 1.");
    if (/MAE|Learning rate/.test(field))
      check(
        Number.isFinite(n) && n >= 0 && (!field.includes("rate") || n > 0),
        "Invalid numeric value.",
      );
    if (/count|Frauds/.test(field))
      check(
        Number.isInteger(n) && n >= 0 && n <= (i === 4 ? 20 : 178),
        "Invalid count.",
      );
    if (field.includes("HTTP"))
      check(
        Number.isInteger(n) && n >= 100 && n <= 599,
        "Enter HTTP status codes.",
      );
    return text;
  }
  function apply(s, a, host, who) {
    const r = s.rounds[a.id - 1],
      spec = specs[a.id - 1];
    check(Number.isInteger(a.id) && r);
    if (a.op === "join") {
      const name = clean(a.name, 20);
      check(
        s.teams.length < 60 &&
          !s.teams.some(
            (t) => t.name.toLowerCase() === name.toLowerCase() || t.key === who,
          ),
        "Choose a different name or use your existing team.",
      );
      s.teams.push({ name, key: who });
      return;
    }
    if (a.op === "lock" || a.op === "submit") {
      const t = s.teams.findIndex((x) => x.key === who);
      check(
        t >= 0 && s.current === a.id && r.end && left(r) > 0,
        "Join an active round first.",
      );
      check(Array.isArray(a.values));
      if (a.op === "lock") {
        check(a.id === 6 && !r.locks[t] && a.values.length === 3);
        r.locks[t] = a.values.map((v, f) => validate(6, f, v));
        return;
      }
      check(a.values.length === spec.fields.length);
      const values = a.values.map((v, f) => validate(a.id, f, v));
      if (a.id === 6)
        check(
          r.locks[t]?.every((v, f) => v === values[f]),
          "Lock your candidate before the held-out test.",
        );
      const runs = (r.entries[t] ??= []);
      check(runs.length < 3, "Three attempts already used.");
      runs.push({ values, reason: clean(a.reason, 800), time: Date.now() });
      return;
    }
    check(host, "Instructor access required.");
    switch (a.op) {
      case "launch":
      case "select": {
        if (s.current !== a.id) {
          const prev = s.rounds[s.current - 1];
          prev.left = left(prev);
          prev.end = 0;
          s.current = a.id;
        }
        if (a.op === "launch" && left(r) > 0 && !r.end)
          r.end = Date.now() + r.left;
        break;
      }
      case "start":
        check(a.id === s.current && left(r) > 0 && !r.end);
        r.end = Date.now() + r.left;
        break;
      case "pause":
        r.left = left(r);
        r.end = 0;
        break;
      case "extra":
        if (r.end && left(r)) r.end += 120000;
        else {
          r.left = left(r) + 120000;
          r.end = 0;
        }
        r.total += 120000;
        break;
      case "close":
        r.left = r.end = 0;
        break;
      case "reset":
        r.left = r.total = rounds[a.id - 1].seconds * 1000;
        r.end = 0;
        break;
      case "freeze":
        r.frozen = r.frozen ? null : structuredClone(r.entries);
        break;
      case "grade": {
        const e = r.entries[a.team]?.[a.run];
        check(
          Number.isInteger(a.team) &&
            Number.isInteger(a.run) &&
            e &&
            Array.isArray(a.grade) &&
            a.grade.length === 3 &&
            a.grade.every(
              (v, i) => Number.isInteger(v) && v >= 0 && v <= [60, 20, 20][i],
            ),
        );
        e.grade = a.grade;
        break;
      }
      default:
        throw Error("Unknown action");
    }
  }
  function view(s, id, host, who) {
    const r = s.rounds[id - 1],
      me = s.teams.findIndex((t) => t.key === who);
    const teams = s.teams.map((t, i) => {
      const runs = (r.frozen || r.entries)[i] || [],
        points = score(best(runs));
      const total = s.rounds.reduce(
        (sum, x) => sum + (score(best((x.frozen || x.entries)[i])) || 0),
        0,
      );
      return { i, name: t.name, points, total, attempts: runs.length };
    });
    return {
      id,
      current: s.current,
      teams,
      host,
      me,
      now: Date.now(),
      end: r.end,
      left: r.left,
      total: r.total,
      frozen: !!r.frozen,
      lock: r.locks[me],
      runs: (r.entries[me] || []).map((e) => ({
        ...e,
        grade: r.frozen ? undefined : e.grade,
      })),
      reviews: host ? r.entries : null,
    };
  }
  return { specs, fresh, apply, view, score, left };
})();

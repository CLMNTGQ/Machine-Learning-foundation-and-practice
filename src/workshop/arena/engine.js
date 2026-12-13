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
  // Each check compares reported evidence with a decision, then checks two concepts.
  // Free-form notebook evidence remains available for instructor review.
  const quizzes = [
    [
      "70|30|0|100",
      "Which passenger changes class?",
      "0 → 1|1 → 0",
      "Which metric counts recovered survivors?|Recall|Accuracy|Specificity",
      "Where should the split be learned?|Validation|Training|Test",
      0,
      1,
    ],
    [
      "Yes|No|Unsure",
      "Which AP is higher?",
      "Leaky|Clean|Tie",
      "Which rows fit the imputer?|All|Training|Validation",
      "Which column gives away the answer?|fare|pclass|survived",
      1,
      2,
    ],
    [
      "Overshoot the ceiling|Stay below it|Always match it",
      "Which MAE is lower?",
      "My run|Linear baseline|Tie",
      "Which rate diverges here?|0.01|0.1|1.1",
      "How is MAE expressed after conversion?|Dollars|Squared dollars|Percent",
      2,
      0,
    ],
    [
      "0|10|990|1,000",
      "Which queue catches more frauds?",
      "Default|Balanced|Tie",
      "Two more frauds in 20 change precision by…|2 percentage points|10 percentage points|20 percentage points",
      "Recall divides hits by…|All actual frauds|20|All payments",
      1,
      0,
    ],
    [
      "Sex|Class|Age|Fare|Other",
      "Which has the highest validation AP?",
      "Shallow|Full|Forest|Boosting",
      "What follows a path through a tree?|A weight vector|An average of scores|Successive feature tests",
      "A large positive train minus validation gap suggests…|Underfitting|Overfitting|Perfect calibration",
      2,
      1,
    ],
    [
      "Always|It can change|Never",
      "How does test accuracy compare to the fold mean?",
      "Higher|Lower|Equal",
      "What describes fold variability?|Standard deviation|Test accuracy|Mean",
      "When should the test set influence selection?|Every fold|After every run|Never",
      0,
      2,
    ],
    [
      "Alcohol|Proline|Neither",
      "Noise at 0.70 compared with 0.30",
      "Less|Same|More",
      "What label denotes DBSCAN noise in sklearn?|-1|0|1",
      "Which method assigns every point here?|DBSCAN|K-means|Neither",
      0,
      1,
    ],
    [
      "Flag|Do not flag|Need context",
      "Which queue leads at 100?",
      "PCA|Isolation Forest|Tie",
      "What does precision at 100 measure?|Share of all frauds found|Frauds among the first 100 divided by 100|Average rank",
      "Can AP rank the queues differently?|Yes|No|Only for ties",
      1,
      0,
    ],
    [
      "Continue|Stop and investigate|Unsure",
      "Training falls and validation rises. Which curve warns of poor generalization?",
      "Training|Validation|Neither",
      "Which setting takes smaller Adam steps, all else equal?|1e-3|1e-6|Identical",
      "Why invert target scaling?|Report MAE in dollars|Increase sample size|Remove outliers",
      1,
      0,
    ],
    [
      "Original both|Frozen both|Original then frozen|Frozen then original",
      "Lower MAE at 25 and 100 labels, respectively (prefer original on ties)",
      "Original / original|Frozen / frozen|Original / frozen|Frozen / original",
      "Where is the target scaler fitted?|Northern source|Southern validation|Southern training subset",
      "What stays frozen?|Northern network weights|Ridge coefficients|Target labels",
      2,
      0,
    ],
    [
      "Yes|No|Unsure",
      "How did the absolute TPR gap change?",
      "Shrank|Grew|Unchanged",
      "What is the TPR denominator?|Entire group|Actual positives in group|Predicted positives",
      "Can other features proxy for recorded sex?|Never|Only if identical|Yes",
      1,
      2,
    ],
    [
      "Accept both|Reject both|Accept null age only|Accept text fare only",
      "Did all three tests pass (score tolerance 0.000001)?",
      "Yes|No",
      "Which status for nonnumeric fare in this lab?|200|422|500",
      "What checks prediction parity?|HTTP success|Service uptime|Compare scores on the same row",
      1,
      2,
    ],
  ].map(([vote, label, options, method, why, m, w]) => ({
    vote: vote.split("|"),
    questions: [
      [label, ...options.split("|")],
      method.split("|"),
      why.split("|"),
    ],
    m,
    w,
  }));
  function autoGrade(id, v, answers) {
    const q = quizzes[id - 1];
    check(
      Array.isArray(answers) &&
        answers.length === 3 &&
        answers.every(
          (a, i) =>
            Number.isInteger(a) && a >= 0 && a < q.questions[i].length - 1,
        ),
      "Answer all three checks.",
    );
    const [a, b, c, d] = v.map(Number);
    const higher = (x, y) => (Math.abs(x - y) < 1e-10 ? 2 : x > y ? 0 : 1);
    let choice;
    switch (id) {
      case 1:
        check(
          [0, 1].includes(b) && [0, 1].includes(c),
          "Use 0 or 1 for both predictions.",
        );
        choice = b === c ? -1 : b;
        break;
      case 2:
        choice = higher(a, b);
        break;
      case 3:
        choice = [0.01, 0.1].includes(a) ? higher(c, b) : -1;
        break;
      case 4:
        choice = higher(a, b);
        break;
      case 5:
        choice = +v[answers[0]] === Math.max(a, b, c, d) ? answers[0] : -1;
        break;
      case 6:
        choice = higher(d, b);
        break;
      case 7:
        choice = a >= b && b >= c ? (a === c ? 1 : 0) : -1;
        break;
      case 8:
        choice = [a, b].every(
          (n) => Math.abs(n * 100 - Math.round(n * 100)) < 1e-8,
        )
          ? higher(a, b)
          : -1;
        break;
      case 9:
        choice = 1;
        break;
      case 10:
        choice = a <= b ? (c <= d ? 0 : 2) : c <= d ? 3 : 1;
        break;
      case 11:
        choice = higher(Math.abs(a - b), Math.abs(c - d));
        break;
      case 12:
        choice = Math.abs(a - b) <= 1e-6 && c === 200 && d === 422 ? 0 : 1;
        break;
    }
    return [
      choice === answers[0] ? 60 : 0,
      q.m === answers[1] ? 20 : 0,
      q.w === answers[2] ? 20 : 0,
    ];
  }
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
    if (a.op === "vote") {
      const t = s.teams.findIndex((x) => x.key === who);
      check(
        who &&
          s.current === a.id &&
          r.phase === "predict" &&
          Number.isInteger(a.vote) &&
          quizzes[a.id - 1].vote[a.vote],
        "Voting closed",
      );
      const voters = (r.votes ??= {});
      check(
        Object.hasOwn(voters, who) || Object.keys(voters).length < 120,
        "Voting capacity reached",
      );
      voters[who] = a.vote;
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
      const grade = autoGrade(a.id, values, a.answers);
      runs.push({
        values,
        answers: a.answers,
        grade,
        reason: clean(a.reason, 800),
        time: Date.now(),
      });
      return;
    }
    check(host, "Instructor access required.");
    switch (a.op) {
      case "predict":
      case "debrief":
        check(s.current === a.id);
        r.left = left(r);
        r.end = 0;
        r.phase = a.op;
        if (a.op === "debrief") r.frozen = null;
        break;
      case "launch":
        r.phase = "challenge";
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
        r.phase = "challenge";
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
      const history = s.rounds.map((x) =>
        score(best((x.frozen || x.entries)[i])),
      );
      const total = history
        .filter((n) => n !== null)
        .sort((a, b) => b - a)
        .slice(0, 9)
        .reduce((a, b) => a + b, 0);
      const improved = runs.length > 1 && points > score(runs[0]);
      return {
        i,
        name: t.name,
        points,
        total,
        attempts: r.entries[i]?.length || 0,
        improved,
        history: host || i === me ? history : undefined,
      };
    });
    const votes = Object.values(r.votes || {});
    return {
      id,
      current: s.current,
      teams,
      host,
      me,
      phase: r.phase || "challenge",
      vote: r.votes?.[who],
      poll: quizzes[id - 1].vote.map(
        (_, i) => votes.filter((x) => x === i).length,
      ),
      now: Date.now(),
      end: r.end,
      left: r.left,
      total: r.total,
      frozen: !!r.frozen,
      lock: r.locks[me],
      runs: (r.entries[me] || []).map((e) => ({
        grade: r.frozen ? undefined : e.grade,
      })),
      reviews: host ? r.entries : null,
    };
  }
  return { quizzes, specs, fresh, apply, view, score, left };
})();

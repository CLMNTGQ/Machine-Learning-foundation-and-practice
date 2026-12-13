// Invitations contain only the public project reference, publishable key and room ID.
globalThis.cloud = (() => {
  const params = new URLSearchParams(location.hash.slice(1));
  const project = {
    ref: "puyyfpvabsizmksbzflw",
    api: "sb_publishable_goe2Lko0SrdUHvuw7PyK7Q_nLSXSVgM",
  };
  const guest = params.has("class");
  const saved = () => JSON.parse(localStorage.getItem("arena-project") || "{}");
  const valid = (cfg) =>
    /^[a-z0-9]{20}$/.test(cfg.ref || "") &&
    /^sb_publishable_[a-zA-Z0-9_-]{12,120}$/.test(cfg.api || "");
  let config = guest ? { ...project, room: params.get("class") } : null;
  let cached, key;
  const link = () =>
    location.origin +
    location.pathname +
    "?v=2#" +
    new URLSearchParams({ class: config.room });
  const active = () => !!config;
  function stop() {
    sessionStorage.removeItem("arena-teacher");
    location.replace(location.pathname + "?chapter=" + id);
  }
  function configure() {
    const last = saved();
    dialog(
      "Supabase classroom",
      `<p>Scores stay online when you close the tab. Keep the instructor code off the projector.</p>
   <details><summary>Where is my instructor code?</summary><p>Open the <a target="_blank" rel="noopener" href="https://supabase.com/dashboard/project/puyyfpvabsizmksbzflw/sql/new">project SQL Editor ↗</a> and run this read-only query.</p>
   <code>select secret from ml_arena.owner_key</code>
   <button class="btn" onclick="navigator.clipboard.writeText('select secret from ml_arena.owner_key').then(()=>this.textContent='Copied')">Copy query</button></details>
   <label>Private instructor code<input class="field" id="secret" type="password" autocomplete="off" placeholder="Private code"></label>
   <label>Class ID · leave blank to resume the latest<input class="field" id="resume" value="${esc(last.room || "")}"></label>
   <p role="alert" id="cloud-error" class="orange"></p>
   <div class="controls"><button class="btn primary" onclick="cloud.start(false)">Create class</button><button class="btn" onclick="cloud.start(true)">Resume class</button></div>`,
    );
  }
  async function start(resume, restore = false) {
    if (busy) return;
    const cfg = {
      ...project,
      room: restore
        ? saved().room
        : resume
          ? $("resume").value.trim() || null
          : null,
    };
    const secret = restore
      ? sessionStorage.getItem("arena-teacher")
      : $("secret").value.trim();
    busy = true;
    try {
      if (
        !valid(cfg) ||
        !/^([a-f0-9-]{36})$/.test(secret) ||
        (resume && cfg.room && !/^[a-f0-9-]{36}$/.test(cfg.room))
      )
        throw Error("Check the instructor code and class ID.");
      key = secret;
      config = cfg;
      cached = null;
      const result = await request(
        id,
        resume ? (cfg.room ? null : { op: "latest" }) : { op: "create" },
      );
      if (!result.host) throw Error("Invalid instructor code.");
      config.room = result.room;
      localStorage.setItem("arena-project", JSON.stringify(config));
      sessionStorage.setItem("arena-teacher", key);
      busy = false;
      live = true;
      online = true;
      state = null;
      tab = 0;
      sample = false;
      previous = "";
      closeModal();
      await sync(null, true);
      clearInterval(poll);
      poll = setInterval(() => sync(), 2000);
      if (!restore && state) invite();
    } catch (e) {
      config = null;
      cached = null;
      key = null;
      busy = false;
      if (restore) {
        sessionStorage.removeItem("arena-teacher");
        await sync();
        configure();
      }
      if ($("cloud-error")) $("cloud-error").textContent = e.message;
      else msg(e.message);
    }
  }
  async function request(chapter, action) {
    if (!valid(config))
      throw Error("Invalid invitation. Scan the current QR code.");
    if (guest && !key) {
      const label = "arena-cloud-" + config.ref + "-" + config.room;
      key =
        localStorage.getItem(label) || crypto.randomUUID().replaceAll("-", "");
      localStorage.setItem(label, key);
    }
    const response = await fetch(
      "https://" + config.ref + ".supabase.co/rest/v1/rpc/ml_arena_v2",
      {
        method: "POST",
        headers: { apikey: config.api, "Content-Type": "application/json" },
        redirect: "error",
        signal: AbortSignal.timeout(12000),
        body: JSON.stringify({
          payload: {
            room: config.room,
            key,
            id: chapter,
            action,
            revision: cached?.revision,
          },
        }),
      },
    );
    const data = await response.json();
    if (!response.ok) throw Error(data.message || "Check Supabase setup.");
    if (!data.room && cached) return { ...cached, now: Number(data.now) };
    if (
      !rounds[data.id - 1] ||
      !Number.isInteger(data.id) ||
      data.id !== data.current ||
      (!guest && !data.host)
    )
      throw Error("Check the class ID and instructor code.");
    const teams = data.teams.map((t, i) => ({
      name: String(t.name),
      i,
      points: null,
      history: Array(12).fill(null),
      attempts: 0,
    }));
    const runs = [];
    for (const [i, ch, grades, n] of data.scores) {
      if (
        !Number.isInteger(i) ||
        !Number.isInteger(ch) ||
        !teams[i] ||
        !rounds[ch - 1] ||
        !Number.isInteger(n) ||
        n < 0 ||
        n > 3
      )
        throw Error("Invalid scoreboard");
      const points = grades.map((g) => arena.score({ grade: g.map(Number) }));
      const t = teams[i];
      t.history[ch - 1] = points.length ? Math.max(...points) : null;
      if (ch === data.id) {
        t.points = t.history[ch - 1];
        t.attempts = n;
        t.improved = t.points > points[0];
        if (i === data.me)
          for (let j = 0; j < n; j++)
            runs.push({
              grade: data.frozen ? undefined : grades[j]?.map(Number),
            });
      }
    }
    for (const t of teams)
      t.total = t.history
        .filter((x) => x != null)
        .sort((a, b) => b - a)
        .slice(0, 9)
        .reduce((a, b) => a + b, 0);
    if (guest) {
      data.host = false;
      data.reviews = null;
    }
    delete data.scores;
    cached = { ...data, teams, runs, links: [] };
    return cached;
  }
  return {
    guest,
    active,
    request,
    link,
    configure,
    start,
    stop,
    code: () => config.room,
  };
})();

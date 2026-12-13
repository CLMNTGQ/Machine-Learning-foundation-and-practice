const lan = !!document.documentElement.dataset.live;
const guest = !lan && (cloud.guest || classroom.guest);
let online = guest,
  live = lan || guest,
  poll;

const fragment = new URLSearchParams(location.hash.slice(1));
const param = +new URLSearchParams(location.search).get("chapter");
let id = rounds[param - 1] ? param : 1;
const localKey = "ml-arena-v2-session";
const get = (k) => localStorage.getItem("arena-" + k) || "";
const set = (k, v) => localStorage.setItem("arena-" + k, v);
if (fragment.has("host"))
  sessionStorage.setItem("instructor", fragment.get("host"));
if (fragment.has("join")) {
  set("code", fragment.get("join"));
  sessionStorage.removeItem("instructor");
}
if (location.hash && !guest)
  history.replaceState(null, "", location.pathname + location.search);
const auth = sessionStorage.getItem("instructor");
let tab = guest || (lan && !auth) ? 1 : 0,
  all = false,
  offset = 0,
  state,
  busy = false,
  previous = "",
  noticeTimer;
const esc = (x) =>
  String(x)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const team = (t) => '<div class="team">' + esc(t.name) + "</div>";
const spec = () => arena.specs[id - 1];
const round = () => rounds[id - 1];
const num = (n) => String(n).padStart(2, "0");
function msg(t) {
  $("notice").hidden = false;
  $("notice").textContent = t;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => ($("notice").hidden = true), 4200);
}
function closeModal() {
  $("modal").close();
}
function dialog(title, html) {
  $("modal").innerHTML =
    `<div class="stack"><div class="spread"><h2>${title}</h2><button class="square" aria-label="Close" onclick="closeModal()">${ic(6)}</button></div>${html}</div>`;
  $("modal").showModal();
}
const briefText = () =>
  `<div class="stack"><span class="eyebrow">${spec().dataset} · CHALLENGE</span><p class="prompt">${esc(round().prompt)}</p><div class="controls"><a href="${round().lab}" target="_blank" rel="noopener">Lab ${id} ↗</a><a href="https://clmntgq.github.io/Machine-Learning-foundation-and-practice/machine-learning-v2.html#${round().slide}" target="_blank" rel="noopener">Slide ${round().slide} ↗</a></div></div>`;
function brief() {
  dialog(
    spec().title,
    briefText() +
      "<p>Use your results from EXPERIMENT. Prepare one result you can show another team during DEBRIEF.</p>" +
      (online && state.host
        ? ""
        : '<button class="btn primary" onclick="closeModal();go(1)">Open student workspace</button>'),
  );
}
function about() {
  dialog(
    "How scoring works",
    "<p>Use the notebook from this chapter. Submit up to three attempts during the ten-minute challenge. Decision checks award 60 points for interpreting results and 20 each for method and reasoning. The app cannot verify your notebook or grade free text. The instructor can adjust scores. Your best attempt counts and your top nine chapters form your total. Earn Precision at 90 points, Comeback by improving on your first attempt and Consistency with 80 or more in three consecutive chapters. Teams with equal scores share a rank.</p><p>Use team aliases only. Never submit personal data or credentials.</p><p>" +
      (live
        ? "This classroom refreshes every two seconds. Keep your browser data to retain your team."
        : "This is local practice. Scores stay in this browser. Choose Supabase class to save results online. For WebRTC, keep the instructor tab open. Use aliases only.") +
      '</p><p class="note"><a href="LICENSES.txt" target="_blank">Credits</a></p>',
  );
}
async function request(action) {
  if (online && cloud.active()) return cloud.request(id, action);
  if (online) return classroom.request(id, action);
  const key = get(live ? "team" : "practice");
  if (live) {
    const res = await fetch("api", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ auth, code: get("code"), key, action, id }),
    });
    const v = await res.json();
    if (!res.ok) throw Error(v);
    if (v.key) set("team", v.key);
    return v;
  }
  let s = JSON.parse(localStorage.getItem(localKey)) || arena.fresh(),
    who = key || "practice-voter";
  if (s.current !== id) arena.apply(s, { op: "select", id }, true, who);
  if (action?.op === "new") {
    s = arena.fresh();
    s.current = id;
    who = "";
    set("practice", "");
  } else if (action) {
    if (action.op === "join") {
      who = "team" + s.teams.length;
    }
    arena.apply(s, { ...action, id }, true, who);
    if (action.op === "join") set("practice", who);
  }
  localStorage.setItem(localKey, JSON.stringify(s));
  return arena.view(s, id, true, who);
}
const left = () =>
  Math.max(0, state.end ? state.end - Date.now() - offset : state.left);
const running = () => state.current === id && left() > 0 && state.end;
const draftKey = () =>
  [
    online ? "online" : live ? "live" : "local",
    cloud.active()
      ? cloud.code()
      : online
        ? classroom.code()
        : get(live ? "code" : "practice"),
    state.me,
    id,
  ].join(":");
function draft() {
  const f = $("answer");
  if (f && state && f.querySelector("select"))
    sessionStorage.setItem(
      draftKey() + "-checks",
      JSON.stringify([...f.querySelectorAll("select")].map((x) => x.value)),
    );
  if (f && state)
    sessionStorage.setItem(
      draftKey(),
      JSON.stringify(
        [...f.querySelectorAll("input,textarea")].map((e) => e.value),
      ),
    );
}
function change(n) {
  draft();
  id = Number(n);
  if (!live) history.replaceState(null, "", "?chapter=" + id);
  previous = "";
}
let refreshing = false;
async function waitForRefresh() {
  const old = id;
  while (refreshing) await new Promise((resolve) => setTimeout(resolve, 30));
  if (old !== id) {
    msg("Chapter changed. Check the current challenge.");
    return false;
  }
  return true;
}
async function sync(action, force = false) {
  if (action && refreshing && !(await waitForRefresh())) return;
  if (busy) {
    if (action) msg("Still connecting. Please retry in a moment.");
    return;
  }
  if (guest && !cloud.active() && !classroom.ready()) {
    if (action) msg("Reconnecting. Retry once connected.");
    try {
      await classroom.request(id);
    } catch {}
    $("mode").textContent = "CONNECTING";
    return;
  }
  busy = true;
  refreshing = !action;
  try {
    let next = await request(action);
    if (live && next.current !== id) {
      change(next.current);
      next = await request();
    }
    if (
      live &&
      !action &&
      !force &&
      state &&
      tab === 1 &&
      state.id === next.id &&
      state.phase === "challenge" &&
      next.phase === "challenge" &&
      state.me === next.me &&
      state.me >= 0 &&
      JSON.stringify(state.runs) === JSON.stringify(next.runs) &&
      JSON.stringify(state.lock) === JSON.stringify(next.lock)
    ) {
      state = next;
      offset = state.now - Date.now();
      tick();
      $("mode").textContent = cloud.active() ? "SUPABASE" : "CLASSROOM";
      previous = "";
      return;
    }
    const signature = JSON.stringify({ ...next, now: 0, key: 0 });
    if (force || previous !== signature || action) {
      if (!action && state && state.id === id) draft();
      const active = document.activeElement;
      const focused = active?.closest("#answer")
        ? [...$("answer").querySelectorAll("input,textarea,select")].indexOf(
            active,
          )
        : -1;
      const cursor = focused >= 0 ? active.selectionStart : 0;
      previous = signature;
      if (
        guest &&
        (!state || state.phase !== next.phase || state.id !== next.id)
      )
        tab = next.phase === "debrief" ? 0 : 1;
      state = next;
      offset = state.now - Date.now();
      if (action) closeModal();
      if (action?.op === "submit") {
        tab = 0;
        msg(
          state.frozen
            ? "Submitted. Scores are frozen."
            : "Attempt saved · " + arena.score(state.runs.at(-1)) + " / 100",
        );
      }
      if (action?.op === "new") {
        for (const k of Object.keys(sessionStorage))
          if (k.startsWith("local:") || k.startsWith("live:"))
            sessionStorage.removeItem(k);
        tab = 0;
      }
      render();
      if (focused >= 0 && $("answer")) {
        const field = $("answer").querySelectorAll("input,textarea,select")[
          focused
        ];
        if (field) {
          field.focus({ preventScroll: true });
          if (field.setSelectionRange) field.setSelectionRange(cursor, cursor);
        }
      }
    }
    $("mode").textContent = cloud.active()
      ? "SUPABASE"
      : live
        ? "CLASSROOM"
        : "PRACTICE";
  } catch (e) {
    if (!state)
      $("body").innerHTML =
        '<div class="panel pad">' + esc(e.message) + "</div>";
    msg(e.message);
    if (!action) $("mode").textContent = "OFFLINE";
  } finally {
    refreshing = false;
    busy = false;
  }
}
function act(op, extra = {}) {
  draft();
  return sync({ op, ...extra });
}
async function selectChapter(n) {
  if (refreshing && !(await waitForRefresh())) return;
  if (busy) return;

  if (live) {
    await act("select", { id: Number(n) });
  } else {
    change(n);
    await sync(null, true);
  }
}
function tick() {
  if (!state) return;
  const sec = Math.ceil(left() / 1000);
  $("state").textContent = running()
    ? "LIVE"
    : sec
      ? sec * 1000 === state.total
        ? "READY"
        : "PAUSED"
      : "CLOSED";
  if (running() || demo) $("state").textContent = "Time remaining";
  $("time").textContent = num(Math.floor(sec / 60)) + ":" + num(sec % 60);
  $("time").style.color =
    sec <= 60 && state.phase === "challenge" ? "#ff6029" : "";
  $("line").style.width = (100 * left()) / state.total + "%";
  $("count").textContent =
    state.teams.filter((x) => x.attempts).length +
    " / " +
    state.teams.length +
    " submitted";
  if (state.phase === "debrief") {
    const median = scoreStats().median;
    $("state").textContent = "Median score";
    $("time").classList.toggle(
      "fractional",
      median != null && !Number.isInteger(median),
    );
    $("time").innerHTML = (median ?? "—") + "<small> / 100</small>";
    $("line").style.width = (median || 0) + "%";
  } else if (state.phase === "predict") {
    const votes = state.poll.reduce((sum, n) => sum + Number(n), 0);
    $("state").textContent = "Predictions";
    $("time").textContent = votes + (votes === 1 ? " vote" : " votes");
    $("line").style.width = "0";
  }
  if ($("send")) $("send").disabled = !running() || state.runs.length >= 3;
  if ($("toggle")) {
    $("toggle").disabled = !sec;
    $("toggle").textContent =
      state.phase !== "challenge"
        ? "Start challenge"
        : running()
          ? "Pause"
          : sec * 1000 === state.total
            ? "Start"
            : "Resume";
  }
}
function go(n) {
  draft();

  tab = n;
  render();
}
function selector() {
  return `<select aria-label="Challenge" onchange="selectChapter(this.value)">${arena.specs.map((v, i) => `<option value="${i + 1}" ${id === i + 1 ? "selected" : ""}>${num(i + 1)} · ${v.title}</option>`).join("")}</select>`;
}
let projected = false,
  slidesChannel;
const quiz = () => arena.quizzes[id - 1];
function linkedSlides() {
  const key = crypto.randomUUID();
  slidesChannel?.close();
  slidesChannel = new BroadcastChannel(key);
  slidesChannel.onmessage = async ({ data }) => {
    const chapter = rounds.find((r) =>
      [r.predictSlide, r.slide, r.debriefSlide].includes(data),
    );
    if (!chapter || !online || !state?.host) return;
    if (refreshing) await waitForRefresh();
    if (busy) return;
    if (id !== chapter.id) await selectChapter(chapter.id);
    if (id !== chapter.id) return;
    if (data === chapter.predictSlide) await act("predict");
    else if (data === chapter.debriefSlide) await act("debrief");
    else if (left() > 0 && !running()) await act("start");
  };
  window.open(
    "../machine-learning-v2.html?arenaSync=" + key + "#" + round().predictSlide,
    "_blank",
    "noopener",
  );
}
function project() {
  projected = !projected;
  document.body.classList.toggle("projected", projected);
  tab = 0;

  all = false;
  render();
  document.documentElement.scrollTop = 0;
  if (projected && !document.fullscreenElement)
    document.documentElement.requestFullscreen?.().catch(() => {});
  if (!projected && document.fullscreenElement) document.exitFullscreen();
}
function toolbar() {
  if (!state.host) return "";
  return `<div class="spread bar tools"><div class="controls">
 <button class="btn ${state.phase === "predict" ? "primary" : ""}" onclick="act('predict')">Predict</button>
 <button class="btn ${state.phase === "debrief" ? "primary" : ""}" onclick="act('debrief')">Debrief &amp; reveal</button>
 ${controlButtons()}</div><div class="controls">
 ${online && !projected ? '<button class="btn" onclick="linkedSlides()">Present linked slides ↗</button>' : ""}
 <button class="btn" onclick="project()">${projected ? "Exit projection" : "Project"}</button></div></div>`;
}
function prediction() {
  const total = state.poll.reduce((a, b) => a + Number(b), 0);
  const voting =
    state.phase === "predict" && !projected && (!state.host || !live);
  return `<section class="panel pad stack"><div class="spread"><span class="eyebrow">PREDICT · ${total} votes</span>${state.vote != null ? '<span class="award">Vote saved</span>' : ""}</div>
 <p class="prompt">${esc(round().predict)}</p>
 ${quiz()
   .vote.map(
     (x, i) =>
       `<button class="choice ${state.vote === i ? "picked" : ""}" ${voting ? "onclick=\"act('vote',{vote:" + i + '})"' : "disabled"} style="--pct:${(100 * Number(state.poll[i])) / Math.max(total, 1)}%"><span>${esc(x)}</span><b>${Number(state.poll[i])}</b></button>`,
   )
   .join("")}
 ${voting ? '<p class="note">One vote per browser. You can revise your choice. No points awarded.</p>' : ""}</section>`;
}
function scoreStats() {
  const scores = state.teams
    .map((t) => t.points)
    .filter((x) => x != null)
    .sort((a, b) => a - b);
  const n = scores.length;
  const counts = [0, 0, 0, 0, 0];
  for (const x of scores) counts[Math.min(4, Math.floor(x / 20))]++;
  return {
    counts,
    n,
    median: n
      ? (scores[Math.floor(n / 2)] + scores[Math.floor((n - 1) / 2)]) / 2
      : null,
  };
}
function summary() {
  const { counts, n } = scoreStats();
  const step = Math.max(1, Math.ceil(Math.max(...counts) / 5));
  const errors = Object.values(state.reviews || {})
    .map((a) => a[0])
    .filter((e) => e?.grade);
  const improved = state.teams.filter((t) => t.improved).length;
  const chart = `<section><div class="spread section-head"><h2>Score distribution</h2><span class="small">${n} scored</span></div>
 <div class="hist">${Array.from({ length: 6 }, (_, i) => `<div class="scale" style="bottom:${20 * i}%"><span>${step * i}</span></div>`).join("")}
 ${counts.map((c, i) => `<div class="column" style="height:${(100 * c) / (step * 5)}%"><b>${c}</b><span>${i * 20}–${i === 4 ? 100 : i * 20 + 19}</span></div>`).join("")}</div></section>`;
  const right =
    state.host && !state.frozen
      ? `<aside><h2>First attempt</h2><p>Teams that missed each check</p>
 ${["Decision", "Method", "Reasoning"]
   .map((name, i) => {
     const missed = errors.filter((e) => e.grade[i] < (i ? 20 : 60)).length;
     return `<div class="criterion"><div class="spread"><b>${name}</b><span>${missed} / ${errors.length}</span></div><div class="meter"><div style="width:${(100 * missed) / Math.max(errors.length, 1)}%"></div></div></div>`;
   })
   .join("")}
 <div class="spread subtotal">Improved after retry <span>${num(improved)}</span></div></aside>`
      : participation();
  return '<div class="split">' + chart + right + "</div>";
}
function participation() {
  const n = state.teams.length;
  const submitted = state.teams.filter((t) => t.attempts).length;
  return `<aside><h2>Participation</h2><div class="fraction"><strong>${submitted}</strong> / ${n}<span>${n ? Math.round((submitted * 100) / n) + "%" : "—"}</span></div>
 <p>teams submitted</p>
 <div class="cells" aria-hidden="true" style="--rows:${Math.max(4, Math.ceil(n / 10))}">${Array.from({ length: n }, (_, i) => `<i class="${i < submitted ? "filled" : ""}"></i>`).join("")}</div>
 <div class="spread subtotal">Awaiting submission <span>${num(n - submitted)}</span></div></aside>`;
}
function phaseView() {
  if (state.phase === "predict") return prediction();
  if (state.phase === "debrief")
    return summary() + (projected ? "" : prediction());
  return "";
}
function checks() {
  const saved = JSON.parse(
    sessionStorage.getItem(draftKey() + "-checks") || "[]",
  );
  return (
    '<div class="eyebrow">Decision checks · 60 + 20 + 20 pts</div>' +
    quiz()
      .questions.map(
        ([label, ...opts], i) =>
          `<label>${esc(label)}<select class="field" required onchange="draft()"><option value="">Choose…</option>${opts.map((x, j) => `<option value="${j}" ${saved[i] === String(j) ? "selected" : ""}>${esc(x)}</option>`).join("")}</select></label>`,
      )
      .join("")
  );
}
function myResult(list, metric) {
  const t = state.teams[state.me];
  if (!t || projected) return "";
  const place =
    t[metric] == null
      ? "—"
      : 1 + list.filter((x) => x[metric] > t[metric]).length;
  return `<div class="personal panel pad"><div class="spread">${team(t)}<b>#${place} / ${list.length}</b></div>
 <div class="controls">${t.points >= 90 ? '<span class="award">Precision</span>' : ""}${t.improved ? '<span class="award">Comeback</span>' : ""}${t.history?.some((x, i, h) => x >= 80 && h[i - 1] >= 80 && h[i - 2] >= 80) ? '<span class="award">Consistency</span>' : ""}
 ${(t.history || []).map((x, i) => `<span class="small">${num(i + 1)} · ${x ?? "–"}</span>`).join("")}</div></div>`;
}

const preview = new URLSearchParams(location.search).get("preview");
const demo =
  !lan && !guest && ["challenge", "debrief", "predict"].includes(preview);
function previewBoard() {
  location.assign("?chapter=" + id + "&preview=challenge");
}
function showExample(phase) {
  const names = ["Atlas", "Meridian", "Calypso", "Alizé", "Mistral"];
  const teams = Array.from({ length: 40 }, (_, i) => {
    const points =
      phase === "predict" || (phase === "challenge" && i >= 32)
        ? null
        : i < 5
          ? 100 - 4 * i
          : i < 22
            ? 80
            : i < 31
              ? 60
              : i < 37
                ? 40
                : i < 39
                  ? 20
                  : 0;
    return {
      name: names[i] || "Team " + num(i + 1),
      i,
      points,
      total: points === null ? 0 : points + Math.min(id - 1, 8) * 70,
      attempts: points === null ? 0 : [2, 3, 2, 1, 2][i % 5],
      improved: i < 17 && i % 5 !== 3,
    };
  });
  state = {
    teams,
    phase,
    host: true,
    me: -1,
    now: Date.now(),
    total: 600000,
    left: 402000,
    end: 0,
    runs: [],
    poll: quiz().vote.map((_, i) => [34, 26, 12, 6, 2][i]),
    reviews: teams.map((_, i) => [
      { grade: [i < 15 ? 0 : 60, i < 8 ? 0 : 20, i < 12 ? 0 : 20] },
    ]),
  };
  projected = true;
  tab = 0;
  document.body.classList.add("projected", "demo");
  render();
}
function projectionControl(phase) {
  if (!projected || demo || !state.host) return;
  if (phase === "challenge") {
    dialog("Challenge", '<div class="controls">' + controlButtons() + "</div>");
    tick();
  } else {
    dialog(
      phase === "predict" ? "Open voting?" : "Reveal results?",
      `<p>${phase === "predict" ? "This pauses the challenge." : "This stops submissions and reveals frozen scores."}</p><button class="btn primary" onclick="act('${phase}')">Continue</button>`,
    );
  }
}
function heading() {
  const phase = state.phase;
  document.body.dataset.phase = phase;
  $("chapter").innerHTML =
    "<span>" +
    num(id) +
    " <em>/ 12</em></span><b>" +
    esc(round().chapter) +
    "</b>";
  $("teams").textContent =
    (demo ? "Demo · " : "") + state.teams.length + " teams";
  $("eyebrow").textContent = phase + "   /   " + num(id);
  $("title").textContent = spec().title;
  $("question").textContent =
    phase === "predict"
      ? round().predict
      : phase === "debrief"
        ? round().debrief
        : round().prompt;
  document.title = spec().title + " · ML Arena";
  if ($("figure").dataset.id !== String(id)) {
    const art = new Image();
    art.alt = "";
    art.onerror = () => {
      if (!$("figure").contains(art)) return;
      $("figure").classList.remove("illustrated");
      $("figure").innerHTML = chapterFigure(id);
    };
    art.src = "../images/ml/workshop/" + num(id) + ".webp";
    $("figure").replaceChildren(art);
    $("figure").classList.add("illustrated");
    $("figure").dataset.id = id;
  }
  if (projected) {
    $("nav").innerHTML = ["predict", "challenge", "debrief"]
      .map(
        (p) =>
          `<button class="${p === phase ? "active" : ""}" onclick="${demo ? "showExample" : "projectionControl"}('${p}')">${p}</button>`,
      )
      .join("");
    $("hint").textContent =
      "ISEN  /  TOULON     +     " +
      (demo ? "Sample data" : live ? "Classroom" : "Practice");
    $("info").textContent = demo ? "Exit preview" : "Exit projection";
    $("info").onclick = () =>
      demo ? location.assign("?chapter=" + id) : project();
  } else {
    $("hint").textContent = live
      ? "Shared classroom · Updates every 2s"
      : "Local practice · This browser only";
    $("info").textContent = "Rules & credits";
    $("info").onclick = about;
  }
}

function render() {
  $("nav").innerHTML = ["Leaderboard", "Student", "Instructor"]
    .slice(0, state.host ? 3 : 2)
    .map(
      (n, i) =>
        '<button class="' +
        (tab === i ? "active" : "") +
        '" onclick="go(' +
        i +
        ')">' +
        ic(i) +
        n +
        "</button>",
    )
    .join("");
  if (online && state.host) $("nav").children[1].hidden = true;
  heading();
  $("full").setAttribute(
    "aria-label",
    projected && !demo ? "Exit projection" : "Toggle fullscreen",
  );
  $("full").title = $("full").getAttribute("aria-label");
  const ranks = new Map(
    [...document.querySelectorAll("[data-team]")].map((el) => [
      el.dataset.team,
      el.getBoundingClientRect().top,
    ]),
  );
  $("body").innerHTML =
    (!live && !projected
      ? `<div class="room-bar"><div><b>Teaching a class?</b> <span>Use Supabase for shared scores. WebRTC requires an open host tab.</span></div><div class="controls"><button class="btn primary" onclick="cloud.configure()">${ic(1)} Supabase class</button><button class="btn" onclick="openClass(false)">Host via WebRTC</button>${classroom.hasSaved() ? '<button class="btn" onclick="openClass(true)">Resume class</button>' : ""}</div></div>`
      : "") +
    (projected ? "" : toolbar()) +
    phaseView() +
    (projected && state.phase !== "challenge"
      ? ""
      : state.phase === "predict" && tab === 0
        ? selectorForHost()
        : [board, student, instructor][tab]());
  if (!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches)
    for (const el of document.querySelectorAll("[data-team]")) {
      const delta = ranks.get(el.dataset.team) - el.getBoundingClientRect().top;
      if (delta)
        el.animate?.(
          [
            { transform: "translateY(" + delta + "px)" },
            { transform: "translateY(0)" },
          ],
          { duration: 420, easing: "ease-out" },
        );
    }
  tick();
}
function selectorForHost() {
  return state.host ? '<div class="bar">' + selector() + "</div>" : "";
}
function board() {
  const metric = all ? "total" : "points";
  const list = [...state.teams].sort(
    (a, b) => (b[metric] ?? -1) - (a[metric] ?? -1),
  );
  let rank = 0,
    last = -1;
  return `<div class="split"><section><div class="section-head spread"><h2>Leaderboard</h2><div class="controls">${state.host && !projected ? selector() : ""}<div class="tabs"><button class="${!all ? "chosen" : ""}" onclick="all=false;render()">Round</button><button class="${all ? "chosen" : ""}" onclick="all=true;render()" title="Best nine chapters">Overall</button></div></div></div>
 ${state.frozen ? '<p class="orange">Rankings frozen · New results are hidden until reveal.</p>' : ""}
 ${myResult(list, metric)}<div class="panel">${
   projected && !list.some((t) => (all ? t.total > 0 : t.points !== null))
     ? '<div class="empty">' +
       (state.frozen
         ? "Waiting for the reveal"
         : "Waiting for the first score") +
       "</div>"
     : list.length
       ? `<table class="board"><thead><tr><th>Rank</th><th>Team</th><th class="hide">Attempts</th><th>Score</th></tr></thead><tbody>${(projected
           ? list
               .filter((t) => (all ? t.total > 0 : t.points !== null))
               .slice(0, 5)
           : list
         )
           .map((t, i) => {
             let pts = t[metric];
             if (pts !== last) {
               rank = i + 1;
               last = pts;
             }
             return `<tr class="${rank === 1 && pts !== null ? "lead" : ""}" data-team="${t.i}" style="cursor:default"><td><span class="rank">${pts === null ? "–" : num(rank)}</span></td><td>${team(t)}</td><td class="hide">${t.attempts} / 3</td><td><div class="flex" style="justify-content:flex-end"><div class="meter"><div style="width:${(pts || 0) / (all ? 9 : 1)}%"></div></div><b class="points">${pts ?? "–"}</b></div></td></tr>`;
           })
           .join("")}</tbody></table>`
       : `<div class="pad stack">${briefText()}<div class="controls">${online && state.host ? "<p>Show the class QR code to register teams.</p>" : '<button class="btn primary" onclick="go(1)">' + ic(1) + " Join as a team</button>"}${!live ? '<button class="btn" onclick="previewBoard()">Preview leaderboard</button>' : ""}${state.host ? '<button class="btn" onclick="go(2)">Instructor controls</button>' : ""}</div></div>`
 }</div></section>${participation()}</div>
`;
}
function controlButtons() {
  return `<button id="toggle" class="btn primary" onclick="act(running()?'pause':'start')"></button><button class="btn" onclick="act('extra')">+2 min</button><button class="btn" onclick="act('freeze')">${state.frozen ? "Reveal" : "Freeze"}</button>${live ? '<button class="btn" onclick="invite()">Class QR</button>' : ""}`;
}
function join() {
  dialog(
    "Join a team",
    '<input class="field" placeholder="New team alias" maxlength="20" id="alias"><p>Use a single device per team. Keep the same browser throughout the class.</p><button class="btn primary" onclick="act(\'join\',{name:$(\'alias\').value})">Create team</button>',
  );
}
function student() {
  const me = state.teams[state.me],
    saved = JSON.parse(sessionStorage.getItem(draftKey()) || "[]");
  const locking = id === 6 && !state.lock,
    fields = spec().fields.slice(0, locking ? 3 : undefined);
  if (live && state.phase !== "challenge")
    return !me
      ? '<div class="bar"><button class="btn primary" onclick="join()">Register team</button></div>'
      : "";
  return `<div class="bar spread"><h2>Student workspace</h2><div class="controls">${me ? team(me) : ""}${!me || !live ? '<button class="btn primary" onclick="join()">New team</button>' : ""}
 ${!live && state.teams.length ? '<select aria-label="Practice team" onchange="draft();set(\'practice\',this.value);sync(null,true)">' + state.teams.map((t) => '<option value="team' + t.i + '" ' + (t.i === state.me ? "selected" : "") + ">" + esc(t.name) + "</option>").join("") + "</select>" : ""}</div></div>
 <div class="panel pad stack">${briefText()}
 ${
   me
     ? `<form class="stack bottom" id="answer" onsubmit="submitAnswer(event)" oninput="draft()"><p class="note">Use decimal scores from 0 to 1. ${locking ? "Lock these results before checking the test split." : state.lock ? "Model choice locked. Enter your test result." : "Report your own lab results."}</p>
 <div class="grid">${fields.map((f, j) => `<label>${f}<input class="field" required maxlength="400" value="${esc(state.lock?.[j] ?? saved[j] ?? "")}" ${state.lock?.[j] !== undefined ? "readonly" : ""}></label>`).join("")}</div>
 ${locking ? "" : checks() + `<label>How did you reach this decision? Cite one result.<textarea maxlength="800" rows="3" required>${esc(saved[fields.length] || "")}</textarea></label>`}
 <div class="spread"><span class="small">${state.runs.length} / 3 attempts used</span><button class="btn primary" id="send">${locking ? "Lock model" : "Submit result"} ${ic(5)}</button></div></form>
 ${state.runs.map((r, j) => '<p class="bottom">Attempt ' + (j + 1) + " · " + (r.grade ? arena.score(r) + " pts · Decision " + r.grade[0] + "/60 · Method " + r.grade[1] + "/20 · Reasoning " + r.grade[2] + "/20" : "Awaiting reveal") + "</p>").join("")}`
     : "<p>Choose a team alias to enter your results.</p>"
 }
 </div>`;
}
function submitAnswer(e) {
  e.preventDefault();
  const values = [...$("answer").querySelectorAll("input")].map((x) =>
    x.value.trim().replace(/^(\d*),(\d+)$/, "$1.$2"),
  );
  act(id === 6 && !state.lock ? "lock" : "submit", {
    values,
    answers: [...$("answer").querySelectorAll("select")].map((x) =>
      Number(x.value),
    ),
    reason: $("answer").querySelector("textarea")?.value,
  });
}
function instructor() {
  return `<div class="bar spread"><h2>Instructor console</h2>${selector()}</div>
 <div class="panel pad stack">${briefText()}<div class="controls">
 <button class="btn" onclick="act('close')">Close round</button>
 <button class="btn" onclick="act('reset')">Reset timer</button></div>
 <p class="note">Changing chapters pauses the current round. Resetting the timer preserves all attempts.</p></div>
 ${state.phase === "challenge" ? summary() : ""}<div class="bar spread"><h3>Review submissions</h3><span class="small">${
   Object.values(state.reviews)
     .flat()
     .filter((r) => !r.grade).length
 } ungraded</span></div>
 <div class="panel stack pad">${state.teams.map((t) => `<div class="spread">${team(t)}<div class="controls">${(state.reviews[t.i] || []).map((r, j) => '<button class="btn ' + (!r.grade ? "orange" : "") + '" onclick="review(' + t.i + "," + j + ')">#' + (j + 1) + " · " + (r.grade ? arena.score(r) + " pts" : "Review") + "</button>").join("") || '<span class="muted">Pending</span>'}</div></div>`).join("") || "<p>Waiting for teams to join.</p>"}</div>
 <div class="controls bar"><button class="btn" onclick="downloadScores()">${ic(13)} Scores CSV</button><button class="btn danger" onclick="newSession()">${cloud.active() ? "Leave class" : online ? "End live class" : "New class"}</button>
 ${!live ? '<button class="btn primary" onclick="openClass(false)">Host via WebRTC</button>' : document.documentElement.dataset.slides === "true" ? '<a href="/slides#' + round().slide + '">Present local slides</a>' : ""}</div>`;
}
function invite() {
  if (online && !guest) {
    const link = cloud.active() ? cloud.link() : classroom.link();
    dialog(
      "Join the class",
      `<p>Scan to vote individually. Use one device per team to submit. ${cloud.active() ? "Class ID · " + esc(cloud.code()) : "Keep this instructor tab open."}</p><div class="qr" id="qr"></div><input class="field" readonly onclick="this.select()" id="invite-link" value="${esc(link)}"><button class="btn primary" id="copy-link">Copy student link</button><p class="note">Use team aliases only. ${cloud.active() ? "The database saves scores and submissions." : "A network that blocks WebRTC may prevent teams from joining."}</p>`,
    );
    showQR(link);
    $("copy-link").onclick = async () => {
      try {
        await navigator.clipboard.writeText(link);
        $("copy-link").textContent = "Copied";
      } catch {
        $("invite-link").select();
      }
    };
    return;
  }
  const links = state.links || [];
  dialog(
    "Join the class",
    links.length
      ? `<p>Connect to the same Wi-Fi. Scan once per team.</p><select aria-label="Network address" onchange="showQR(this.value)">${links.map((x) => "<option>" + esc(x) + "</option>").join("")}</select><div class="qr" id="qr"></div>`
      : "<p>No network interface found. Connect to the classroom network and restart the server.</p>",
  );
  if (links.length) showQR(links[0]);
}
function showQR(link) {
  const code = qrcode(0, "M");
  code.addData(link);
  code.make();
  $("qr").innerHTML = code.createSvgTag(5, 20);
}
function newSession() {
  if (cloud.active()) {
    dialog(
      "Leave classroom?",
      '<p>Your class stays online. Close the round first if you want to stop submissions. Save the class ID to resume.</p><button class="btn" onclick="cloud.stop()">Leave</button>',
    );
    return;
  }
  if (online) {
    dialog(
      "End this class?",
      '<p>Students will disconnect. You can resume your last saved class or start a new one. Export the scores first.</p><button class="btn danger" onclick="classroom.stop()">End live class</button>',
    );
    return;
  }
  dialog(
    "Start a new class?",
    '<p>Export scores first. All attempts and scores will be cleared and students must join again.</p><button class="btn danger" onclick="act(\'new\')">Clear session</button>',
  );
}
function downloadScores() {
  const lines = [
    ["Team", ...rounds.map((r) => "Chapter " + r.id), "Best 9"],
    ...state.teams.map((t) => [
      t.name,
      ...t.history.map((x) => x ?? ""),
      t.total,
    ]),
  ];
  const csv = lines
    .map((row) =>
      row
        .map(
          (x) =>
            '"' +
            String(x)
              .replace(/^[=+@-]/, "'$&")
              .replaceAll('"', '""') +
            '"',
        )
        .join(","),
    )
    .join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = "arena-" + num(id) + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 3000);
}
function review(t, j) {
  const r = state.reviews[t][j];
  dialog(
    "Attempt " + (j + 1),
    team(state.teams[t]) +
      r.values
        .map(
          (x, f) =>
            '<div><div class="small">' +
            spec().fields[f] +
            '</div><p class="note">' +
            esc(x) +
            "</p></div>",
        )
        .join("") +
      '<p class="note bottom">' +
      esc(r.reason) +
      (r.answers
        ? quiz()
            .questions.map(
              ([label, ...opts], i) =>
                "<br>" + esc(label) + " · " + esc(opts[r.answers[i]]),
            )
            .join("")
        : "") +
      "</p>" +
      ["Decision", "Method", "Reasoning"]
        .map(
          (x, i) =>
            `<label>${x} · <output id="out${i}">${r.grade?.[i] || 0}</output> / ${i ? 20 : 60}</label><input id="g${i}" type="range" min="0" max="${i ? 20 : 60}" value="${r.grade?.[i] || 0}" oninput="$('out${i}').value=value">`,
        )
        .join("") +
      '<button class="btn primary" onclick="act(\'grade\',{team:' +
      t +
      ",run:" +
      j +
      ",grade:[0,1,2].map(n=>+$('g'+n).value)})\">Save score</button>",
  );
}
$("full").innerHTML = ic(3);
$("full").onclick = async () => {
  if (projected && !demo) return project();
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    msg("Fullscreen unavailable in this browser.");
  }
};
document.onfullscreenchange = () =>
  ($("full").innerHTML = ic(document.fullscreenElement ? 18 : 3));
function onlineFailure(message) {
  clearInterval(poll);
  $("mode").textContent = "OFFLINE";
  dialog(
    "Connection unavailable",
    "<p>" +
      esc(message) +
      '</p><button class="btn primary" onclick="location.reload()">Retry</button><button class="btn" onclick="classroom.stop()">Return to practice</button>',
  );
}
function openClass(resume, restoring = false) {
  if (live || busy) return;
  if (
    !resume &&
    classroom.hasSaved() &&
    !confirm(
      "Replace your saved class and scores? Choose Cancel to resume it instead.",
    )
  )
    return;
  busy = true;
  dialog("Starting classroom", "<p>Connecting to PeerJS Cloud…</p>");
  classroom.host(
    id,
    resume,
    async () => {
      busy = false;
      live = true;
      online = true;
      state = null;
      tab = 0;

      previous = "";
      closeModal();
      await sync(null, true);
      clearInterval(poll);
      poll = setInterval(() => sync(), 2000);
      if (!restoring && state) invite();
    },
    (e) => {
      busy = false;
      onlineFailure(e);
    },
  );
}
if (demo) {
  showExample(preview);
} else if (cloud.guest && !lan) {
  sync();
} else if (guest) {
  $("mode").textContent = "CONNECTING";
  $("body").innerHTML =
    '<div class="panel pad stack bar"><h3>Joining your class…</h3><p>Keep this page open. If the instructor has started a new class, scan the new QR code.</p><button class="btn" onclick="location.reload()">Retry</button></div>';
  classroom.join(onlineFailure);
} else if (!lan && sessionStorage.getItem("arena-teacher")) {
  cloud.start(true, true);
} else if (!lan && classroom.active()) {
  openClass(true, true);
} else if (lan && auth && rounds[param - 1]) {
  history.replaceState(null, "", location.pathname);
  sync({ op: "launch" });
} else sync();
setInterval(tick, 250);
if (live) poll = setInterval(() => sync(), 2000);

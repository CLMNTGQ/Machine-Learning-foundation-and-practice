// The instructor's browser owns the scores. PeerJS provides discovery and WebRTC
// transport. Only the per-team projection of the current round goes over the wire.
globalThis.classroom = (() => {
  const fragment = new URLSearchParams(location.hash.slice(1));
  const room = fragment.get("room");
  const guest = /^[0-9a-f]{32}$/.test(room || "");
  const token = () =>
    Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) =>
      b.toString(16).padStart(2, "0"),
    ).join("");
  const hostKey = "ml-arena-host-v3";
  const storageKey = "ml-arena-latest-v3";
  let peer,
    conn,
    session,
    roomId,
    ready = false,
    joining = false,
    serial = 0;
  const pending = new Map();
  const code = () => (guest ? room : roomId);
  const link = () =>
    location.origin + location.pathname + "?v=live2#room=" + roomId;
  const teamKey = () => {
    const k = "ml-arena-team-" + room;
    if (!localStorage.getItem(k)) localStorage.setItem(k, token());
    return localStorage.getItem(k);
  };
  let revision = 0,
    lastRevision = null,
    cache;
  function persist(next) {
    // Limit writes to changed chapters. A full class can exceed localStorage if duplicated.
    const bucket = (next.bucket ||= token());
    for (const [i, r] of next.rounds.entries()) {
      if (session?.rounds[i] !== r)
        localStorage.setItem(storageKey + bucket + i, JSON.stringify(r));
    }
    next.roomId = roomId;
    revision++;
    localStorage.setItem(storageKey, JSON.stringify({ ...next, rounds: null }));
    session = next;
  }
  function processRequest(packet, host) {
    const { key, action, id } = packet;
    if (!Number.isInteger(id) || !rounds[id - 1]) throw Error("Invalid round");
    if (!host && (!/^[a-f0-9]{32}$/.test(key) || typeof key !== "string"))
      throw Error("Invalid team key");
    if (action) {
      if (!host && !["join", "submit", "lock", "vote"].includes(action.op))
        throw Error("Instructor access required.");
      if (!host && action.op !== "join" && id !== session.current)
        throw Error("The active round has changed.");
      const next = {
        ...session,
        teams: session.teams.slice(),
        rounds: session.rounds.slice(),
      };
      for (const i of new Set([
        session.current,
        id,
        action.op === "select" ? action.id : id,
      ])) {
        if (!Number.isInteger(i) || !rounds[i - 1])
          throw Error("Invalid round");
        next.rounds[i - 1] = structuredClone(session.rounds[i - 1]);
      }
      arena.apply(
        next,
        { ...action, id: host && action.op === "select" ? action.id : id },
        host,
        key,
      );
      persist(next);
    }
    if (!host && !action && packet.revision === revision) return null;
    const result = arena.view(session, session.current, host, key);
    if (host) result.links = [link()];
    return result;
  }
  function accept(c) {
    if (guest) {
      c.close();
      return;
    }
    const replies = new Map();
    c.on("data", (raw) => {
      let seq;
      try {
        if (typeof raw !== "string" || raw.length > 16000)
          throw Error("Invalid message");
        const packet = JSON.parse(raw);
        if (!Number.isSafeInteger(packet.seq)) return;
        seq = packet.seq;
        if (replies.has(seq)) return c.send(replies.get(seq));
        const value = processRequest(packet, false);
        const response = JSON.stringify({
          seq,
          value,
          revision,
          now: Date.now(),
        });
        replies.set(seq, response);
        if (replies.size > 4) replies.delete(replies.keys().next().value);
        c.send(response);
      } catch (e) {
        if (c.open) c.send(JSON.stringify({ seq, error: e.message }));
      }
    });
    c.on("error", () => c.close());
  }
  function failRequests() {
    for (const { reject } of pending.values())
      reject(
        Error("Connection interrupted. Check attempts before resubmitting."),
      );
    pending.clear();
  }
  function connect() {
    if (!peer?.open || conn?.open || joining) return;
    joining = true;
    const c = peer.connect("mla-" + room, {
      reliable: true,
      serialization: "json",
    });
    conn = c;
    const timer = setTimeout(() => {
      if (!c.open && conn === c) {
        joining = false;
        conn = null;
        c.close();
      }
    }, 14000);
    c.on("open", () => {
      clearTimeout(timer);
      joining = false;
      if (conn !== c) return c.close();
      ready = true;
      lastRevision = null;
      sync();
    });
    const replies = new Map();
    c.on("data", (raw) => {
      try {
        const { seq, value, error, revision: rev, now } = JSON.parse(raw);
        const req = pending.get(seq);
        if (!req) return;
        pending.delete(seq);
        if (error) return req.reject(Error(error));
        if (value === null && cache && rev === lastRevision)
          return req.resolve({ ...cache, now: Number(now) });
        // Never enable instructor controls or render arbitrary HTML from a peer.
        if (
          !rounds[value.current - 1] ||
          !Number.isInteger(value.current) ||
          value.id !== value.current ||
          !Array.isArray(value.teams)
        )
          throw Error();
        value.host = false;
        value.reviews = null;
        value.links = [];
        value.teams = value.teams.map((t, i) => ({
          i,
          name: String(t.name),
          improved: Boolean(t.improved),
          history: Array.isArray(t.history)
            ? t.history.map((x) => (x === null ? null : Number(x)))
            : undefined,
          attempts: Number(t.attempts),
          total: Number(t.total),
          points: t.points === null ? null : Number(t.points),
        }));
        value.runs = value.runs.map((e) => ({
          grade: Array.isArray(e.grade) ? e.grade.map(Number) : undefined,
        }));
        lastRevision = rev;
        cache = value;
        req.resolve(value);
      } catch {
        c.close();
      }
    });
    const lost = () => {
      clearTimeout(timer);
      if (conn === c) {
        conn = null;
        ready = false;
        joining = false;
        failRequests();
      }
    };
    c.on("close", lost);
    c.on("error", lost);
  }
  function start(host, onReady, onFailure) {
    let opened = false;
    const timeout = setTimeout(() => {
      if (!opened) {
        peer?.destroy();
        onFailure("Connection timed out. Check your network and retry.");
      }
    }, 18000);
    try {
      const p = new Peer("mla-" + (host ? roomId : token()), {
        secure: true,
        debug: 0,
      });
      peer = p;
      p.on("connection", accept);
      p.on("open", () => {
        clearTimeout(timeout);
        if (host) ready = true;
        if (!opened) {
          opened = true;
          onReady();
        }
        if (!host) connect();
      });
      p.on("disconnected", () => {
        if (p.destroyed) return;
        setTimeout(() => {
          if (!p.destroyed && p.disconnected) p.reconnect();
        }, 3000);
      });
      p.on("error", (err) => {
        if (!opened) {
          clearTimeout(timeout);
          p.destroy();
          onFailure(
            "Could not reach the class network. Retry or use practice mode.",
          );
        } else if (err.type === "peer-unavailable") {
          joining = false;
          ready = false;
          conn?.close();
        } else if (p.destroyed)
          onFailure("The class connection closed. Reload to reconnect.");
      });
    } catch {
      clearTimeout(timeout);
      onFailure("WebRTC is unavailable. Try a current desktop browser.");
    }
  }
  function host(chapter, resume, onReady, onFailure) {
    const old = resume && localStorage.getItem(storageKey);
    const next = old ? JSON.parse(old) : arena.fresh();
    if (!next.rounds)
      next.rounds = rounds.map((_, i) =>
        JSON.parse(localStorage.getItem(storageKey + next.bucket + i)),
      );
    if (!old) next.current = chapter;
    roomId =
      (resume && (next.roomId || sessionStorage.getItem(hostKey))) || token();
    start(
      true,
      () => {
        const before = JSON.parse(localStorage.getItem(storageKey));
        persist(next);
        if (before?.bucket && before.bucket !== next.bucket)
          rounds.forEach((_, i) =>
            localStorage.removeItem(storageKey + before.bucket + i),
          );
        sessionStorage.setItem(hostKey, roomId);
        onReady();
      },
      onFailure,
    );
  }
  function request(id, action) {
    if (!guest) return processRequest({ key: "instructor", id, action }, true);
    if (!conn?.open) {
      connect();
      throw Error(
        "Waiting for the instructor. Keep this page open or scan the current QR code.",
      );
    }
    return new Promise((resolve, reject) => {
      const seq = ++serial;
      const to = setTimeout(() => {
        pending.delete(seq);
        reject(Error("No reply. Check your connection."));
        conn?.close();
      }, 9000);
      pending.set(seq, {
        resolve: (v) => {
          clearTimeout(to);
          resolve(v);
        },
        reject: (e) => {
          clearTimeout(to);
          reject(e);
        },
      });
      conn.send(
        JSON.stringify({
          key: teamKey(),
          revision: lastRevision,
          action,
          id,
          seq,
        }),
      );
    });
  }
  function stop() {
    sessionStorage.removeItem(hostKey);
    peer?.destroy();
    location.replace(location.pathname + "?chapter=" + id);
  }
  return {
    guest,
    room,
    code,
    host,
    request,
    stop,
    link,
    hasSaved: () => !!localStorage.getItem(storageKey),
    active: () => !!sessionStorage.getItem(hostKey),
    ready: () => ready,
    join: (fail) => start(false, () => {}, fail),
  };
})();

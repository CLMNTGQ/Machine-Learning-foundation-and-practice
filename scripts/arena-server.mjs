import http from "node:http";
import { randomBytes } from "node:crypto";
import { existsSync, readFileSync, writeFileSync, renameSync } from "node:fs";
import { networkInterfaces, homedir } from "node:os";
import { join } from "node:path";
import "./arena-build.mjs";
await import("../dist/arena/rounds.js");
await import("../dist/arena/engine.js");

const port = Number(process.env.PORT || 8787);
const file = process.env.ARENA_STATE || join(homedir(), ".ml-arena.json");
const token = () => randomBytes(24).toString("hex");
const newRoom = () => ({
  code: randomBytes(6).toString("hex"),
  state: arena.fresh(),
});
let room = existsSync(file)
  ? JSON.parse(readFileSync(file, "utf8"))
  : newRoom();
const password = token();
function commit(next) {
  writeFileSync(file + ".tmp", JSON.stringify(next), { mode: 0o600 });
  renameSync(file + ".tmp", file);
  room = next;
}
commit(room);
let ips = [];
try {
  ips = Object.values(networkInterfaces())
    .flat()
    .filter((i) => !i.internal && i.family === "IPv4")
    .map((i) => i.address);
} catch {
  console.warn("Network discovery unavailable. Use ARENA_IP for LAN access.");
}
if (process.env.ARENA_IP) ips = [process.env.ARENA_IP];
const hosts = new Set(
  ["localhost", "127.0.0.1", ...ips].map((ip) => ip + ":" + port),
);
const url = (ip) => "http://" + ip + ":" + port + "/arena/";
const types = {
  js: "text/javascript",
  css: "text/css",
  html: "text/html",
  webp: "image/webp",
  woff2: "font/woff2",
  txt: "text/plain",
};
const server = http.createServer(async (req, res) => {
  res.setHeader("Cache-Control", "no-store");
  res.setHeader("Referrer-Policy", "no-referrer");
  res.setHeader("X-Content-Type-Options", "nosniff");
  function send(status, val) {
    res.writeHead(status, { "Content-Type": "application/json" });
    res.end(JSON.stringify(val));
  }
  try {
    if (!hosts.has(req.headers.host)) return send(403, "Unknown host");
    const path = new URL(req.url, "http://localhost").pathname;
    if (path === "/arena/api") {
      if (
        req.method !== "POST" ||
        req.headers["content-type"] !== "application/json" ||
        req.headers.origin !== "http://" + req.headers.host
      )
        return send(403, "Invalid origin");
      let buf = "";
      req.setEncoding("utf8");
      for await (const part of req) {
        buf += part;
        if (buf.length > 16000) return send(413, "Request too large");
      }
      const { auth, code, key, action, id } = JSON.parse(buf);
      const host =
        auth === password && req.socket.remoteAddress === "127.0.0.1";
      if (!host && code !== room.code)
        return send(403, "Scan the current class QR code.");
      if (!Number.isInteger(id) || !room.state.rounds[id - 1])
        return send(400, "Unknown chapter");
      let who = key;
      if (action) {
        if (action.op === "new" && host) commit(newRoom());
        else {
          const next = structuredClone(room);
          if (action.op === "join") who = token();
          arena.apply(
            next.state,
            { ...action, id: action.op === "select" ? action.id : id },
            host,
            who,
          );
          commit(next);
        }
      }
      const data = arena.view(room.state, id, host, who);
      if (action?.op === "join") data.key = who;
      if (host) data.links = ips.map((ip) => url(ip) + "#join=" + room.code);
      return send(200, data);
    }
    if (path === "/slides" && existsSync("dist/machine-learning-v2.html")) {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      return res.end(
        readFileSync("dist/machine-learning-v2.html", "utf8").replace(
          "<head>",
          '<head><meta name="arena-classroom" content="1">',
        ),
      );
    }
    if (
      /^\/images\/(course-access-flight-deck\.jpg|ml\/workshop-sequence\.svg|generic\/transitions-chapitre\/[a-z0-9-]+\/[a-z0-9-]+\.jpg)$/.test(
        path,
      )
    ) {
      const image = readFileSync("." + path);
      res.writeHead(200, {
        "Content-Type": path.endsWith(".svg") ? "image/svg+xml" : "image/jpeg",
      });
      return res.end(image);
    }
    let f = path === "/" || path === "/arena/" ? "/arena/index.html" : path;
    if (
      !/^\/arena\/[a-z0-9.-]+\.(js|html|woff2|css|txt)$/.test(f) &&
      !/^\/images\/ml\/workshop\/\d\d\.webp$/.test(f)
    )
      return send(404, "Not found");
    const source = readFileSync((f.startsWith("/images/") ? "." : "dist") + f);
    res.writeHead(200, { "Content-Type": types[f.split(".").pop()] });
    res.end(
      f === "/arena/index.html"
        ? source
            .toString()
            .replace(
              '<html lang="en">',
              `<html lang="en" data-live="true" data-slides="${existsSync("dist/machine-learning-v2.html")}">`,
            )
        : source,
    );
  } catch (e) {
    send(400, e.code ? "Unable to read or save session" : e.message);
  }
});
server.listen(port, process.env.ARENA_TEST ? "127.0.0.1" : "0.0.0.0", () => {
  console.log(
    "Private instructor link (do not project): " +
      url("127.0.0.1") +
      "#host=" +
      password,
  );
  for (const ip of ips)
    console.log("Class link: " + url(ip) + "#join=" + room.code);
});

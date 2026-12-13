// Decorative diagrams only. A fixed seed keeps each figure stable across updates.
function chapterFigure(id) {
  let seed = id * 571;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const gaussian = () =>
    Math.sqrt(-2 * Math.log(random())) * Math.cos(random() * Math.PI * 2);
  const orange = "#ff4000",
    white = "#e9e9e4",
    gray = "#51534f",
    black = "#111211";
  const parts = [];
  function path(points, color = gray, width = 1) {
    parts.push(
      `<path d="M${points.map(([x, y]) => x.toFixed(1) + " " + y.toFixed(1)).join("L")}" stroke="${color}" stroke-width="${width}"/>`,
    );
  }
  function dot(x, y, r = 2, color = white) {
    parts.push(
      `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="${color}"/>`,
    );
  }
  function ring(x, y, r, color = gray) {
    dot(x, y, r, color);
    dot(x, y, r - 1.6, black);
  }
  const series = (n, fn) => Array.from({ length: n }, (_, i) => fn(i));
  const cross = (x, y) => {
    for (const d of [-4, 4])
      path(
        [
          [x - 4, y - d],
          [x + 4, y + d],
        ],
        orange,
        1.8,
      );
  };
  for (let x = 28; x < 494; x += 48)
    for (let y = 35; y < 266; y += 48) {
      path([
        [x - 2, y],
        [x + 2, y],
      ]);
      path([
        [x, y - 2],
        [x, y + 2],
      ]);
    }
  switch (id) {
    case 1:
    case 6: {
      const nearest = id === 6,
        points = series(146, () => [random() * 442 + 24, random() * 218 + 24]);
      if (nearest) {
        for (const r of [45, 86, 127, 168])
          ring(250, 128, r, r === 45 ? orange : gray);
        for (const p of points)
          if (Math.hypot(p[0] - 250, p[1] - 128) < 45)
            path([[250, 128], p], white);
        cross(250, 128);
      } else
        path(
          [
            [34, 78],
            [210, 78],
            [210, 193],
            [458, 193],
          ],
          orange,
          2,
        );
      for (const [x, y] of points)
        dot(
          x,
          y,
          2.4,
          y < (nearest ? x * 0.35 + 40 : x < 210 ? 78 : 193) + gaussian() * 12
            ? orange
            : white,
        );
      break;
    }
    case 2:
    case 12: {
      for (let i = 0; i < 8; i++) {
        const y = 49 + i * 24;
        for (let j = 0; j < 6; j++)
          if (random() > 0.2)
            dot(40 + j * 24, y, 4, random() > 0.84 ? orange : white);
        path(
          [
            [180, y],
            [212, y],
            [267, 133],
            [326, 133],
            [366, id === 2 ? y : i < 4 ? 86 : 180],
            [448, id === 2 ? y : i < 4 ? 86 : 180],
          ],
          i % 4 ? gray : orange,
          1.4,
        );
        if (id === 2)
          for (let j = 0; j < 4; j++) dot(370 + j * 24, y, 4, white);
      }
      if (id === 12) {
        dot(448, 86, 7, white);
        cross(448, 180);
      }
      break;
    }
    case 3:
    case 11: {
      for (let i = 0; i < 180; i++) {
        const x = random() * 390 + 50;
        dot(x, 238 - x * 0.43 + gaussian() * 28, 2, white);
      }
      path(
        [
          [34, 223],
          [451, 44],
        ],
        orange,
        2.5,
      );
      if (id === 11)
        path(
          [
            [34, 183],
            [451, 4],
          ],
          white,
          2,
        );
      break;
    }
    case 4: {
      for (let i = 0; i < 9; i++)
        path(
          series(91, (j) => [
            53 + 4.3 * j,
            231 - 197 * (j / 90) ** (0.15 + i * 0.092),
          ]),
          i === 2 ? orange : gray,
          i === 2 ? 3 : 1,
        );
      path(
        [
          [53, 28],
          [53, 231],
          [448, 231],
        ],
        white,
      );
      path([
        [53, 231],
        [448, 34],
      ]);
      dot(139, 231 - 197 * (20 / 90) ** 0.334, 5, white);
      break;
    }
    case 5: {
      for (let d = 0; d <= 4; d++)
        for (let j = 0; j < 2 ** d; j++) {
          const x = 22 + (448 * (j + 0.5)) / 2 ** d,
            y = 29 + 51 * d;
          if (d) {
            const parent =
              22 + (448 * (Math.floor(j / 2) + 0.5)) / 2 ** (d - 1);
            path(
              [
                [parent, y - 51],
                [parent, y - 25],
                [x, y - 25],
                [x, y],
              ],
              j === 10 >> (4 - d) ? orange : gray,
              2,
            );
          }
          dot(x, y, 5, j === 10 >> (4 - d) ? orange : white);
        }
      break;
    }
    case 7:
    case 8: {
      for (const [cx, cy, rx, ry, a, col] of [
        [124, 165, 49, 32, -0.6, white],
        [261, 71, 47, 24, 0.25, orange],
        [353, 194, 49, 32, -0.42, white],
      ]) {
        const xy = (u, v) => [
          cx + rx * u * Math.cos(a) - ry * v * Math.sin(a),
          cy + rx * u * Math.sin(a) + ry * v * Math.cos(a),
        ];
        for (let k = 1; k <= 13; k++) {
          path(
            series(85, (j) => {
              const t = (j * Math.PI) / 42,
                r =
                  k *
                  0.18 *
                  (1 +
                    0.035 * Math.sin(t * 5 + k * 0.2) +
                    0.04 * Math.cos(3 * t));
              return xy(r * Math.cos(t), r * Math.sin(t));
            }),
          );
        }
        for (let j = 0; j < 63; j++)
          dot(
            ...xy(0.64 * gaussian(), 0.64 * gaussian()),
            1.5 + Math.round(random() * 3) / 2,
            id === 8 ? white : col,
          );
      }
      for (const [x, y] of [
        [66, 81],
        [184, 40],
        [233, 215],
        [312, 128],
        [426, 84],
        [422, 243],
        [54, 230],
        [164, 240],
      ]) {
        cross(x, y);
        if (id === 8) ring(x, y, 11, orange);
      }
      break;
    }
    case 9:
    case 10: {
      let prev = [];
      for (const [j, n] of [5, 8, 7, 5, 3].entries()) {
        const next = series(n, (i) => [
          44 + j * 102,
          133 + (i - (n - 1) / 2) * 28,
        ]);
        for (const p of prev) for (const q of next) path([p, q], gray, 0.8);
        prev = next;
      }
      for (const [j, n] of [5, 8, 7, 5, 3].entries())
        for (let i = 0; i < n; i++)
          dot(
            44 + j * 102,
            133 + (i - (n - 1) / 2) * 28,
            6,
            id === 10 ? (j > 2 ? orange : white) : i === j ? orange : white,
          );
      break;
    }
  }
  return (
    '<svg viewBox="0 0 494 266" fill="none" aria-hidden="true">' +
    parts.join("") +
    "</svg>"
  );
}

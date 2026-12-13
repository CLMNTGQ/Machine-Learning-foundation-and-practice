# ML Arena

Each V2 CHALLENGE lasts 10 minutes. Teams bring results from the corresponding EXPERIMENT and prepare a decision for DEBRIEF. The build extracts instructions, timings, lab links and slide numbers from the V2 Markdown. The 12 entry forms follow the course labs.

## Practice on GitHub Pages

Open the Arena link on a CHALLENGE slide. Choose Student, create a team and press Start. The Instructor tab can review the submission. All data stays in this browser. The practice timer runs independently of Marp. Students on separate devices need the classroom kit below.

## Shared class

1. Download [ML-Arena-classroom.zip](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/ML-Arena-classroom.zip) and extract it. Use Node.js 22 or newer. From the extracted directory run `node scripts/arena-server.mjs`. From a checkout, `npm run arena` works too. Build the course first if you want the integrated local slides in a checkout.
2. Open the **private instructor link** printed in your terminal on the teaching computer. Keep this terminal off the projector. The instructor key stays in the tab. After a server restart use the new link.
3. Select a chapter in Instructor. Choose Class QR, select the Wi-Fi address, then project it. Students join once per team using one browser. They keep the same tab throughout. All devices need to reach the teaching computer on TCP port 8787. If Wi-Fi isolates clients use a shared hotspot. Set ARENA_IP to your LAN IPv4 if discovery fails. PORT overrides 8787.
4. Start the round in Instructor or use Present local slides. From a local CHALLENGE slide, Open ML Arena selects and starts the matching round in the same instructor tab. Use Back to resume the deck. The server controls timing in class. Opening a lab or switching views leaves the clock running. Changing chapter pauses the previous round.
5. Freeze hides score changes until Reveal. Open each submitted attempt in Instructor. Check the notebook and award evidence (60), method (20) and reasoning (20). The best graded total per round counts. No scores are inferred from self-reported metrics. Chapter 6 requires an initial model lock before test entry. Students can still inspect their notebooks independently.
6. Reveal and export the scoreboard before New class. The CSV contains the selected round and overall totals. Stop the server with Ctrl+C.

Use aliases on a trusted local network. The server uses plain HTTP, serves one class per process and is unsuitable for public internet exposure. Anyone with the class link may join. Do not collect sensitive information. The session, including submissions and team keys, is stored in `~/.ml-arena.json` outside the repository. New class replaces the session and rotates the QR code. Delete the file after stopping to erase the session. Set ARENA_STATE to choose another file.

Run `node scripts/arena-test.mjs` to test the classroom API using a temporary session.

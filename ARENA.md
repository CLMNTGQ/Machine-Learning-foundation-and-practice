# ML Arena

Each V2 CHALLENGE lasts 10 minutes. Teams bring results from the corresponding EXPERIMENT and prepare a decision for DEBRIEF. The build extracts instructions, timings, lab links and slide numbers from the V2 Markdown. The 12 entry forms follow the course labs.

## Live class on GitHub Pages

1. Open [ML Arena](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/arena/) in a current desktop browser. No installation or account is required. Choose **Host live class**.
2. Project the QR code or copy the student link. Have one device per team join using a team alias. Keep the instructor tab open and the computer awake.
3. Choose the chapter in that tab and press **Start** when the class reaches CHALLENGE. Teams follow your selection automatically. The Arena clock runs independently of Marp. Changing chapters pauses the previous round.
4. Choose **Freeze** to hold back new scores. In **Instructor**, review each submission against the notebook and award evidence (60), method (20) and reasoning (20). The best graded attempt counts. Select **Reveal** for the debrief.
5. Export **Scores CSV** before ending the session. **Resume class** restores the last saved class in the same browser. Share the QR code again if the link changes. A new class replaces the saved class.

Use trusted participants and aliases. Anyone with the invitation can join. PeerJS Cloud coordinates connections and WebRTC carries submissions between browsers. A restrictive network may prevent connections. Try joining from a second device before class. Scores and submissions are saved in the instructor browser. Clearing site data removes them.

For individual practice, open a CHALLENGE link and select Student without hosting a class. Practice scores stay in that browser.

## Optional local network kit for offline teaching

1. Download [ML-Arena-classroom.zip](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/ML-Arena-classroom.zip) and extract it. Use Node.js 22 or newer. From the extracted directory run `node scripts/arena-server.mjs`. From a checkout, `npm run arena` works too. Build the course first if you want the integrated local slides in a checkout.
2. Open the **private instructor link** printed in your terminal on the teaching computer. Keep this terminal off the projector. The instructor key stays in the tab. After a server restart use the new link.
3. Select a chapter in Instructor. Choose Class QR, select the Wi-Fi address, then project it. Students join once per team using one browser. They keep the same tab throughout. All devices need to reach the teaching computer on TCP port 8787. If Wi-Fi isolates clients use a shared hotspot. Set ARENA_IP to your LAN IPv4 if discovery fails. PORT overrides 8787.
4. Start the round in Instructor or use Present local slides. From a local CHALLENGE slide, Open ML Arena selects and starts the matching round in the same instructor tab. Use Back to resume the deck. The server controls timing in class. Opening a lab or switching views leaves the clock running. Changing chapter pauses the previous round.
5. Freeze hides score changes until Reveal. Open each submitted attempt in Instructor. Check the notebook and award evidence (60), method (20) and reasoning (20). The best graded total per round counts. No scores are inferred from self-reported metrics. Chapter 6 requires an initial model lock before test entry. Students can still inspect their notebooks independently.
6. Reveal and export the scoreboard before New class. The CSV contains the selected round and overall totals. Stop the server with Ctrl+C.

Use aliases on a trusted local network. The server uses plain HTTP, serves one class per process and is unsuitable for public internet exposure. Anyone with the class link may join. Do not collect sensitive information. The session, including submissions and team keys, is stored in `~/.ml-arena.json` outside the repository. New class replaces the session and rotates the QR code. Delete the file after stopping to erase the session. Set ARENA_STATE to choose another file.

Run `node scripts/arena-test.mjs` to test the classroom API using a temporary session.

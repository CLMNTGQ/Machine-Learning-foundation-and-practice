# ML Arena

Open [ML Arena](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/arena/) in a browser. The workshop build extracts the 12 PREDICT questions, CHALLENGE prompts, durations, lab links and DEBRIEF prompts from the V2 slide deck.

[Preview Chapter 7](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/arena/?chapter=7&preview=challenge) to switch between Predict, Challenge and Debrief with sample data. This preview is separate from live sessions. Chapter graphics illustrate concepts. Scores and participation in live sessions come from the class.

## Supabase classroom

1. Before projecting, choose **Supabase class**. Open **Where is my instructor code?** and copy the read-only query to the dedicated project's SQL editor. Only the project administrator can retrieve the instructor code. Store it privately and enter it in Arena. The code controls every class in the project.
2. Select **Create class**. Share the QR or student link. Note the class ID if you teach several classes. Use **Resume class** with the same code and ID on any computer. An empty ID resumes the latest class.
3. Choose a chapter and use **Present linked slides** in the instructor tab. The V2 presentation opens on PREDICT. Entering PREDICT opens voting, entering CHALLENGE starts the Arena timer and entering DEBRIEF ends submissions and reveals results. Keep the two tabs open in the same browser for slide navigation to trigger these actions. Marp clock adjustments affect only the slide timer. Control the shared clock in Arena.
4. Each student can vote once per browser and revise their vote. Use one browser per team for submissions. Keep that browser and its site data to preserve team identity. Use aliases and never submit personal information.
5. Press **Project** for a top-five display and a participation grid. Each filled cell counts one team that submitted. Use the phase names in the header to control the session. Use the top-right icon to exit projection. **Freeze** hides new grades until **Reveal** or **Debrief & reveal**. **Instructor** shows attempts and lets you adjust the three components. Export all chapter scores with **Scores CSV**.
6. Close the round before leaving if you want to stop submissions. Closing the instructor tab leaves the Supabase session running. Timers use the database clock. Polling retries automatically. If a submission times out, check your attempt count before retrying.

## Scoring and interpretation

Each team gets three attempts per chapter. Decision checks award 60 points for a structured decision and 20 each for method and reasoning. Many decisions depend on the team's reported metrics. Chapter 9 uses a fixed curve scenario. Chapter 6 requires locking a model before entering the held-out result. Notebook evidence, free text and experimental reproducibility require instructor review. Treat scores as formative feedback. The public practice code includes the rubrics.

Best attempt wins each round. The nine best rounds count toward the overall score out of 900. Ties share rank. Precision rewards a score of 90 or higher, Comeback an improvement over the first attempt, and Consistency three consecutive chapters with at least 80 each. Debrief shows the original prompt, a score histogram, the first-attempt errors for the instructor and the original poll.

## Persistence and tests

The dedicated schema in [arena.sql](supabase/arena.sql) stores classroom data until the project owner removes it. Only the publishable key is bundled in the client. Anonymous participants use a random invitation and a per-browser key. Keep invitation links in the class. The database checks the timer, permissions, attempt limits and grades. To rotate the private instructor code, the project owner can update the singleton in ml_arena.owner_key to a new random UUID. This invalidates previous teacher sessions.

Run the optional PostgreSQL integration test with Node and @electric-sql/pglite via `node scripts/arena-sql-test.cjs`. It uses a temporary in-memory database. It covers 80 voters, 40 teams and all 1,440 attempts across twelve chapters.

## Other modes

For individual practice choose Student. Practice scores stay in that browser. **Host via WebRTC** creates an independent class on the instructor computer. This mode needs an open instructor tab, PeerJS Cloud signaling and a network that permits WebRTC. The last WebRTC class stays in browser storage. Starting a new one replaces it. Scores do not move between modes.

## Optional local network kit for offline teaching

1. Download [ML-Arena-classroom.zip](https://clmntgq.github.io/Machine-Learning-foundation-and-practice/ML-Arena-classroom.zip) and extract it. Use Node.js 22 or newer. From the extracted directory run `node scripts/arena-server.mjs`. From a checkout, `npm run arena` works too. Build the course first if you want the integrated local slides in a checkout.
2. Open the **private instructor link** printed in your terminal on the teaching computer. Keep this terminal off the projector. The instructor key stays in the tab. After a server restart use the new link.
3. Select a chapter in Instructor. Choose Class QR, select the Wi-Fi address, then project it. Students join once per team using one browser. They keep the same tab throughout. All devices need to reach the teaching computer on TCP port 8787. If Wi-Fi isolates clients use a shared hotspot. Set ARENA_IP to your LAN IPv4 if discovery fails. PORT overrides 8787.
4. Start the round in Instructor or use Present local slides. From a local CHALLENGE slide, Open ML Arena selects and starts the matching round in the same instructor tab. Use Back to resume the deck. The server controls timing in class. Opening a lab or switching views leaves the clock running. Changing chapter pauses the previous round.
5. Freeze hides score changes until Reveal. Review evidence in Instructor and adjust the automatic grades as needed. The best graded total per round counts. No scores are inferred from self-reported metrics. Chapter 6 requires an initial model lock before test entry. Students can still inspect their notebooks independently.
6. Reveal and export the scoreboard before New class. The CSV contains all rounds and the best-nine total. Stop the server with Ctrl+C.

Use aliases on a trusted local network. The server uses plain HTTP, serves one class per process and is unsuitable for public internet exposure. Anyone with the class link may join. Do not collect sensitive information. The session, including submissions and team keys, is stored in `~/.ml-arena.json` outside the repository. New class replaces the session and rotates the QR code. Delete the file after stopping to erase the session. Set ARENA_STATE to choose another file.

Run `node scripts/arena-test.mjs` to test the classroom API using a temporary session.

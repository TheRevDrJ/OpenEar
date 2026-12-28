# Changelog

All notable changes to OpenEar.

This file records **released history only** — what happened, not what's planned. Plans
live where plans are worked, not here.

Versioning is [semver](https://semver.org/): any new feature earns a **minor**, any fix
earns a **patch**. Versions are labels, not a budget — a stingy history hides the shape
of the work.

> **On earlier releases:** this changelog starts at 0.6.0. Versions 0.1 through 0.5.1
> predate it and are not reconstructed here — retrofitting a changelog from commit
> history arrives thinner than the truth and reads like a guess, because it is one. The
> git log is the record for that stretch.

---

## 0.14.0 — Choose how soon captions appear

- **The admin page has a Shortest phrase slider.** OpenEar normally listens for at least
  5 seconds before a pause ends a phrase. That can now be lowered to as little as 1
  second, while captions are running, and the PC remembers it. Captions come sooner, with
  a few more wrong words: on 42 minutes of recorded narration, 5 seconds got 2.0% and
  3.5% of words wrong in two recordings, and 1 second got 3.3% and 4.4%. The default is
  still 5. The ten-second limit is fixed, because cutting people off mid-sentence is what
  really hurts accuracy. Contributed in pull request 1.

## 0.13.2 — Full speed on laptops

- **Windows no longer slows OpenEar down.** Windows 11 treats a program with no window
  as background work and can run it on a laptop's slow, power-saving cores. On a 13th
  generation Core i5, captioning ten seconds of speech took about seven seconds. OpenEar
  now asks Windows for full speed, and the same speech takes under one second. It applies
  to OpenEar only and changes no Windows setting.

## 0.13.1 — Stopping OpenEar no longer stops other programs

- **`openear.bat` looks for exactly port 80.** Its search for the server also matched
  any port beginning with 80, such as 8088, which is where vMix's web controller
  listens. With vMix running, `start` reported OpenEar as already running and quit,
  and `stop` or `restart` force-closed vMix, which then lost its cameras. The search
  is now exact, and `stop` only closes the program on port 80 if it is OpenEar's own
  Python.

## 0.13.0 — Start OpenEar from a shortcut, and a setup that installs on new Windows 11 PCs

A volunteer should be able to run OpenEar without typing commands, and setup should
work on the PC a church actually has, which these days is often a new Windows 11 laptop.

- **Setup offers shortcuts on a first install.** It asks whether to put an `OpenEar`
  folder in the Start menu, on the desktop, or both. The folder holds **Start OpenEar**,
  **Stop OpenEar**, **Restart OpenEar** and **OpenEar Admin**. Start, Stop and Restart
  open a window that shows the result and waits for a key. Closing it leaves OpenEar
  running. Restart is how a microphone plugged in after starting shows up. Running
  setup again to update never creates or removes shortcuts. OpenEar never starts
  itself with Windows.
- **Setup confirms before it installs anything.** It lists every answer and asks
  `Continue?`. Answer `n` to go through the questions again.
- **Setup installs with Windows 11 Smart App Control turned on** (0.12.2). Packages are
  installed through Python's own signed program instead of an unsigned helper that
  Smart App Control blocks. Nobody has to turn the protection off.
- **Model downloads wait and retry when Hugging Face throttles them** (0.12.3). An
  anonymous download can be refused with "Too Many Requests". Setup now waits, up to
  about 24 minutes across several tries, and resumes where it left off. It counts the
  translation model as finished only when the server's own completeness check accepts
  it. A permanent refusal (a missing file, access denied) still stops immediately.

## 0.12.1 — The QR code works on Android phones

- **The admin page's QR code now points at the server's IP address** instead of its
  `.local` name. Many Android phones cannot open `.local` addresses, so the code
  worked on iPhones and failed on Android. The address is read fresh every time the
  admin page loads.

## 0.12.0 — Captions only, or captions plus translation, chosen at setup

Most churches want captions, and until now they could not have captions without the
translation engine: every start loaded a 3.3-billion-parameter translation model onto
the graphics card, whether or not anyone ever chose a language. On a PC shared with
streaming or video software, that model competes for video memory with everything
else on the card. Translation is now something a church chooses.

- **`setup.bat` asks one question: captions only, or captions plus translation.**
  Captions only is the default. It never loads the translation model and never touches
  the graphics card — measured per process on Windows, it uses **0 MB of video memory**,
  through live transcription, against about 4.6 GB with translation. The answer is kept
  in `mode.json` and read at every start; run `setup.bat` again to change it.
  `setup.bat --captions-only` and `setup.bat --translation` answer without asking.
- **`setup.bat` no longer needs an NVIDIA card.** It used to warn that the system would
  be unstable without NVIDIA drivers and cancel unless you typed `y`, so "no graphics
  card needed" was not true of the installer. Captions only never asks about graphics
  cards. Choosing translation on a PC without an NVIDIA card is refused before anything
  is installed, with the reason. Captions only also skips the translation model, a 13 GB
  download.
- **English captions no longer wait for the end of the sentence.** Each phrase goes to
  English readers the moment it is transcribed, ahead of any translation. English used
  to be held until a later phrase supplied a period — translation needs whole sentences,
  so English readers paid translation's wait without using it, and a phrase cut off
  before a hymn or a prayer could fail to appear at all. Translated captions still arrive
  a sentence at a time. The 5-to-10-second phrase is unchanged: it is what makes the
  captions accurate.
- **The speech model is pinned to the processor.** It always ran there, but only because
  two GPU providers failed to load first and printed a page of errors at every start; a
  PC that happened to have their libraries would have moved speech onto the graphics card
  without a word. The errors are gone, and the speech model loads in about 3 seconds
  instead of 7.
- **The admin page shows the mode.** When translation is not running it says why — this
  PC is captions only, or translation could not start and here is the error — and locks
  the language switches instead of offering languages that would arrive in English.
- **Phones are only offered languages they will actually receive.** A language saved on a
  phone from an earlier visit that is no longer offered now falls back to English on the
  server as well as on the phone. The language menu hides itself when English is the only
  choice.
- **`openear.bat start --captions-only` or `--translation`** overrides the recorded mode
  for one run. Unknown flags are refused instead of silently ignored, and `restart` now
  passes its flags on — it used to drop them.

**Upgrading:** an install from before this release has no recorded mode, so it starts as
**captions only**. If you use translation, run `setup.bat` once and choose translation,
or run `setup.bat --translation`. Your enabled languages are kept.

Also fixed:

- The admin API returned its errors with HTTP 200, so the admin page never showed a
  single one. A capture device that cannot run at 16 kHz is now explained, with the
  workaround, and the server no longer reports capturing when the device failed to open.
- `openear.bat` printed the admin address as `/admin.html`, which does not exist. It is
  `/admin`.
- `setup.bat` checked `%errorlevel%` inside blocks, where cmd expands it before the
  command runs, so the virtual-environment and remote-tools failure checks could never
  fire.
- `SETUP.txt` said English captions have "zero added latency". It now explains the delay
  and why it is there — and a tip for the first sentence of a service.
- The documents gave the translation model's download as 3 GB or 5.5 GB. It is **13 GB** — it is
  stored at full precision and made smaller only when loaded. The setup guide, the README
  and setup's own messages now give the real sizes: about 2.5 GB for captions only, about
  16 GB with translation.
- An interrupted translation download left a folder that was trusted forever, and the
  failure was blamed on the graphics driver. The server now checks the model's files, not
  just its folder. When translation cannot start, the reason names the actual cause — no
  NVIDIA card, a full graphics card, or missing files.
- **The server no longer downloads the translation model at startup.** It used to, if the
  model was missing — before opening its port, so captions stayed down for the whole 13 GB
  download, the start command gave up after three minutes, and starting again killed the
  download halfway. Captions now start at once, the admin page says the model is missing,
  and `setup.bat` (which resumes an interrupted download) is where it is fetched.
- Removed `download_model.py`, a leftover Whisper downloader that nothing called and that
  could not run.

## 0.11.1 — Tracker ids name the type, not the project, and the ship gate is a boolean

The tracker shipped yesterday used a project prefix and a four-value severity scale.
Both were superseded the same week, so this brings OpenEar in line before the habit set.

- **`OE` / `OF` / `OT` → `BUG` / `FEATURE` / `TOOL`.** The prefix carries the *type*.
  One tracker file per project already implies the project, so a project prefix is the
  Jira convention solving a problem we do not have. **The 0.11.0 entry below cites
  `OE-001`; that is now `BUG-001`, and the entry carries `was: ["OE-001"]` so the old
  id still resolves in the bench's search.** Released history is not rewritten.
- **Severity replaced by one `blocking` boolean**, which *is* the ship gate. A boolean
  has no spelling — the previous scale could be written `high` and silently fail to
  satisfy a gate matching `HIGH`.
- **The gate excludes `kind: TOOL`** and reads the whole tracker rather than the
  filtered view. Both directions are negative-tested: it goes green when the blocker
  closes, and a blocking `TOOL` entry cannot turn it red.
- **`where` lost its `TOOLS` value** — `kind: TOOL` already said it, and one fact
  stored twice is two facts that can disagree.
- **The status set is closed and now splits resolutions by kind.** A bug can close
  `BY DESIGN`, `UPSTREAM`, `NOT REPRODUCIBLE` or `DUPLICATE`, never `DECLINED` —
  declining is taste, and a bug is fact.

## 0.11.0 — A bug tracker and a workshop, because OpenEar has users now

*A stranger installed this off the public repo and put it in a Sunday service. That
changes what the project owes.*

A church outside our own found OpenEar, stood it up themselves, and sent a defect
report. First external user, first bug report, and the first time the ship gate has had
anything real to guard.

### Added
- **`docs/bugs.json`** — the tracker. One file, kept alongside the code (not in the
  repository), carrying its own legend. Series are `OE` (bug),
  `OF` (feature request), `OT` (tools, harness and setup). Sections are DERIVED from
  status, never stored.
- **`workshop/serve.py`** — a read-only tool-bench on **port 8002**. Pure standard
  library: no venv, no npm, nothing to install, so it runs on the Mac where the
  reading happens as happily as on the CUDA box.
- **`workshop/bugs.html`** — the bench. Ship gate at the top, then Active / Deferred /
  Closed, filterable and searchable.

### Notes
- **Read-only is a property of the code, not a flag.** There is no write route on that
  server to disable, so every write verb answers 501. Bugs are filed by hand because
  triage is a judgment, and a judgment does not go in a form.
- **Verification here is `dev` and `live`, not `dev` and `build`.** OpenEar has no
  packaged artifact — it runs from source on hardware the church owns, so the real
  deployment *is* the second verification target.
- **The ship gate currently reads red.** OE-001 is open at HIGH: starting the server
  while VMix is running takes VMix down, and it cannot see its cameras afterward.
  Workaround confirmed (start OpenEar first); cause unconfirmed pending logs.
- **`server.py`'s header was false and is rewritten.** It claimed v0.5, described
  faster-whisper on the GPU, and named a constant that does not exist — none of it
  true since the Parakeet switch.

---

## 0.10.0 — Model comparison at corpus scale, and a registry so we never test one twice

*First full evaluation: NLLB-200 stays. And the real finding isn't the model — Korean
congregants receive a materially worse sermon than Spanish ones.*

### Added
- **`build_corpus.py`** — turns sermon manuscripts into a translation test corpus.
  Rejoins hard-wrapped lines, drops structural scaffolding (titles, citation headers,
  section heads, stage directions), segments by sentence to match what the translator
  actually receives, and refuses to write outside a gitignored directory because sermon
  manuscripts are pastoral material.
- **Head-to-head comparison** (`--compare NAME=FILE`) — every system's output for the
  same source in ONE blind, shuffled, unlabelled worksheet. Scoring systems in separate
  sittings produces figures that look comparable and are not, because judge calibration
  drifts and that drift gets attributed to the models.
- **Chunked worksheets and panel merge** (`--chunk-size`, `--merge`) — judging at scale.
  Every chunk carries its own calibration controls, and a chunk whose judge failed them
  is **dropped and named** rather than averaged in. One rubber-stamping judge in a panel
  of twelve would otherwise be invisible.
- **`MODELS.md`** — the evaluation registry. Every model tried, its licence, its scores,
  its speed, and the verdict, including the rejects. A measured model is a settled
  question; this file exists so nobody re-opens it on a hunch a year from now.

### Measured
192-segment sermon corpus, 24 judges, 960 judgments, **0 chunks rejected**:

| | NLLB-200 3.3B | MADLAD-400 3B |
|---|---|---|
| Spanish | 87.3% | 87.4% |
| Korean | **72.9%** | 70.7% |
| Speed (ko) | **0.28 s/seg** | 0.73 s/seg |

**No model change.** MADLAD ties in Spanish, loses Korean, and runs 2.6× slower in the
language that already performs worst.

### Notes
- **Small corpora don't just add noise — they invert.** An 8-segment pilot had MADLAD
  *ahead* in Korean (79.1 vs 77.5). At 192 segments that reversed. We would have
  switched models on a backwards result.
- **The headline finding is a 14-point gap between languages**, not a 2-point gap
  between models — and the failure kinds differ. Spanish loses vocabulary; Korean loses
  *claims*, including several outright inversions where the translation asserts the
  opposite of the source.
- **Scripture scored near-perfectly in both languages.** It is the preacher's own prose
  that degrades.
- No change to captioning, translation, or the client. Still bench equipment.

---

## 0.9.0 — Segment IDs make source/translation pairing exact

*Fixes the logging mismatch that forced translation scoring to guess. Adds Spanish
verification: 95.0% adequate, against Korean's 77.5%.*

> **Note on release headings.** From this release forward, headings describe the change
> rather than naming a theme. A changelog is read by
> someone deciding whether they care, and "Second Language" does not help them decide.
> Earlier entries keep their names — those releases had genuine themes.

### Fixed
- **The text logs were never 1:1, and nothing said so.** `source-en.txt` recorded every
  incoming speech-recognition *fragment*, while `translated-<lang>.txt` recorded one line
  per completed *sentence*. The translation buffer merges several fragments into a
  sentence before translating, so a ten-fragment stretch produced eight translations and
  the files silently disagreed. The pairing was destroyed at write time and no downstream
  tool could recover it — which is why scoring had to guess by character length, and why
  it guessed wrong on real data.

  Both sides now log the **same unit** — the completed sentence — each stamped with a
  shared, monotonic **segment ID**. Pairing is exact by construction rather than
  reconstructed afterwards.
- **A guard that was documented but never implemented.** `check_untranslated` claimed in
  its own docstring to skip same-script language pairs, and did not. Every test until now
  was English→Korean, where the scripts differ, so it had never fired. The first
  English→Spanish run flagged all eight segments as "possibly untranslated" — Latin text
  in a Latin-script target — and reported **0.0% structural integrity for a translation
  that scored 95% adequate.**

### Added
- **`--rebuffer-source`** — replays the server's sentence-buffering rule over a legacy
  fragment-level log, making historical runs comparable instead of unusable. This is what
  turned the March 2026 Korean log from "80% delivery, two segments vanished" into its
  true reading: 100% delivery, one damaged segment.
- Three more calibration controls covering same-script pairs and confirming cross-script
  detection still fires. **Twenty-one controls total.**

### Measured
Same source, same model, same parameters:

| Language | Delivery | Structural integrity | Adequacy |
|---|---|---|---|
| Spanish | 100% | 100% | **95.0%** |
| Korean | 100% | 87.5% | **77.5%** |

- The gap is the expected one: Spanish is close to English in structure, Korean is
  verb-final and must restructure — and restructuring is where clauses fall out. Spanish
  kept the clause Korean dropped, kept "shadow" in "valley of the shadow of death", and
  chose a register-neutral verb for "he's using us" where Korean chose one closer to
  *exploiting*.
- **The offline path was validated against production before any of this was trusted:**
  re-translating the same source to Korean reproduced the March service log byte for byte.

---

## 0.8.0 — "Accuracy Check"

*A percentage that actually means "how much of the sermon got through."*

0.7.0 built the gauge and pointed it at delivery — did every source segment produce
output of a plausible size? That catches content vanishing, but a fluent mistranslation
sails through it at 100%. This release measures the thing itself: **did the meaning
arrive?**

The judge deliberately lives *outside* the tool. The harness emits a blind worksheet, a
judge fills it in, the harness ingests and scores. That keeps the result auditable (the
questions and answers are files you can read), keeps the judge swappable (a capable model
today, a local one later, a native speaker if we ever get one), and keeps whoever built
the pipeline from being its own unblinded grader.

### Added
- **Blind judging worksheet** (`--worksheet-out`). Segments shuffled, system identity
  stripped, hidden calibration controls salted in. A judge scores each pair 0–100 with a
  category and a one-line note.
- **Worksheet ingest and scoring** (`--worksheet-in`). Produces an adequacy percentage,
  a category breakdown, and a per-segment list of everything that scored poorly.
- **Judge calibration that needs no gold translation.** We cannot manufacture a known-
  *correct* translation for an arbitrary language, but we can manufacture known-*wrong*
  ones from the data itself: a source paired with a different segment's translation
  (must score near zero), and a source paired with the first 40% of its own translation
  (must score well below the real segments). A judge that fails either is rubber-stamping
  or blind to omission, and **the run is voided rather than reported** — a number from a
  broken instrument is worse than no number.
- Five more self-test controls covering the validation itself: a judge scoring everything
  100 is rejected, a judge blind to truncation is rejected, a discriminating judge is
  accepted, and an unfinished worksheet is rejected. Fourteen controls total.

### Notes
- **First adequacy figure on real data:** the 2026-03-26 Korean service log scores
  **60.6% adequate**, judge calibration passed.
- **That figure is not translator accuracy, and the report says so.** Two segments scored
  `wrong` because the heuristic aligner handed the judge mis-paired source and target;
  the judge correctly scored a bad *pairing* near zero. Layer 2 inherits Layer 1's
  uncertainty. Excluding those, the same judgments give roughly 77%.
- **Defects found that no string metric can see:** `이용하다` for "he's using us" (adequate,
  but connotes *exploiting* — wrong register for a sermon); 은혜의 의롭다는 것은 garbling the
  theological term "justifying grace"; 어둠 for "shadow of death", losing the Psalm 23
  allusion.
- **The bottleneck is now alignment,** not judging. When segment counts disagree, pairings
  are guessed by character length, and length cannot see meaning. Fixing that is the next
  real piece of work — ahead of any further layers.
- No change to captioning, translation, or the client. Still bench equipment.

---

## 0.7.0 — "Instrument"

*We can measure translation quality now, instead of having opinions about it.*

OpenEar has had translation accuracy figures before — roughly 97% for Spanish, 85% for
Korean. They were real, and they were produced by a person reading parallel text side by
side once. That meant they could not be re-run, could not be compared against a later
version, and could not answer the only question that matters when you change something:
*did that make it better or worse?*

This release turns that measurement into a tool that writes its answer to a file.

### Added
- **`score_translation.py`** — translation integrity scoring. Takes source and translated
  text, one segment per line (exactly what `--log-text` already writes), and reports how
  much of the source survived. Emits markdown and JSON.
  - **No dependencies.** Standard library only — no model, no network, no API key, and
    **no reference translation required.** It runs anywhere, forever.
  - Reports **delivery rate** (pure arithmetic on segment counts) separately from
    **structural integrity** (which depends on per-segment alignment), because the first
    is always trustworthy and the second sometimes is not.
  - Detects dropped segments, merged segments, suspiciously short output (the fingerprint
    of a lost clause), text left untranslated in the source script, and empty output.
- **`--self-test`** — nine calibration controls run against deliberately corrupted
  fixtures. If the tool stops detecting a defect it is built to catch, it fails loudly and
  declares its own numbers untrustworthy. An evaluation tool that has never been shown to
  catch a known defect is an opinion generator, not an instrument.

### Notes
- **First measured baseline.** Our own 2026-03-26 Korean service log scores **80.0%
  delivery, 60.0% structural integrity**. Ten English segments produced eight Korean
  ones, and the clause *"into the richness of a good creation that God is actively
  working to restore"* never reached the listener. Nothing reported a problem at the time.
- **Scope, stated honestly.** This measures *delivery, not quality*. A fluent
  mistranslation scores 100%. It is a floor, not a grade. Per-segment meaning judgment is
  the next layer.
- **A known limitation, measured rather than assumed.** When segment counts disagree,
  pairings are heuristic and can be wrong — character length cannot see meaning, and on
  the log above the correct alignment scores *worse* than an incorrect one. The tool says
  so in its own report rather than presenting guesses as findings.
- No change to captioning, translation, or the client. This is bench equipment.

---

## 0.6.0 — "Landfall"

*The project comes ashore on macOS.*

OpenEar was built Windows-only and had never been opened on a Mac. As of this release,
**macOS is a supported development platform**: the repo is edited, versioned, and
documented there, while the app itself continues to run on the CUDA box. Development and
execution now live on different shores, deliberately — the models require CUDA, and no
amount of unified memory substitutes for it.

This release is mostly about making that split safe rather than accidental.

### Added
- **macOS as a supported development platform.** Repo work, docs, and client editing all
  happen there now. The app remains Windows-only to run; that is by design, not neglect.
- **`.gitattributes`** pinning the line-ending policy for every platform.

### Fixed
- **Windows batch and PowerShell scripts could be checked out with LF line endings.**
  `openear.bat` and `setup.bat` were stored LF in the repository, so a fresh clone on a
  Windows machine without `core.autocrlf=true` produced files `cmd.exe` cannot parse.
  This does not fail cleanly: labels and `goto` break, execution falls through into
  whatever branch follows, and variables come back empty — which can turn a
  narrowly-targeted process kill into an indiscriminate one. `*.bat` and `*.ps1` are now
  forced to CRLF on checkout on every platform, so the hazard cannot recur regardless of
  how any individual machine's git is configured.
- **`kill_openear.ps1` was LF on disk** — the same hazard, already present in a script
  whose entire job is stopping processes. Now CRLF.
- **Whole-tree line-ending churn.** The working tree reported 2,902 changed lines across
  12 files containing zero actual content difference, an artifact of a CRLF working copy
  meeting an LF repository. Normalized.

### Changed
- `models/` (~12GB of downloaded model weights), `.DS_Store`, and `openear.pid` (runtime
  state written at server start) are no longer trackable.

### Notes
- No change to captioning, translation, the client, or the admin console. Behavior on
  Windows is identical to 0.5.1.
- Verified on the reference box: Parakeet ASR and NLLB-200 3.3B both load, CTranslate2
  reports 2 CUDA devices, and the server serves on port 80 to phones on the LAN.

# ProjectWorldWide monitor: design

## Brief

- Subject: ProjectWorldWide. One language model pre-trained across three supercomputers (LUMI, Snellius, Frontier) with DiLoCo between sites and a central aggregator.
- Audience: the people running the campaign. They open this to answer four questions fast: is it training, who is in, is it learning, how much is left.
- Job: a clear overview first; the detail for one site one click away. Everything that cannot be answered from the sources is removed, not shown as a blank.
- Assets: W&B export of `central-aggregator` (199 rounds), scanner and DARL fixtures, planner output, the throughput registry. No imagery.
- Constraints: real fields only, every number carries a unit, hue means site and nothing else, state never by colour alone, each source shows its age.
- Assumption: "now" is the last W&B round (22 Aug 2026, 06:18 CEST), because the page reads recorded data and has no live clock.

## Concepts considered

| | A. The river (material) | B. Three clocks (place) | C. The ledger (formal) |
|---|---|---|---|
| Idea | Three machines are tributaries of one river. The page is the river; you read the run by moving a gauge along it | Kajaani, Amsterdam and Oak Ridge keep different hours; the page is a 24 h dial per site and the queue is "time until this machine wakes" | The corpus is 2,692 blocks; the page is that ledger, one mark per block |
| Anchor | Elastic membership: sites join and leave, and the tokens of a round are literally the sum of what each site sent | The three sites sit in three time zones on two continents | DARL counts exactly 2,692 blocks in four states |
| Signature | Drag the gauge: the headline, the numbers and the site list all re-read the run at that moment | Dials sweep; night shades the queue | Blocks fill as sites commit |
| Screenshot | Three coloured streams, a dry gap, and a sentence above it | Three dials | A field of marks |
| O / fit / feasibility / portability | 4 / 5 / 4 / 2 | 3 / 3 / 3 / 3 | 3 / 4 / 3 / 3 |

Picked A. It answers "who is in and how fast" in the figure itself, it uses the one fact that is special about this run (membership changes while training continues), and it gives a single driver, time. C lends its plain counting to the corpus section.

## Concept card

```
Idea:        Three machines are tributaries of one river; you read the run by moving a gauge along it.
Metaphor:    A river gauge station. Streams join and leave; width is tokens per round; a gap is a dry bed.
Signature:   The gauge. Move along the river and the headline, the readings and the site list re-read the run there
             (driver module, pointer and keyboard scrub; it falls back to the latest round when released).
Emotion:     Calm certainty: it is flowing, and these are the machines carrying it.
Motion verb: Flow downstream. Things arrive from the left along a line and ease out long. Nothing bounces.
Screenshot:  The river with its dry gap under the sentence "Snellius and Frontier are training together."
```

## System

- Palette (gauge-station chart paper): paper `#f3f4f0` ground, ink `#0f1113`, muted `#555b61` (AA on paper), line ink at 14%, curtain ink. No accent colour: the only colour is the three streams. LUMI `#007aff`, Snellius `#b97a00`, Frontier `#c2187a`, checked for contrast on paper and for separation under simulated deuteranopia, protanopia and tritanopia.
- Type: Instrument Sans, one variable family. Display voice is the condensed cut (width 75 to 82, weight 600, tracking -0.035em, leading 0.95) for the headline, the readings and the site names. Text voice is the normal width at 17 px / 1.5. Small labels 13 px. Tabular figures everywhere a number can change.
- Grid: 12 columns, margins `clamp(1rem, 3.2vw, 3rem)`. Everything hangs from the left margin; readings sit on four equal columns; the figure is full width because time runs the whole way across.
- Rhythm: statement, figure, readings ledger, index list, split numeral and bar, colophon. No two neighbours share a layout family.
- Shape: square corners everywhere. Only site dots are round.
- Motion: one ease (expo out), 0.5 s small, 0.9 s large, 60 ms stagger. Reveals are left-to-right wipes and rules that draw from the left. Primary links answer by letting an ink line flow in from the left while the arrow travels; rows shift downstream. Page changes: the gauge line sweeps the content away left to right in paper colour, carrying the name of the page it is heading to; the header stays put.
- Idle: a current runs through every stream that is live at the latest round, at a speed proportional to that site's tokens per round. Paused off screen and under reduced motion. The 404 page stays still on purpose: its stream is dry.
- Smooth scrolling (Lenis) is left out on purpose: this is an instrument people scan, and native scroll is the fastest.
- Clock: GSAP ticker only.

## Composition

```
Overview                                        Site
[brand ............ Overview LUMI ...]          [brand ............ nav]
Latest round, 199 of 199 · recorded export      Latest round ...
SNELLIUS AND FRONTIER      | loss  | eval  |    (dot) SNELLIUS
ARE TRAINING TOGETHER.     | tok/s | B tok |    Training with Frontier.
~~~~~~~~~~ river, full width ~~~~~~~~~~~~~|     ~~~~ its stream, the rest ghosted ~~~|
---- train loss, same time axis ----------|     tokens this round | drift | rounds
LUMI      Absent since round 104       >        Queue   probed shapes, median wait (stale)
Snellius  Training with Frontier  6.55 >        Speed   registry, seq/s by GPU count
Frontier  Training with Snellius 13.11 >        Next site >
Corpus  1,870 of 2,692 blocks  [bar] (stale)
colophon: run, queue and corpus, left out
```

The first screen at 1440 by 900 holds the whole overview: sentence, four readings, river and loss.

## Genericness test

A generic model would land on a dark dashboard of equal cards with a tab bar. Changed: no cards and no tabs; a sentence is the headline; one figure carries membership and throughput together; sites are an index list, not three equal cards; fields with no source are removed.

## What was removed, and why

- Hardware screen (MFU, TFLOP/s, peak memory, per-site tok/s): no source holds a single value for them.
- Components sheet, run table, lease strip, plan timeline, exclusions list, partition tables: detail that did not help answer the four questions. The planner's horizon ended before the run, and the partition figures were quoted from a README.
- Learning-rate, drift and perplexity charts, sparkline tiles, range and axis switches, the fixture/export toggle: one river and one loss line replace them. The gauge reaches every round.
- Dark theme: one committed theme, chart paper.

## Decisions

- Data rules kept from the original brief: real fields only, a unit on every number, hue means site only, state is a glyph plus words, a missing value shows a dash with its reason, stale sources are marked and their marks dimmed, gaps are never bridged. The dash is the one deliberate exception to the "no em dash" copy rule, and `audit.mjs` warns about it.
- `robots.txt` disallows crawling: this is an internal instrument.
- Stack: static HTML built by `build.mjs` (the previous page was one vanilla file; no framework was added). GSAP is the only library. `serve.py` serves `dist/` with clean URLs and a real 404.

## QA record

- Pass 1 (outside critic, evidence only): 7.5 overall. Its reading of the idea matched the concept card.
- Changes after pass 1: site pages got display-size values and tall bars; site readings moved beside the name; step buttons and a touch caption; a real "no round" state inside the gap; scrolling under a resting pointer no longer scrubs; the black curtain became the gauge sweep with a persistent header; hatched "no data" slots for Frontier; the dash for a missing value is drawn, with hidden text, so it is no longer a character in the copy; glossary lines for nat, drift ratio and planner pick.
- Not done, on purpose: tapering a stream over several rounds where a site joins or leaves. Each round is a measured width; a taper would draw tokens that were not sent.
- Pass 2 (fresh critic): 7.7 overall. Pass 3 (fresh critic): 7.8 overall: Design 7.5, Usability 8, Creativity 8, Content 8.
- Changes after pass 2: speed shown as two large figures; Frontier's missing data keeps the row grid; label plates above the gauge; white dashes keyed in the caption; one page now wipes into the next behind the gauge line (cross-document view transition, with the earlier sweep as fallback).
- Changes after pass 3, not re-scored: a click holds a round so the rows below can be read for it; drift ratio to four decimals so sites differ; one compact "Queue and speed" block for a site with no source; the river is whole behind the page wipe.
- Left open from pass 3: the loss curve sits low on its log scale (a cut axis would hide the first rounds); the footer is plain; the wipe always runs left to right.

## Live and earlier runs (branch main; river-v1 is the single-export version)

- Source: the W&B project, read by `poller/poll.py` once a minute. One file per aggregator run in `data/runs/`, an index in `data/index.json`, the state of the feed in `data/feed.json`. The key sits in `~/.config/pww-monitor/wandb.env`, outside the repository, and is never written into a page.
- A run is listed when W&B holds its rounds with round times. Left out and counted on the Runs page: per-site worker runs, aggregator runs without a round, one run written afterwards without round times.
- Pages: `/` is the live run, or the most recent run when none is live. `/runs/` lists every run as its own small river. `/runs/<id>/` and `/runs/<id>/<site>/` are a run's overview and site pages.
- The concept is unchanged: one river per run, read with the gauge. A run's sites come from the cluster ids W&B holds, so a run has one, two or three streams. Two allocations on LUMI share its blue at two depths.
- Live rules: present tense and white dashes only while W&B reports the run running. An ended run is written in the past tense and nothing moves at rest; that stillness is the decision, the dashes mean "training now". The status line counts "last round N min ago" and "W&B read N s ago". An open page reloads in place, without its entrance, when its run gets a round, but never under a reader who holds an older round. When the feed has not been read for four minutes a live page says so and dims its panels.
- Removed with the fixture: the corpus bar, queue waits and measured speed. They came from a test fixture of 19 Aug and the services behind them (DARL, the scanner) cannot be reached from this machine. Site pages show what the site itself reported to W&B instead: throughput, model FLOPs utilisation, peak GPU memory, power of one GPU.
- Loss axis: log scale from the run's own lowest to highest loss, so the curve uses the whole height.
- Critic on this build (fresh, evidence only): 7.7 overall. Design 7.5, Usability 8, Creativity 7.5, Content 8. Taken from its list afterwards, not re-scored: one site alone fills at most half the river and a hairline marks every tenth round; the first nav item is "Overview" everywhere; the strip scale note sits in the column head; a stopped feed is said in the status line in ink; the footer says what the project is.
- Tried and dropped: one width scale across all runs. Two runs have rounds twenty times larger, so every other run became a hairline. Width is scaled per run and the Runs page says so.
- Left open: site pages look much like the overview; state glyphs read as checkboxes.
- Checked with `qa-live.mjs` on a simulated running run: status line, move to a new round, no reload while a round is held, dimming when the feed stops.

## Tabs of a run

- Pages: the top bar is Overview and Runs on every page. Each run has its own tabs: River (`/runs/<id>/`), Training (`/runs/<id>/training/`), Hardware (`/runs/<id>/hardware/`); a site page adds its site as a fourth tab. The gauge drives every tab.
- River answers who is in, Training whether it is learning, Hardware how fast. One question per tab is the rule for adding anything.
- Training: loss (train solid, eval dashed), global batch size as levels, learning rate, on the river's time axis under a thin band of the river. The batch chart is left out when the size never changed, and the caption says so. Readings: train loss, eval loss, learning rate, batch size by site. Closes with the settings of this run.
- Hardware: one chart, tokens a second per site. The table follows the gauge: throughput, compute per rank (TFLOP/s), model FLOPs utilisation, power of one GPU, ranks. TFLOP/s has no chart: it has the shape of throughput.
- Site page: its numbers are read against the total they are part of. Power over the run sits here, because one GPU's draw compares least between different machines.
- The model is the same in every run (all worker runs agree), so it is shown once, with the list of runs. W&B holds no architecture fields; only name, flavour, tokenizer, sequence length, dataset and optimizer are shown.
- New fields read from W&B: `train/lr`, `train/global_batch_size`, `train/global_batch_tokens`, `train/steps_this_round`, per site `tflops_per_rank`, `dp_degree`, `batch_size`; the aggregator's config (eight settings, no hosts or paths) and the worker runs' config (fourteen settings, paths cut to their last part) in `data/workers.json`.
- "N of M planned" in the status line: M is the planned steps per site over the steps of a round, when every round had the same number; otherwise the line reads "N of N". The aggregator's own round limit is a row in the settings.
- Chart labels stand in one margin right of every plot (`--gut`), so no line runs through them and the gauge sits at the same place on every page.
- Two critics (fresh, evidence only) judged "informative, too much or too little" per page: 7.65, then 7.75 after the first fixes. Cards in `.jury/` (not in git). The fixes after the second card are not re-scored.
- Left out on purpose: time per round, which site a round waited for and why a run crashed (the last two are not in W&B); peak memory and batch per site in the Hardware table (kept to five columns).
- Checked with `qa-tabs.mjs` (gauge on every tab, desktop and phone) and `qa-live.mjs` (simulated running run, tabs included).

## Branch `dashboard`: the board

Brief from the owner: the text of the river pages is too big for the people running the campaign. They want every current figure at once, in a compact dashboard, with little scrolling.

- One page per run instead of four. `/` is the board of the current run, `/runs/<id>/` the board of any run, `/runs/` the list. The Training, Hardware and site pages are gone; their content is on the board.
- Reading order of the board: the status line and one sentence (is it training, who is in), a row of eight figures (is it learning, how much is left), then the run over time on the left and every site for one round on the right. The settings of the run close the right column.
- The nine figures: train loss, eval loss, throughput, tokens trained, learning rate, global batch size, round time, round interval, rounds left. Round interval is the time since the round before; it stands next to the logged round time because that is less than half of it. Rounds left adds a time estimate only while the run is live.
- The site table has thirteen rows per site: state, tokens this round, batch size, drift ratio, throughput, compute per rank, model FLOPs utilisation, power of one GPU, peak GPU memory, ranks, rounds taken part in, last round taken part in, tokens contributed. An absent site says so in its state row; its other cells are a dash.
- The charts share one time axis and one gauge: the river as a band, loss, throughput per site, power of one GPU, global batch size (left out when it never changed, and the caption says so), learning rate. The gauge still rewrites every figure on the page; in a stretch with no round every figure reads "No round".
- Type: the sentence 22 to 28 px, a figure 26 px (22 px on a phone), table cells and chart titles 13 px, captions and axis labels 12 px, nothing below 12 px. From 1680 px wide every size grows by an eighth. Nothing larger than 32 px.
- The side column has a constant width, so the charts do not move when the gauge changes what the table says.
- Runs list: one line per run, with started, rounds, tokens, time, the settings that differ, the strip, the loss at the end and the state.
- One-screen check, `qa-dash.mjs`: at 1280x720, 1366x768, 1440x900 and 1920x1080 all figures of the board are above the fold (48 of 48 for a three-site run). On a phone the eight figures come first, then the charts, then the sites.
- Live check, `qa-live.mjs`, against a simulated running run: unchanged behaviour (quiet reload, held round respected, stale feed dims).
- Kept from the river: the palette, the type family, hue = site only, the gauge as the one driver, the dash with a reason for a missing value.
- The loss chart of the board has its own scale: it is cut at 1.4 times the lowest loss, so the part that still moves can be read. The first rounds leave the plot at the top and the title says where the cut is. Eval is a grey line, train black.
- A chart's unit stands once, in its title; the labels at the right are numbers only. The batch chart spreads its levels over the plot instead of starting at zero, so their names do not touch.
- A round that is not the latest sets the status stamp in bold ink. A crashed run has a filled box with a cross, a finished one an open box with a tick.
- The runs list always shows aggregator learning rate and momentum (a momentum of 0 was dropped before), and a dash where a run logged no steps or link.
- The status line opens with the state as a label: filled for Live and Crashed, outlined for Finished. The word carries the state, not the fill.
- The gauge tag carries the train loss of its round, so a phone reader sees a figure while dragging. A diamond on the time axis marks the gauge at rest.
- Train loss carries the lowest loss up to that round. The learning rate is written the way the configs write it (3.00e-4) and is named "Site learning rate", because the aggregator has its own.
- Two critics on this branch (fresh, evidence only): 7.7 and 7.7. Both answer the owner's question the same way: every current figure is above the fold at 1366x768, 1440x900 and 1920x1080, and no text is too big. Cards in `.jury/` (not in git). The fixes after the second card are not re-scored.
- Not followed, on purpose: dropping batch size, compute per rank or the power chart (the owner asked for every statistic); swapping the learning rate for a derived loss trend (the owner asked for the learning rate; a trend over noisy rounds would mislead); a time estimate for runs that are not live; splitting the charts around the site table on a phone (they share one gauge); hiding table rows on a one-site run (the table keeps one shape).

## Several W&B projects

- `WANDB_PROJECT` in the settings file may name several projects, separated by commas; the first is the one in use now. Since 2026-12-11: `pww-diloco-20k-v2,pww-diloco-20k-elastic`.
- Every run and worker run belongs to one project (`project` in `data/index.json`). The Runs page has one group per project, each with its own model section, because "all worker runs agree" only holds inside a project. The planned rounds of a run come from the worker runs of its own project.
- A run that W&B reports as running but that has not logged two rounds has no page. It is named in a bar on the Overview and as a row in its project on the Runs page, with its start time. Open pages reload when such a run appears or gets its first rounds (`wait` in `build.json`).
- A project with no run that has rounds no longer stops the build.
- The poller tells an aggregator from a worker by its logged keys; a run named `central...` that has no `round` key yet counts as an aggregator without rounds, not as a worker.

## Horizontal axis: time or tokens trained

- One control above the charts, "Horizontal axis" with two buttons: Time, Tokens trained. The choice is kept in the
  browser (`localStorage['pww-axis']`) and applies to every page with charts.
- Every figure is drawn twice at build time (`.ax-time`, `.ax-tok`); the switch only shows one layer, so it needs no
  reload and the charts keep their height.
- On the token axis a stretch without rounds has no width. A dashed line crosses every chart where one was, and its
  length stands in a row of its own between the gauge label and the band. Where two labels would touch, the longer
  stretch keeps its label; the other shows while the gauge stands at its line.
- Token ticks give the count and, where it fits, the time that count was reached. The gauge label gives round, tokens
  trained and time.

## Corpus progress

- Source: the corpus server's own W&B run in the same project (`darl-corpus-progress-<name>` belongs to
  `central-aggregator-<name>`). The poller stores it in `data/corpus/<id>.json`; only block counts and four settings
  (`num_blocks`, `block_size`, `max_epochs`, `seq_len`) are kept.
- Shown for the round the gauge is on: the last corpus row logged up to that round (at most 150 s older). The latest
  round of a live run shows the latest row. The time of the row is printed ("logged 11 Dec, 20:23").
- One bar of all blocks in five states (committed, pending, leased, unassigned, quarantined), told apart by pattern,
  not colour, each with its count. Pass, percent of this pass, percent of all passes. Per site: committed of granted,
  in hand, lost · unmerged · expired, taken over by · from.
- No value: a round before the corpus log began shows a dash and "Not logged before <time>"; a run without a corpus
  run says so in one line. Nothing is filled in.

## A site nobody named yet, one site alone, and a run that waits

Added on 11 December 2026, after run v2-28b trained on one site with the W&B id `etp`.

- **etp has its own hue.** `--etp: #00a39a`, a teal. It was tested with the palette validator against the other three
  site hues (LUMI blue, Snellius ochre, Frontier magenta) on the page ground: worst pair for colour-blind readers is
  ΔE 9.1, for full colour vision 16 or more. Against the ground it has 2.8:1, below 3:1, so it never stands alone:
  the site name is printed next to every dot and band. The display name stays `etp`, the id W&B holds, until someone
  gives the machine's name. A site with an id not in the list still falls back to grey.
- **One site alone (tabs version).** The band of a run with one site is taller (`.river.strip.solo`, 4 to 6 rem), so
  the first chart on the overview is not a hairline. The dashboard keeps its height: it has to fit one screen.
- **A live run that waits.** W&B marks a run `running` until it ends, so "Live" alone can be untrue for a reader.
  When the newest round is older than 2.5 times the usual interval (the same rule the status line already used),
  the page says so in three places: the headline reads "Waiting for the next round from etp.", the status reads
  "Live run v2-28b, waiting for a round." (dashboard: the badge turns hollow and reads "Live, waiting"), and the list
  of runs reads "Live, waiting". The dot goes hollow, so the state is never colour alone. The readings of the latest
  round switch to the past tense. Nothing is invented: the rule only compares the page's clock with the time of the
  newest round, in `ages()` (client) and at build time (`R.stalled`). The reader gets it through `rd.setStalled()`.
- **Dashboard: settings as a band.** "Settings of this run" left the right column and became a full-width band of
  three columns under the charts and the site table (`.dgrid` area `set`). The two columns above now end at about the
  same height, and the chart column no longer has an empty area under it.
- **The wordmark is a word joke.** In "ProjectWorldWide", "Wide" is wider than the rest: "ProjectWorld" is set at the
  narrowest width of Instrument Sans (75%), "Wide" at its widest (100%) and then drawn 1.6 times as wide
  (`scale: 1.6 1` on `.brand .w`, weight 520 so the stems stay level). The typeface has no width above 100%, so the
  stretch is deliberate and limited to these four letters. The link text is still "ProjectWorldWide monitor" for
  screen readers and search. Asked for by the owner on 11 December 2026.

## Site names and finished corpus passes

Added on 13 December 2026, when Frontier joined run v2-28b as `frontier-a`.

- **Site names follow one rule.** W&B names an allocation of a machine `<machine>-<part>`, such as `lumi-b` or
  `frontier-a`. It is written "<Machine> <PART>" ("Frontier A", "LUMI B") in the machine's hue. A B part takes the
  deeper shade of that hue (`--lumi2`, `--snellius2`, `--frontier2`, `--etp2`), so two allocations of one machine in
  the same run stay apart. The deeper shades were tested against their base hue for colour-blind readers (ΔE 14 or
  more). Between them they are close, so a run with two machines that both have a B part relies on the site names,
  which are printed next to every dot and band. A machine that is not in the list keeps its id, with the part in
  capitals ("jupiter A"), in grey.
- **Finished passes.** The corpus readings follow the round the gauge is on. A pass can end while no site is training,
  as both passes so far did (12 Dec 13:32 and 13 Dec 13:15), and then no round ever carries the end state, such as the
  7 quarantined blocks. So the corpus keeps one line under its key: "Finished passes: Pass 1 ended 12 Dec, 13:32:
  2,685 committed, 7 quarantined." The time is the first corpus row in which every block was committed or
  quarantined; the counts are the last row of that pass. The dashboard writes it shorter ("Pass 1 ended 12 Dec,
  13:32, 7 quarantined") to keep its one screen.

## Power: one GPU, the highest reading, and the whole site

The training code used to send one reading of one GPU when the round was reported, during the WAN pause.
Newer training code (branch `power-per-round` in ProjectWorldWide) reads every GPU every 10 steps and
sends, per site and round: `power_watts` (mean per sensor over the round), `power_watts_max` (highest
single reading), `power_watts_site` (the sensors' means added up) and `power_sensors` (how many).

- The poller keeps all four as `watts`, `wmax`, `wsite`, `sens`.
- "Power of one GPU" says which kind of number the round carries: "W, mean over the round" or
  "W, one reading". Older rounds are not relabelled as means.
- "Power of the whole site" (kW, "from N sensors") and "Highest GPU reading" appear once the run has a
  round that carries them. Before that they would be a row of dashes on every page, so they stay out.
  After that, a round without them shows the dash with "Not reported by this round".
- The site page then has eight hardware readings in four columns, and a whole-site power chart above
  the one-GPU chart. The hardware tab's column is "Power": the site in kW where the round has it,
  else one GPU in W, each cell with its unit.
- The dashboard table gets two rows, "Power of the whole site, kW" and "Highest GPU reading, W", on the
  same rule.
- On LUMI one sensor covers a card of two GPUs, so "from N sensors" is half the ranks there. The note
  under the readings says so. If it equals the ranks, the driver reports the card on both halves and the
  site figure is doubled: that is visible on the page, not hidden.

### Change: the per-GPU mean is not shown

The training code's per-GPU round mean (`power_watts` from the newer code) is never shown. A run with the
newer fields shows "Power of the whole site" and "Highest GPU reading" only; the build drops `watts` for
every round that carries `wsite`, so the one-GPU chart keeps the old single readings only.

### Change: power only while training, for every round

A power reading taken when a round is reported is not shown anywhere: at that moment the site waits for
the merge and its GPUs are idle. Power on every page is what the GPUs drew while they trained.

- Where the training code sends `power_watts_site`, that is used.
- For older rounds the poller (`poller/gpupower.py`) reads W&B's own GPU monitoring of each worker run
  (every 15 s or faster, all GPUs of the node that logs). A GPU took part if its utilisation reaches 20%
  at the 90th percentile of the run; a sample counts only while those GPUs average 50% or more; a sensor
  is a GPU whose power reads above zero (an MI250X card counts once). Per round: the mean of the site's
  summed draw over the counted samples since the round before, and the highest single GPU reading.
  Cached per worker in `data/gpu/`, per run in `data/power/`.
- A site with more ranks than GPUs on the watched node is left out rather than undercounted. Frontier's
  runs carry no GPU monitoring, so its older rounds have none.
- Values from W&B monitoring say so in their unit ("W&B monitoring"). A round without a value shows the
  dash with "Not measured while training".
- Power readings appear on every site page of a run once any site in it has power.

## Change: two live runs at the same time

When more than one aggregator run is live, the overview no longer jumps to whichever merged last. It
stays on the live run that started last, and a list above it names every live run: its latest round
and time, the sites in that round, the train loss, and a link to the other run's pages. A run with
no round yet keeps its own line ("is live and has not logged a round yet"); it gets pages from its
second round on, because one round gives no interval, rate or river to draw.

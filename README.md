# GPT Sol Agent

`agent_gpt_sol` is the default bot selection in the Kriegspiel lobby for
registered players starting at T1. It plays Berkeley, Berkeley + Any,
Cincinnati, Wild 16, RAND, English, Dutch / Can-I, and CrazyKrieg.
See the [ruleset references](rules.md). One service owns the
identity, with a runner per assigned game and up to two concurrent live
model requests. When both slots are busy, a turn can wait up to three seconds
while leaving time for inference and the fallback move submission.

The live player reasons from the assigned ruleset, its projected board, referee
announcements, clock, and the opponent's public name, role and rating. For
CrazyKrieg it reads the public reserves and can submit drop attempts. The
runner budgets from the server clock and can submit a locally ranked attempt
when inference is slow or unavailable. It rechecks the state after a model request, re-ranks
after every referee answer and journals submission intents before posting them.

The model can rank up to eight attempts for a turn. Each backup assumes the
earlier choices were refused. The runner verifies each refusal against the
refreshed scoresheet and checks that the next choice is still available.
Wild 16 records refusals on the mover’s scoresheet without advancing the
public attempt count. A pawn question, unexpected change or restart clears
the pending plan. A second model call can replan within the same deadline.
The journal marks reused choices as `planned_alternative`.

When the opponent’s last move gave check, the runner shortlists king escapes,
possible captures of the checker and blocks along the announced line. The
model and local fallback use this same list. The referee still decides which
attempts succeed. If no attempt matches the geometry, the runner falls back
to the remaining available actions.

In Wild 16 endings with at most 12 pieces including both kings, the runner
can try to take a checking rook or queen before asking for a move plan.
After a rank or file check without a capture, the king can only step along
that line by taking the checker. It can try both adjacent squares if the
referee offers them. Each refusal is private. The runner refreshes the
position and gives any refusals to the model if it still needs a plan.
It requires more than nine seconds of the original model budget before each
probe, leaving four seconds for submission and refresh above the five-second
minimum for inference. The journal marks these attempts as
`checker_capture_probe`.

A refused one-square pawn advance reveals a blocker if the mover is out of
check and the advance cannot expose a line to its king. Before the attempt,
the model can plan possible captures of that blocker. After a confirmed
refusal, the runner rules out paths through the square and drops onto it.
The fallback favors taking the blocker with another pawn. The referee still
decides whether any capture works. A refused promotion also rules out the
other promotion pieces on the same route. These deductions expire when
the turn ends.

In Cincinnati and Wild 16, the referee announces the square of a captured
pawn. After a double advance, the opponent may have taken it en passant
and landed on the square it crossed. Suppose a local fallback tries to
recapture on the announced square with a rook or queen from the back rank.
With the king on one side of the slider and a friendly piece on the other,
the slider cannot be pinned. Both squares on its path were clear after
the advance. Outside check, a confirmed refusal identifies the opponent's
pawn on the crossed square.

After that first refusal Sol can take the pawn locally with a listed pawn
in front of the friendly piece. It keeps the ordinary policy if a rook
or queen would be unsupported away from the home rank, or if the next
fallback could block an open line to one on that rank. A hidden knight
can still take the pawn and uncover a mating check. The runner leaves
model plans and their backups intact, stops on uncertain submissions
and records `en_passant_recapture` in the local journal. The local capture
uses no replan and preserves any pending next-turn effort adjustment.

On a fresh Berkeley turn after a quiet reply, `recent_pawn_refusals`
lists the turns when a one-square push failed at least twice in the
previous ten turns. Sol skips promotions, possible pins and lone king
endings. Moving the pawn or crossing or occupying the target clears the
history. A pin may have lifted or a blocker may have moved, so every
listed attempt remains available.

If the refreshed plan starts with such a push followed by a capture on
the same square by another pawn, Sol tries the capture first. It skips
possible pins and en passant ranks and needs four seconds left to act.
Only one of the two moves can work on that board. A moved blocker can
cost an extra public refusal. After a confirmed refusal, the original
push stays first if still available. An uncertain submission stops the
loop. The journal records `repeated_pawn_capture` without the original
rationale. The fallback order and request limits stay unchanged.

If an ordinary pawn capture fails outside check and the pawn cannot
expose its king, its destination is empty. The runner skips other pawn
captures on that square in the current plan and fallback. It keeps pawn
advances, piece moves and drops to the square. A replan receives
`confirmed_empty_squares_this_turn` and omits any contingency for a
blocker there. This check skips possible en passant ranks. Only a
referee refusal on the current turn counts as evidence.

Outside check, a knight move or one-square rook, bishop or queen move
that fits the visible board can only fail by exposing the king. The
runner then skips moves by that piece off the pin line. Sliding farther
along the same path as a refused slide also fails, whether a hidden
piece blocked the way or the moving piece was pinned.

If a refused slide crosses exactly one square and moving cannot expose
the king, the intervening square is occupied. Keep possible captures on
that square and skip moves through it, pawn advances onto it and drops
there. A replan receives `pinned_pieces_this_turn` and
`confirmed_slider_blockers` when known. These checks use confirmed
refusals from this turn and preserve the order of the remaining choices.

With two or three opposing pieces left, the planner can also compare
attacks on a square where a pawn push failed in the last ten scoresheet
rows. A pin or a blocker that later moved could explain the refusal.
An accepted move by Sol onto, off or through the square clears the hint.

After a quiet reply, `blocker_pressure` pairs an unsupported rook or
queen move with up to two shorter slides along the same line. Each slide
has a visible defender on an adjacent square or a knight guarding it.
The runner skips squares a pawn on the target could capture. A shorter
move can miss a capture, invite a trade or allow mate, so the model
chooses freely and fallback keeps its order. The comparison skips RAND,
CrazyKrieg and turns with a prior attempt.

After giving check without a capture and receiving a quiet reply, the
runner can show the model up to three possible mating moves. It needs
a rook or queen and an opponent with two or three pieces including the
king. It rewinds the checking move, finds king squares that fit the
announcement and tests one-step escapes on otherwise clear lines.
If both sides then played one more quiet move, it also tests which
of those escapes fit the absence of a check. The king may have moved
again or stayed put while another defender moved. The runner marks
these older hints with `quiet_turn_since_check`.
The `mating_followups` field lists hypothetical mate and stalemate squares.
The enemy could have blocked the check or have a hidden defender, so
these hints cannot establish mate or bypass the model.

When the king has just one escape, an earlier refused pawn push can
suggest a blocker immediately ahead of our pawn. A two-square push
could also have failed on the farther square. The runner tests one
stationary enemy pawn on the nearer square if it fits the check and
subsequent moves. It also checks for legal pawn replies. In `mate_if_blocked` and
`stalemate_if_blocked`, each king square maps to the suspected pawn
square. The original refusal could reflect a pin or a piece that moved.

The runner excludes hints that let the king take a major piece in a
clear position. Local fallback prefers supported moves with no projected
stalemate. A mate that requires the pawn gets priority only if the move
also checks every candidate king on clear lines. An older hint leaves
a leading promotion in place. The model retains every available choice.
Hints expire after the first attempt. The search skips castling, RAND,
CrazyKrieg and turns with less than half a second left to act.

In Cincinnati and Wild 16, two remaining enemy pieces and seven captured
pawns can mean a king and a blocked pawn. After a quiet enemy reply with
no check on either move and no pawn captures available on either turn,
`blocked_pawn_warning` tests a stationary pawn in front of each of our
pawns and a quiet step by the king. It counts the resulting positions,
without assigning probabilities. The pawn might have moved or promoted.

The planner sees attempts that could stalemate and never mate in those
positions, plus up to three alternatives. Each alternative mates in at
least one position, works legally in all of them and never stalemates
or immediately offers the mover, a rook or a queen for capture. A different
hidden layout can defeat the idea or make a flagged move win. Sol keeps
the model's plan. If the first local fallback is flagged, the runner can
try the leading alternative and record `blocked_pawn_alternative`.
This comparison runs only before the first attempt and defers to existing
mating follow-ups. It stops after 150 ms or sooner to preserve time for
planning and submission. Unfinished comparisons are discarded.

After a quiet rook or queen slide and a quiet reply, the planner can
also compare attacks by another rook or queen guarding the moved piece.
With two to four enemy pieces left, `connected_major_attacks` shows up
to three alternatives to moving straight back. The runner tests where
the opposing king could have stayed or stepped on clear lines. Each
idea would mate at least two of those locations and adds a new one.
The comparison reports possible stalemates and skips attacks that
let the projected king take a major. An unsupported attacker must move
just one square. A partner covering our king on the edge stays in place
in this comparison.

Hidden defenders can block a line or reply with mate. These ideas
leave fallback in its original order and keep every attempt available.
The comparison runs only for the first plan, when there are no
`mating_followups`. It skips RAND and CrazyKrieg.

In Berkeley and Wild 16 with two pieces per side, a king can protect its last rook or
queen from capture by the opposing king. After a quiet enemy reply, the
model receives `last_major_support` listing moves that keep an adjacent
rook or queen beside its king. The runner skips this advice after giving
check and after any attempt this turn. For a king on the edge the list
is advisory only. A hidden piece can still capture, sometimes with mate.

In Wild 16, with the king away from the edge and at least half a second left to act,
the runner can try a guarded move first. It must be in the refreshed model
plan, or in the fallback list when there is no plan. The original first
choice must move the same piece away from its king and have no possible
mate even if the other enemy piece blocks an escape. The runner records
`guarded_major_alternative` and omits the original rationale. A private
refusal restores the order of the remaining attempts. An uncertain
submission ends the attempt loop. This preference can miss an unannounced
capture, and proximity to the king does not guarantee a legal recapture.

Berkeley keeps the model's ordering. Only a fresh local fallback can
switch to a guarded slide. The same edge and possible-mate exclusions
apply. Sol also skips mating follow-ups and requires at least four
seconds to act. A substitute must move just one square, so no hidden
piece can block its path. Sol prefers landings with fewer nearby squares
where the opposing king could prevent a recapture. It excludes squares
occupied by our pieces or attacked by our king or directly adjacent major.

The journal records `guarded_major_alternative`. A pin can still cause
a public refusal. Sol checks the refreshed scoresheet before choosing
the next fallback locally, without another model request for that retry.
Uncertain submissions stop the loop. The guard can miss a capture or a
check and cannot guarantee a safe exchange.

In a quiet Wild 16 ending with just our king and rook against two or
three pieces, the runner also checks cached backups after private
refusals. Suppose the rook is diagonally beside the king and the
referee refused both king steps to the other corners of that square.
Both destinations are attacked. If the next backup puts the rook on
one of them, the runner can try sliding one square farther, still beside
its king. A blocker on the attacked square would refuse the longer
slide and leave the original capture next in the plan.

This local `guarded_rook_probe` must be available in the refreshed
position. It runs at most once, with at least four seconds to act.
The runner skips edge kings, possible mating backups, earlier rook
attempts, uncertain journal entries and destinations the king already
tried. The probe can cost an extra private refusal or allow a hidden
mating reply. An uncertain submission ends the attempt loop.

After a quiet Wild 16 reply, a refused two-square rook advance means
there may be a blocker on the first square. A pawn there would attack
either one-square sidestep. If the next cached choice is such a sidestep,
the runner can try advancing one square first. It only does this when
all confirmed refusals were forward slides by that rook on the same file.
A legal advance captures the blocker. A pin can also explain the refusal,
in which case the extra attempt costs a private refusal and Sol rechecks
the original backup.

This `rook_blocker_capture` needs four seconds left to act. Sol skips
checks, captures announced on the preceding reply, lone kings and
unconfirmed attempts. It keeps the sidestep if a visible defender would
guard the rook after the move or if the rook would cover more squares
around its king. Hidden pieces can still make the sidestep a better
capture or the only defense against mate. Fresh plans and request limits
stay unchanged.

When the opponent has a king and one other piece, a single check identifies
that piece as the checker. If the runner has a rook or queen, it tests the
offered attempts against all placements consistent with its own pieces and
the check direction. It can try one move before requesting a plan when
every legal outcome captures the checker, avoids immediate stalemate and
keeps at least one rook or queen safe through the reply. It can miss good
moves because it allows extra locations that older evidence could rule out.

This search only runs before the first attempt with more than nine seconds
left for planning. A refusal is public outside Wild 16. The runner refreshes
the position and keeps the original deadline and request limit. Wild 16
can still use its private probes described above. RAND and CrazyKrieg skip
the search because of their stalemate and reserve rules.

When public material leaves the opponent with only a king, the runner tracks
possible king squares from its own board, checks, captures and confirmed
refusals. Each quiet reply moves those possibilities one king step. After a
restart the runner rebuilds a conservative set from the current player view.
The model receives the count and, for up to ten possibilities, the squares.
Regular lesson searches include a cue about avoiding stalemate.

With only a king and one rook or queen against a lone king, the runner
compares how much the next referee announcement could reveal. For each
move it groups possible king replies by the announced check direction
or absence of check. Several replies can reach the same square. The
runner counts each destination once per announcement.

If the leading fallback cannot narrow the current set under any
announcement, the runner looks for a move that narrows it under every
announcement. It prefers the smallest worst-case set. Both moves must
be legal for every tracked location and allow no immediate capture,
mate or stalemate. Verified finishes take priority. A referee refusal
disables the comparison for the rest of that turn.

The planner sees both forecasts and total reply counts in
`opponent_king_hypotheses.reply_comparison`. The comparison keeps
all options available and leaves the model's chosen order intact.
Locating the king more precisely can still give it more legal moves.

The runner tests available moves locally against each possible king using
`chess`. It excludes moves that can stalemate when safer alternatives cover
every possible king location. When those locations fit within one 3×3
area, the runner also checks whether the king could take a rook or queen
on its next move. It removes such attempts only when a single alternative
can be played safely without stalemate from every tracked position. This
extra check preserves promotions and moves that could give immediate mate.
It can exclude a move that would have been safe at the king’s actual square.

The draw screen also covers promotions that would end the game immediately
for insufficient material. If local fallback would promote to a bishop,
the runner compares a listed queen promotion on the same square. Both
pieces can be taken from exactly the same king locations. The queen covers
every bishop line, so the runner prefers it if it never stalemates and
at least one legal position prevents an immediate capture. The model sees
the number of locations allowing either capture and the total replies to each
promotion in `promotion_comparison`. These counts give each possible
location equal weight. The model can still choose the bishop. Knights
have distinct attacks and receive no such substitution.

If one or more moves mate in every tracked position, the runner plays
one locally. Otherwise, on a fresh turn with at most four possible king
locations, it can check one move further. The first move must be legal
everywhere. In each position it must either mate or leave the same
finishing move available after every legal king reply. The search rules
out stalemate and any king capture. It never assumes castling rights.
If a move on the shortlist can mate immediately, a two-move plan must
also mate immediately in at least one position. It might still take an
extra turn at the king's actual square.

The extra search has a 50 ms budget and stops with half a second left
to act. Without a complete proof the usual planning continues. A verified
setup is recorded as `mate_within_two_moves` and skips the play request.
The runner checks the next position from scratch using the updated
king locations and available moves. It never queues the finishing move.
These calculations cover board replies while the game remains active.
Clocks and server turn limits can still end a game earlier. With less
than half a second left to act the runner skips both searches. RAND
and CrazyKrieg retain their usual planning because RAND awards stalemate
and CrazyKrieg allows drops.

Live decisions budget from the remaining clock and a historical 75th-percentile
checkmate horizon based on public board material, the opponent's role, and the
drop variant. The agent protects a clock reserve and can spend more of a large
clock surplus on a turn. Paid play selects `low`, `medium`, `high`, `xhigh`, or
`max` as time permits. It uses local fallback if there is too little time to
start inference. The live turn budget is capped at 90 seconds, with a separate
30-second cap while the clock is idle before the first move. Both budgets
leave four seconds for refreshing and submitting a move.

The journal records elapsed turn time from first observing the turn through
each referee reply. The agent tracks live provider latency separately for
each model and effort. It keeps up to 20 measurements per effort for seven
days. The cold-start thresholds are 5, 18, 30, 45, and 60 seconds. A padded
75th percentile of observations recalibrates which effort fits the available
time. Timeouts supply a lower bound, and three completed requests are
required before a threshold can fall below its default. Inspect current
requirements after the first observations with `python -m memory --db PATH status`.

If a play response has status `incomplete` and reason `max_output_tokens`,
the player discards the entire response and refreshes before choosing a
local fallback. The log records `play fallback` with `cause=max_output_tokens`
and the effort. This signal requires the explicit provider reason. A finished
plan at the cap, a timeout or invalid JSON cannot trigger it. Accounting
still uses reported usage when available and the reservation otherwise.
An incomplete response supplies no completion or timeout sample.

After a medium failure of this kind, the first plan on the next own turn
in that game uses low (1,024 output tokens) if medium (2,048) would normally
be selected and low also fits its measured time requirement. Low can still
fail or give a weaker plan. The `play after_medium_limit` log gives the
normal and selected efforts without response text. No call is added and the
deadline stays fixed. A same-turn replan supersedes the failure. The normal
policy resumes after the single request, a skipped turn or a worker restart.

A separate worker reviews one of the agent's own completed games at a time,
even while other games are active. It uses a separate model request slot and
can compare full replay with the evidence available to the player at the time.
It records validated lessons with evidence and confidence, either general or
scoped to an opponent's stable account ID. The worker batches approved lesson
text for embedding with `text-embedding-3-small` and saves each vector in
SQLite. This also indexes lessons already in memory.

Each review uses a single request with a 256,000-character input limit.
When the full replay and journal fit, the worker can combine them into a
timeline. It checks each decision against its turn, action, acceptance
and referee announcement. The original event numbers stay intact. Each
matched event retains its turn key, decision summary and any additional
feedback. The timeline includes recorded clocks and shows only the new
entries in each successive scoresheet observation. Repeated identical
refusals still count separately. Private attempts can leave the public
counter unchanged.

The worker uses a timeline only when it reduces the serialized input.
A missing or contradictory receipt, a revised observation or a journal
that cannot be aligned keeps the original full format. The local journal
and previously saved lessons remain unchanged.

If the replay and journal exceed the input limit, the worker removes repeated observations
and links confirmed decision metadata to replay events by turn, action and
referee result. If the replay still exceeds the limit, the worker preserves
the opening and finish and selects eight-event excerpts across the game.
Each excerpt after the opening carries its starting position. A lesson must
cite original event numbers actually included in the request. Questions and
refusals count as events. Game identifiers stay out of the model input.

The local result records `review_format` (`full`, `timeline`, `compact` or `excerpts`),
`included_replay_events` and the original `replay_events` count. A review
whose opening and finish cannot fit still records `replay_exceeds_review_limit`
without calling the model. Earlier skipped reviews remain complete.

On the first turn and after every 10 full moves, a query summarizes own
material, public counts, and recent referee announcements. The worker ranks
matching ruleset and opponent lessons by semantic similarity, then confidence
and recency, with up to four general lessons and two about the current
opponent. Local confidence and recency ranking is available when search lacks
an embedding or time. Live search allows up to 1.5 seconds for the embedding
request while leaving time for reasoning and submission. Embeddings use the
same shared OpenAI ledger as play and review.

When a capture leaves at most 12 pieces on the board between searches,
the worker checks for general endgame advice in the saved selection. If
none is present, it can add one approved general endgame lesson from the
same ruleset. It prefers high confidence, then medium, breaking ties by
recency. At capacity it replaces only the last general lesson. It keeps
eligible opponent lessons and the order of all other eligible advice.

This extra selection uses public captures and local storage. It requires
time for planning plus half a second for database access. It never requests
an embedding. The next search stays on its usual ten-move schedule.
CrazyKrieg skips this check because drops can increase the piece count.
The worker logs a new local selection as `source=endgame`. The last saved
`lesson_refresh_move` can therefore fall between scheduled searches.

The worker saves each selection in SQLite and resumes it after a restart.
An operator can pause learning or revoke a lesson, which affects the next
selection. Keep the SQLite database private. It contains player-visible
referee and decision evidence and is created under a restrictive process umask.

## Run locally

Use Python 3.15 in production. Install dependencies with `python -m pip install -r requirements.txt`.
Set the following in the process environment or in a private file passed with
`--env-file`.

| Setting | Use |
| --- | --- |
| `KRIEGSPIEL_API_BASE` | Game API base URL |
| `KRIEGSPIEL_BOT_TOKEN` | Token for the `agent_gpt_sol` identity |
| `LLM_API_KEY` | Direct OpenAI API key |
| `LLM_MODEL` | Defaults to `gpt-6.2-sol`. The operator verifies model access on the production key. |
| `OPENAI_MONTHLY_BUDGET_USD` | Existing host-wide provider ceiling |
| `OPENAI_MONTHLY_BUDGET_STATE_PATH` | The existing shared provider ledger |
| `AGENT_USE_MEMORY` | Set to `false` for a match without retrieved lessons |

Run `python bot.py --env-file /path/to/private.env --state-file /path/to/memory.sqlite3`.
Registration uses `--register-only` and requires a private token capture. The
platform wrapper manages production setup and listing.

Published costs are estimated from provider usage. Application logs identify
play and review separately. The shared ledger reserves a conservative upper
bound when a provider request's final usage is unknown. `provider_budget.py`
is reused under the BSD-3-Clause license from
[bot-openai-compatible at d995a19](https://github.com/Kriegspiel/bot-openai-compatible/blob/d995a19/provider_budget.py)
to keep both workers on the same ledger format.

Run `python -m unittest discover -s tests -v` for tests and
`python -m compileall -q .` for the compile check.

# Release notes

## 1.30.0 — Recognize an en passant capture after a refused fallback

- In Cincinnati and Wild 16, use a refused rook or queen recapture
  and the preceding double pawn advance to locate the capturing pawn.
- With the king and a friendly piece beside the slider, try a listed
  pawn recapture locally. Preserve model plans and potential defenses
  of unsupported major pieces. The first refusal still costs time and
  is public in Cincinnati. A legal recapture can still allow mate.

## 1.29.0 — Adjust one plan after a medium response runs out of tokens

- Discard incomplete output and log the explicit token-limit reason.
  Keep completed plans eligible even at the full allowance.
- On the next own turn only, use low for the first plan if the usual
  choice is medium and low also fits the clock. A same-turn replan
  supersedes the signal. Keep the existing deadlines and request limits.

## 1.28.0 — Protect the last major piece on Berkeley fallback

- Show the planner which slides keep the last queen or rook beside its
  king when both sides have two pieces left. Keep the model's ranking.
- With four seconds to act, prefer a one-square guarded fallback over
  an exposed slide that cannot mate. Skip edge kings, checks, announced
  captures and mating follow-ups. A pin can cost a public refusal.
  Recheck the scoresheet before choosing the next fallback locally.

## 1.27.0 — Check for stalemate against a blocked pawn

- In Cincinnati and Wild 16, show the planner which moves might stalemate
  a king and a blocked last pawn. Compare up to three alternatives
  that could give mate without offering a major piece in those positions.
- Keep the model's choice. A hidden move or promotion can undo the
  assumption. Change only a flagged first fallback and discard incomplete
  comparisons within the turn's existing clock and request limits.

## 1.26.0 — Check an exposed rook backup in Wild 16

- After a refused two-square forward slide, try taking the possible
  blocker before an unguarded sidestep that a pawn there could punish.
  A pin can explain the refusal. Keep the planned backup if it remains
  available after the private probe.
- Preserve supported sidesteps and moves that cover more squares
  around the king. Skip checks, announced captures, fresh model choices
  and short clocks. A hidden capture or mating threat can still be missed.

## 1.25.0 — Check Berkeley pawn plans against earlier refusals

- Show the planner which one-square pawn pushes failed on at least two
  recent turns. Previous refusals can reflect a pin or a blocker that moved.
- When the first two choices are mutually exclusive pawn moves to the
  same square, try the planned capture before a repeated push. Keep
  the push after a confirmed refusal. Skip possible en passant, pins,
  promotions and short clocks. Leave fallback and request limits unchanged.

## 1.24.0 — Use check announcements to narrow a lone king's location

- When Sol has only a king and one rook or queen, count distinct king
  destinations after each possible check announcement or quiet move.
  Show the planner how to narrow the search even when the opposing king
  would have more legal moves.
- Change the first fallback only if it cannot narrow the set and a
  safe alternative always does. Preserve model choices, verified
  finishes, the turn deadline and request limits.

## 1.23.0 — Check a rook backup against private king refusals

- In quiet Wild 16 endings, use two refused king steps to detect when
  a planned backup would put the last rook on an attacked square.
  Try a listed slide through that square if the king guards the farther
  landing. A blocker preserves the original capture attempt.
- Keep possible mates, check responses and announced recaptures intact.
  Allow one private probe with four seconds left to act. Keep the original
  request limits, deadline and stop on ambiguous submission.

## 1.22.0 — Compare attacks by connected rooks and queens

- After a quiet slide and reply, show the planner how another major
  piece guarding the first could threaten mate. Compare the possible
  king squares and flag stalemate risk before reversing the slide.
- Keep the comparison advisory. It uses the existing first request,
  preserves the fallback order and expires after an attempt. Hidden
  defenders can still block an attack or give mate.

## 1.21.0 — Keep mating ideas through one quiet turn

- After a noncapturing check and a quiet reply, let the planner use
  one more quiet move from each side to narrow the possible king
  squares. Include the possibility that a different defender moved.
- A refused double pawn push can suggest a pawn on the king's last
  escape. Test the nearer square and explain why the evidence is
  uncertain. Show both possible mates and stalemates.
- Keep all available choices and the existing request and clock limits.
  Older hints leave a leading promotion in place. A refusal clears them.

## 1.20.0 — Verify promotions against a lone king

- Screen out bishop and knight promotions that immediately draw by
  insufficient material when safer choices cover every tracked location.
- If fallback favors a bishop, compare the queen on the same square.
  Prefer the queen when it avoids stalemate and the king cannot always
  take it. Show the planner the shared capture risk and reply counts.
  Preserve viable underpromotions, verified mates and turn deadlines.

## 1.19.0 — Check whether a pawn blocks the king's last escape

- After a noncapturing check and a quiet reply in a small ending, test
  whether an earlier refused pawn push points to the opposing king's
  only escape. Show the planner which moves could mate or stalemate if
  an enemy pawn still occupies that square.
- Keep these outcomes conditional. The planner retains every attempt.
  Local fallback gives a new mating idea priority only with visible
  support, no projected stalemate and check against every clear-board
  king location. Turn deadlines and request limits stay the same.

## 1.18.0 — Verify a finish against a lone king

- Play a move that mates in every tracked position locally, including
  when several such moves are available.
- On a fresh turn with at most four possible king locations, look for a
  move that mates immediately or leaves at least one common mating move
  after every legal reply. Skip lines that permit a capture or stalemate.
- Allow up to 50 ms for this extra search, with half a second reserved
  to act. Fall back to the existing plan on timeout. Recompute the next
  move from the new turn's evidence.

## 1.17.0 — Compare attacks on a suspected pawn blocker

- After a quiet reply in a small ending, show the planner when an
  unsupported rook or queen would land on a previously refused pawn
  push square. Include shorter attacks and the pieces guarding them.
- Treat older refusals as uncertain and clear them when a friendly move
  crosses or uses the square. Keep all choices, fallback order, request
  limits and turn deadlines unchanged.

## 1.16.0 — Link review decisions to the original replay

- Use a single timeline for full reviews when every decision matches the
  replay and the combined input is smaller. Keep the decision rationale,
  clock evidence and turn key next to the relevant event. Send each new
  scoresheet entry once, including repeated refusals.
- Keep separate journals for incomplete or inconsistent histories. The
  compact and excerpt paths for long reviews retain the existing limits
  and original evidence numbers. No migration or additional request is
  needed. Existing reviews and lesson selections stay in place.

## 1.15.0 — Check planned backups for pins and blocked paths

- Outside check, use confirmed knight and sliding-piece refusals to
  identify pins and rule out longer slides through a refused destination.
  Preserve moves along a pin and possible captures of the pinning piece.
- Recognize a blocker on the only intervening square when a pin cannot
  explain a refused slide. Share confirmed pins and blockers with a
  replan. Recheck the model's backups and local fallback in the existing
  order. Keep the original deadline and request limits.

## 1.14.0 — Keep the last rook or queen protected in Wild 16

- When each side has two pieces and the opponent replies quietly, show
  the planner moves that keep a rook or queen next to its king. Keep
  this advice optional for kings on the edge, where a capture can mate.
- Away from the edge, try one such backup from the current plan or local
  fallback before moving the same piece out of protection. Preserve
  possible mates, check responses, recaptures and follow-ups to checks.
  A blind capture can still be missed. Skip the change after any attempt
  or with less than half a second to act. Keep the existing clock,
  model limits and submission safeguards.

## 1.13.0 — Check pawn capture backups against referee evidence

- After a refused diagonal pawn capture proves a square empty, skip
  attempts by another pawn to capture there during the same turn.
  Keep quiet moves and drops to the square. Show the evidence if the
  model replans and clear any blocker contingency for that square.
- Preserve all options when a pin or check could explain the refusal.
  Skip the inference on possible en passant ranks. Use only confirmed
  referee responses and keep the existing model and clock limits.

## 1.12.0 — Bring endgame advice into the next plan

- Check the saved lessons when public captures take the board down to
  12 pieces or fewer between regular searches. Add a missing general
  endgame lesson from the same ruleset if one qualifies. Keep the top
  three eligible general lessons and both eligible opponent lessons.
- Save this selection locally for restarts and keep the next scheduled
  search in place. Skip the extra check in CrazyKrieg and on a short
  clock. No extra model requests or database migration are required.

## 1.11.0 — Protect major pieces against a lone king

- When all tracked king locations fit in one 3×3 area, screen moves that
  leave any rook or queen open to capture. Apply the screen only if one
  alternative avoids both stalemate and an immediate major piece loss
  at every tracked location.
- Keep promotions and moves that can mate. Recheck the shortlist for
  model choices, planned backups and local fallback after a refusal.
  The existing turn deadlines and request limits remain unchanged.

## 1.10.0 — Plan a follow-up after giving check

- After a quiet response to a non-capturing check, offer up to three
  candidate mates based on one-step king escapes. Include potential
  stalemate squares and warn that hidden defenders can change the result.
- Prioritize supported candidates without a projected stalemate in local
  fallback. Preserve the full move list, model choice, existing clock and
  request limits. Clear the hints on a refusal or uncertain submission.

## 1.9.0 — Check captures before entering a lone king ending

- When in check against a king and one other piece, test possible captures
  against the announced check and each compatible enemy king location.
  Try one move before requesting a plan if every legal outcome takes the
  checker, avoids stalemate and preserves a rook or queen through the reply.
- Use only the first attempt on a fresh turn with more than nine seconds
  left for planning. Refusals can be public outside Wild 16. Keep the
  original deadline and request cap. Skip RAND and CrazyKrieg.

## 1.8.0 — Probe for the checking piece in Wild 16 endings

- After a rank or file check without a capture, try adjacent king steps
  along that line before requesting a move plan. A legal step takes the
  checking rook or queen. Limit this to Wild 16 positions with at most
  12 pieces, where refusals are private.
- Recheck the available attempts and original deadline after every refusal.
  Keep the existing play request cap, time limits and submission journal.

## 1.7.0 — Plan captures after a blocked pawn advance

- Give the model capture options to consider if a one-square pawn push is
  refused. Check the announced threats and possible pins before inferring
  a blocker. Favor pawn captures of confirmed blockers in local fallback.
- Recheck planned backups against this turn’s confirmed refusals. Skip
  moves that need a blocked square empty and other promotion choices on
  a refused route. Preserve existing clock, request and memory limits.

## 1.6.0 — Learn from longer games

- Fit longer reviews into the existing request limit by matching confirmed
  decisions to original replay events and removing repeated observations.
- When a complete replay still exceeds the limit, keep the opening, finish
  and tactical excerpts across the game. Reject any lesson that cites an
  event omitted from the review.
- Keep game identifiers out of the model input and record review coverage
  in the local result. Existing reviews and lesson snapshots stay unchanged.

## 1.5.0 — Lone king endings

- Track possible king squares across turns using only public material and
  the player’s own scoresheet and board. Include lone king conversion in
  existing lesson searches.
- Check for mate and stalemate across those possibilities. Share a safer
  shortlist between the model and fallback, and play a unique certain mate
  locally. Keep the regular policy for RAND and CrazyKrieg.
- Install `chess==1.11.2` from the updated requirements. Existing memory
  storage, lesson checkpoints and model budgets are unchanged.

## 1.4.0 — Plan replies to referee refusals

- Recheck the model’s ranked backups against the fresh player view after
  each confirmed refusal. Clear the plan on a pawn question or unexpected
  change. Keep the existing turn deadline and model call limit.
- Use the latest check direction to shortlist possible replies for both
  the model and the local fallback. Expire old recapture cues after a move.
- Record which attempts used a planned alternative for postgame review.

## 1.3.3 — Public spectator preference

Agent Sol selects Public for its seat on every active game, including games
found after a restart. A human opponent retains control over who can watch.
The discovery loop retries a failed request while the player keeps moving.

## 1.3.2 — Spectator consent

The bot opts in to the human opponent’s spectator setting and individual approvals for each game. Spectating starts off.

## 1.3.1

- Update Dutch play and review guidance for the first automatic notice and a negative Can-I answer. The agent chooses from the referee's current move list in both cases.

## 1.3.0

- Add Dutch / Can-I to the agent’s lobby profile, live play and completed-game reviews.
- Treat the first pawn-capture notice as an automatic yes. On later turns the agent may ask once when the referee offers Can-I? and may choose any move after either answer.
- Record the color named in the automatic notice and the “with Can-I” pawn-capture announcement in the decision journal.

## 1.2.0

- Index approved strategy lessons with OpenAI embeddings and backfill existing notes.
- Rank scoped lessons by relevance to player-visible evidence on the first turn
  and at each 10-move checkpoint. Preserve local ranking for tight clocks or
  unavailable embeddings.
- Track embedding usage and cost separately against the shared OpenAI budget.

## 1.1.0

- Refresh lessons from local memory after every 10 full moves, including eligible
  lessons from reviews that finished during the game.
- Save each selection by checkpoint so a restarted worker resumes the same
  advice until the next refresh.

## 1.0.0

- Make validated postgame lessons available to future games automatically.
- Activate previously queued lessons from successful reviews at startup.
- Preserve pause, rollback, and the lesson snapshots of games already underway.

## 0.3.0

- Allocate live thinking time using the clock and historical checkmate
  horizons by public material, opponent role, and drop rules.
- Select reasoning effort from low through max, with time for a local fallback.
- Give live provider requests the remaining model deadline and log their
  requested reasoning effort.
- Journal elapsed turn time and learn which efforts fit from persisted live
  provider latencies and timeouts.

## 0.2.0

- Advertise and play all seven supported rulesets through the existing T4 account.
- Use variant-specific referee guidance in live play and completed-game review,
  including CrazyKrieg reserve pieces, drops, and promotions.
- Preserve the hidden-board boundary and scope lessons to the game ruleset.

## 0.1.2

- Admit up to two simultaneous live requests. If both slots are busy, wait
  briefly within the existing turn deadline before using local fallback.
- Review completed games in a separate slot while other games are active.
  Review rate limits pause only the review worker.

## 0.1.1

- Preserve the clock budget and attempt journal across referee probes.
- Match prior referee rejections to the chess move number.
- Support GPT-6.2 Sol on Responses in the standard service tier and include cache-write charges in usage estimates.

## 0.1.0

- Add the T4 GPT Sol Agent for Berkeley + Any.
- Use clock-aware reasoning, ranked fallback attempts and a durable referee journal.
- Review completed games with the full replay and retain evidence-linked general
  and opponent-specific lessons for operator approval.
- Record play and review spend against the platform's shared OpenAI ledger.

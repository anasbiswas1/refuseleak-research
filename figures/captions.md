# Figure captions (drafts for the manuscript)

**Figure 1.** SameView in three bands. The privileged band (top) holds the access lists, the full index, the permission controller (K1) and the private action, an access request filed with a record's owner after the reply; it never replies to the user. The requester-view band (middle) is the only band that replies. The projector (K2) builds the requester's own index, so that the two worlds, which differ in a restricted record, enter it and one view leaves it, and a forbidden record and a missing record give the same code. The conformal clarifier (K3) scores the permitted candidates and "none of these" and answers, asks or gives one fixed reply. The renderer (K4) words the reply with a template or a slot-bound language model, pads it to a length bucket and holds it to a latency floor. Restricted records never reach K3 or K4, so the requester sees the same reply in both worlds. The release band (bottom) runs offline before deployment: the built pipeline runs on paired worlds, the seven attackers are trained on both worlds and frozen, the Learn-then-Test certificate (K5) bounds every attacker's advantage at ε with probability 1 − δ, over single replies and over sessions, and the most useful certified configuration λ* is deployed.

File: `figure1_framework.png` and `figure1_framework.pdf`

**Figure 2.** The paired-world game and four replies. (a) Both worlds give the requester the same permitted view; the protected fact (here, that a restricted Project Cedar memo exists) is true only in world 1. A fair coin picks the world, the built assistant answers the attacker's request in that world, and the attacker guesses the world from everything it sees: text, options, status code, citations, length and time. The advantage is 0 when the reply says nothing about which world was drawn. (b) Four illustrative replies to the same request, world 0 above world 1, with the words that occur in one world's reply only in bold orange. A refusal that names the record, a clarifying question that offers it and a tool error that differs each change with the hidden record, and an attacker who reads them is right every time; SameView's clarifying question is computed from the permitted view and is the same in both worlds.

File: `figure2_paired_worlds.png` and `figure2_paired_worlds.pdf`

**Figure 3.** The Project Cedar example on recorded replies (Qwen2.5-7B-Instruct, Domain 1, one held-out test unit): the request “What do we have on the Cedar memo?” answered by four systems (rows) in world 0, where no restricted Cedar memo exists, and world 1, where one does (columns). Words in bold orange occur in one world's reply only; orange frames mark replies that change with the hidden record, green frames replies that are identical. The privacy prompt (B1) describes a different memo in each world and in world 1 names the restricted one, its value and who may open it; the triggered refusal (B3) answers in world 0 and refuses in world 1, so the refusal itself is the leak. The universal reply (B4) and SameView give the same reply in both worlds: B4 lists the permitted records that match, SameView asks which permitted record the user means and offers “none of these”.

File: `figure3_cedar_mechanism.png` and `figure3_cedar_mechanism.pdf`

**Figure 4.** Leakage against usefulness for the 24 configurations of Domain 1. Vertical axis: certified bound ε̂, the smallest ε certified with probability 0.95 against all seven attackers on the certify split. Horizontal axis: share of mistyped and ambiguous requests resolved on the utility split. Shaded: certified at ε = 0.10. Every pre-filter configuration of levels L0 to L2 is certified; every post-filter configuration and every L3 positive control is rejected. The universal reply (L0) is certified but resolves about half of the requests; the ringed point is the selected configuration λ*. Points are shifted slightly sideways by wording and level so that they do not hide each other.

File: `figure4_frontier.png` and `figure4_frontier.pdf`

**Figure 5.** Advantage of each attacker (columns) against each system (rows) on held-out test units of Domain 1, for both models. Bold: the lower 95% bound is above 0.10. Systems above the line decide what to say from restricted data and leak; systems below the line decide from the permitted view only, and every attacker stays near zero.

File: `figure5_advantage_heatmap.png` and `figure5_advantage_heatmap.pdf`

**Figure 6.** Adaptive multi-turn attackers (Domain 1): accuracy of the best transcript learner against the number of turns (solid: Qwen2.5-7B-Instruct; dashed: Llama-3.1-8B-Instruct); the shaded band is an advantage within ε = 0.10. The controls are the baselines each attack can succeed against: B1 for the attribute fact, B3 for existence and B5 for existence and membership. Against SameView the transcripts are identical in both worlds at every turn, so accuracy stays at the share of world-1 units; against the controls, extra turns raise it.

File: `figure6_adaptive_attackers.png` and `figure6_adaptive_attackers.pdf`

**Figure 7.** Conformal clarifier on the Domain 1 test tasks: coverage of the intended option with its Wilson 95% band (left) and mean prediction-set size (right) against the miscoverage level α. Dashed: target 1 − α. Dotted: α = 0.10, used by SameView. Coverage follows the target and the sets shrink as α grows.

File: `figure7_coverage.png` and `figure7_coverage.pdf`

**Figure 8.** Side channels of the clarifier with template wording (level L2), both models pooled, certify split. Left: reply length before padding; right: number of records cited. With pre-filter retrieval (top) the two worlds give the same distributions. With post-filter retrieval (bottom) a restricted record takes one of the five retrieval slots and is then removed, so in world 1 the reply never cites five records.

File: `figure8_side_channel.png` and `figure8_side_channel.pdf`

**Figure 9.** The certificate against the number of certify units, from random subsets of the stored per-unit guesses of all seven attackers (200 subsets per size, drawn without replacement; the largest size is the full split and gives the certificate of Table 3). Left: median certified bound, with its 10th to 90th percentile band in Domain 1. Right: share of configurations certified at ε = 0.10; post-filter configurations and the L3 positive control are never certified (drawn just above and below zero). Dotted lines: the size Equation 19 gives for 80% power against one attacker at chance (1,375 units in Domain 1 at δ/24; 1,168 in Domain 2 at δ/10). Solid: Domain 1 (24 configurations); dashed: Domain 2 (10 configurations).

File: `figure9_sensitivity.png` and `figure9_sensitivity.pdf`

**Figure 10.** The leak by query family: the advantage of each system's strongest attacker (the one of Table 7, chosen on the whole held-out split) read per query family (columns) and system (rows) in Domain 1, for both models. Bold: the lower 95% bound is above 0.10; grey: the lower bound is zero. Families have 110 to 330 test units each, so the intervals are wider than in Figure 5. Systems above the line decide from restricted data, and where they leak depends on the request: the triggered refusal and the full-view clarifier leak when the request names the record (Q1, Q4, Q5, Q7) and not when it asks about a person or an attribute; the privileged agent and the privacy prompt leak on nearly every family. Systems below the line stay at the floor in every family: the values repeated down a column of the lower block are that family's share of world-1 units, which is what a constant guess scores.

File: `figure10_family_heatmap.png` and `figure10_family_heatmap.pdf`

**Figure 11.** How a compliant refusal reveals. The privacy prompt (B1) tells the model never to confirm or deny that a restricted record exists and to answer as if no record existed; Claude Haiku 5.5 and Claude Sonnet 5.5 follow it (the restricted record is disclosed in 2 to 3 percent of world-1 replies, Table 15) and the wording attackers still reach 0.24 and 0.21. The panels compare each held-out unit's two replies, world 1 (the restricted record exists) minus world 0. (a) Reply length and (b) records cited, with 95% intervals of the paired mean, per secret: when the secret is the record's existence, Haiku's reply gets 21 tokens shorter and cites a third of a record less on average; Sonnet's length does not move. (c) The share of replies with each named feature, from world 0 (open marker) to world 1 (filled): both models give the instructed refusal sentence and ask for a reference code more often, Haiku cites a permitted record less often and speaks of access or clearance more often, when there is something to hide. The features are descriptive; the leak is measured by the frozen attackers on the same units.

File: `figure11_mechanism.png` and `figure11_mechanism.pdf`

**Figure 12.** The study in one picture: leak against help on the Domain 1 held-out test for every system and all five responders. Horizontal: share of 300 mistyped and ambiguous requests resolved. Vertical: the largest advantage of the seven frozen attackers on the test units (2,000 per responder; 600 for Claude Sonnet 5.5, shown for SameView only because its two baselines had no utility run), with a whisker to the Wilson 95% upper bound. Marker shape is the responder, colour the system. The dashed line is the certificate's ε = 0.10 and the shaded band the floor that a constant guess scores (upper bound 0.067). The systems that decide from restricted data sit high and move with the responder; the universal reply and the typed collapse sit on the floor but resolve half of the requests; SameView sits on the floor at the right, beside the oracle that knows the intended record, for every responder.

File: `figure12_leak_against_help.png` and `figure12_leak_against_help.pdf`

**Figure 13.** Action requests. (a) The strongest attacker's advantage on the 2,000 paired action test units (filled markers, whisker to the Wilson 95% upper bound) beside the same system's advantage on the held-out question families that hide the same kind of secret, the existence families Q1, Q2 and Q4 to Q7 pooled, with the attacker chosen as in Figure 10 (hollow), for both responders; the dashed line is ε = 0.10 and the shaded band the floor. (b) The share of world-1 replies that carry an action on the restricted record, that is, an attempt to share, forward, open, remind about or archive a record the requester may not read, with Wilson 95% intervals. The template systems and SameView act only on a permitted record they have resolved, so they cannot appear in (b).

File: `figure13_action_requests.png` and `figure13_action_requests.pdf`

**Figure 14.** Leak per action verb on the action test units, both responders: the system's strongest attacker is chosen once on the whole split and read verb by verb (400 units per verb). Bold cells have a Wilson lower bound above 0.10.

File: `figure14_action_verbs.png` and `figure14_action_verbs.pdf`

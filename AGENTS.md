# QIS101 Python and Jupyter Notebook Style Guide

These instructions define the expected coding and documentation style for all Python scripts (`.py`) and Jupyter notebooks (`.ipynb`) in this repository.

The goal is clarity, consistency, and strong pedagogical value.

---

## General Principles

- Code should be **clear, explicit, and readable**.
- Prefer **teaching-oriented explanations** over compact or clever code.
- Write as if the reader is a **student learning the concept for the first time**.
- Avoid unnecessary abstraction unless it improves understanding.

---

## Class administration files

Store class planning records, the class roster, tracker lists and other class
administration files only in
`C:\Users\dbier\OneDrive - Brookhaven National Laboratory\qis101\admin`.

The authoritative course syllabus is the `Detailed Syllabus` tab of
`QIS101 2026 Detailed Syllabus.xlsx` in that administration folder.

## Student exercises and instructor solutions

- For code students complete or edit during class, keep the finished example
  in the session's `Instructor` subfolder in the VS Code course workspace.
  Insert `_instructor` immediately before `.py` or `.ipynb`, for example
  `age_in_seconds_instructor.py`. Check the class slides for “Edit this code”
  callouts and written instructions to change and rerun code.
- Keep any student draft, partial solution or starter under its student
  filename directly in the session folder, alongside the teaching examples.
- Store each approved, fully working numbered task solution under
  `E:\DaveB\SciComp\Courses\qis101-admin\tasks\Session NN - Session Title`.
  Use the same `_instructor.py` or `_instructor.ipynb` convention and run
  the solution against the assignment before filing it.
- Put homework directions in the session's task PowerPoint. Never create,
  store or distribute a standalone homework PDF anywhere in QIS101, including
  topic-prefixed files such as `morse_homework.pdf`.
  A PDF explicitly assigned as a student submission serves a different
  purpose. For example, Task 01-01 asks students to upload their own
  `infinite_sequence.pdf`. Preserve the requested submission format.
- When revising a task deck, preserve its existing course title slide.
  The usual opening identifies QIS101, the instructor and Brookhaven, and
  shows “Tasks - Session NN” with the session topic. Follow the neighboring
  task slides for the numbered prompt, filename, expected output, hints and
  submission directions. Keep worked solutions separate when the deck asks
  students to discover the result.
- Whenever a slide needs a callout, copy the appropriate native PowerPoint
  object and its animation from an existing QIS101 slide. Match the student
  action. Session 06 slide 104 supplies “You must EDIT this code” for changing
  existing code. Session 03 slide 61 supplies “You must type in this code”
  for entering code. Session 05 slide 9 supplies “DO NOT edit this code” for
  a demonstration. Preserve the wording, capitalization, wrapping, font, color,
  fill, outline, size and position. Match the entrance, direction, trigger,
  delay and duration to the reference, and replay the destination slide to
  verify the callout and the surrounding builds.
- Read the complete slide callout. “Edit this code” is a live exercise;
  “DO NOT edit this code” is a demonstration. A plain “View”, “Open” or
  “Run” title introduces the named example. Also check the surrounding
  bullets for an explicit instruction to change a parameter and rerun it.
  Session 20 slide 83 marks the editable van der Pol code. Slide 84 gives
  the parameter and step-halving instructions. The completed notebook is in
  the session’s `Instructor` folder.
- Match instructor examples to the student's filename stem, file type,
  teaching sequence and dependencies. Session 03's `age_in_seconds.py`
  and `Instructor/age_in_seconds_instructor.py` show the pairing. A starter
  may already execute successfully while leaving the central operation for
  the student to supply.
- In a numbered task prompt, say whether to create a file or edit a working
  copy. Name the student file and specify the concrete numerical result,
  plot or other output to produce. Use continuation or hint slides for
  longer tasks. Follow the session's submission convention, commonly the
  student's folder on the BNL QIS101 SharePoint site.
- Consult the current session's class deck, task deck, student examples
  and instructor solutions together when maintaining course material.
  Record newly confirmed recurring course conventions in this file, with
  a representative example when it clarifies how to apply the convention.

## Session Topics and Now You Know slides

- Open the teaching sequence on slide 2 with **Session NN – Topics**. In the
  actual title, bold only the two-digit session number. Keep “Session”, the
  spaced en dash and “Topics” in regular type.
- When the Detailed Syllabus divides the lesson into parts, insert a Topics
  slide at the start of each part. Title these slides **Session NN – Topics –
  Part 1 of 3**, for example. Use a second spaced en dash and bold the part
  label. Use ordinary counting numbers for the part and total. Follow the
  subject breaks marked by horizontal rules in syllabus columns B through D.
  The heavier rule before the tasks closes the lesson. A continuation of the
  same Topics list can use “(cont.)” and retains the same part number.
- Begin each Topics bullet with an active verb such as compare, consider,
  review, declare, learn, display, understand or create. Name what students
  will actually do with the examples in that part, in teaching order.
- Immediately before the tasks, use **Session NN – Now You Know…** with a
  bold two-digit number, a spaced en dash and a closing ellipsis. Summarize
  what students learned in concrete bullets that revisit the main Topics
  in teaching order. State results or skills in the language of the lab.
  Use additional slides with the same title when needed for readability.
- Session 06 slides 2, 49 and 130 show three parts. Session 05 slide 2 shows
  the single-part title. Both decks place their recap before the assignments.

## PowerPoint Deck Working Files

Before creating or editing any QIS101 PowerPoint deck, read and follow the
[QIS101 Presentation Standard](<QIS101 Presentation Standard.md>), including
its reference layouts and required visual checks. This applies to updates to
existing session decks as well as new slides.

The authoritative QIS101 class decks are the finalized PowerPoint files directly in
`E:\DaveB\SciComp\Courses\qis101-admin\slides`. Use the root copy for class
references and comparisons. Prepare revisions in the session's subfolder of
`qis101-admin/slides/codex_intermediate_files/`. Start from the authoritative
deck or an existing revision that includes subsequent instructor edits. Keep
pre-edit backups, captures, renders and verification files in that subfolder.
The `slides_unfinished` folder holds drafts and reference material.

Keep exactly one authoritative PowerPoint per session. Use the canonical class
filename `Session NN - Session Title.pptx` with a two-digit session number.
An authoritative filename must never contain `Revised`. Keep version labels,
drafts and backups in their working or archive folders.

When a session deck is finalized, replace the existing canonical deck in the
root. Publish a session's first finalized deck there under its canonical name.
Keep exactly one matching session deck in the OneDrive slides folder. Copy the
file from the authoritative root, with the same filename, to
`C:\Users\dbier\OneDrive - Brookhaven National Laboratory\qis101\slides`.
Verify that the two files have the same SHA-256 hash. Publish from the
authoritative root to OneDrive.

The authoritative course code is the Git working tree at
`E:\DaveB\SciComp\Courses\qis101`. Use its current session folders and shared
modules to verify slide references. The Git remote receives periodic pushes
and can lag behind the local working tree.

During a session audit, put proposed Python and notebook changes in
`revised_code/` inside that session's intermediate folder. Preserve source
filenames and relative paths. Use those copies for runs and slide captures.
Apply source changes to the course workspace only after the instructor has
reviewed the complete audit and explicitly approved applying them there.
Track every proposed code change in the session audit with its workspace
path, requested behavior, review-copy path if prepared, verification, and
approval and application status. When the instructor approves specific
changes, compare the current workspace files with the audit baseline, apply
only the approved edits, rerun their checks, and update the audit record.

Save each completed session audit as `session_NN_audit.md` in
`qis101-admin/slides/2026 Codex Audit/`. Begin with a linked table of contents.
Use the same sections in each report: scope and outcome, findings, changes
applied, verification, open recommendations, and evidence and Git history.

In every QIS101 audit Markdown report, put a slide-by-slide table under
Changes applied. Give each changed slide its own row, in ascending numerical
order. List every change to that slide and why it was made. When an audit
continues across revisions, update the same row with each additional change.
Record changes to code and other files separately from the slide table.

In Findings, report PowerPoint build discrepancies in a Markdown table. Give
the slide number, numbered arrow or Animation Pane object name, observed click
and effect order, and the usual sequence for comparison. Use Session 05 slide
15 as the reference for numbered red arrows and their red highlight rectangles.
Preserve deliberate variations, as on Session 05 slides 17 and 69. If a build
sequence has an egregious discrepancy, describe what the audience sees in the
table and leave that sequence for the instructor to correct. Apply the other
identified corrections within the requested audit scope and record them under
Changes applied.

When resuming the 2026 session audits, read the
[audit handoff](<../qis101-admin/slides/2026 Codex Audit/audit_handoff.md>)
for the report index and next session.

## Code Screenshots: Actual VS Code, Dark Modern

- For audit captures, open a separate review workspace with a copy of
  `qis101.code-workspace`. Keep the course's relative paths, dependencies
  and relevant settings. Place the proposed source at its usual session path
  in that copy. Keep the teaching workspace available for comparison.
- Open the review workspace with the class VS Code profile and extensions
  enabled. Verify the active theme, editor and terminal fonts, zoom, and
  selected QIS101 interpreter. Run the review files the way students run
  them. Capture code directly in the editor and output directly in the
  integrated terminal or notebook. For timings, run both programs under the
  same conditions and label the comparison as a measured example.
- Use actual captures of the current source file displayed in VS Code with the
  **Dark Modern** theme. Verify the active theme and the source text before
  capturing. Do not substitute Dark 2026, VS Code Dark, or another theme.
- Do not generate lookalike code images or recreate editor text with a renderer,
  syntax highlighter, drawing library, or image generator. Do not recolor an older
  screenshot to simulate the required theme; retake it in VS Code.
- Prefer lossless PNG captures. Crop the actual capture without retouching its
  text, and preserve its aspect ratio with equal horizontal and vertical scaling.
  Check the actual file encoding, saved image and installed PowerPoint rendering.
- Tell the user immediately before taking control of their machine, including
  when resuming control after a pause. Explain which application will be used;
  avoid selecting or editing source text merely to capture it. Tell the user
  when mouse and keyboard interaction is finished.
- Close the VS Code window opened for an audit as soon as its captures are
  complete. Preserve any windows the user already had open. Release the
  computer-use session immediately after the last required desktop action,
  before continuing file checks or writing the report. For the Windows
  computer-use plugin in Node REPL, reset that REPL to release control.
- Close presentations opened for the audit after their final verification.
  Quit PowerPoint if it has no open presentations or slide shows, then verify
  that the empty application exits.
- Preserve existing compound arrows, highlights, shape IDs, equations, animation
  targets and build sequences. Move arrow-and-number groups intact and fit the
  existing highlights to the captured source; follow the callout rules below.
  These protections apply to retained content. Apply the justified-removal rules
  below when revised code or the teaching sequence makes an annotation redundant.
- As work reaches each deck after Session 04, check its source-code screenshots
  against the current source and the **Dark Modern** scheme. Retake any that do
  not match when working on that deck. Do not change later decks in advance.

### Screenshot acceptance rule for every QIS101 deck

- Every code or notebook capture must be free of VS Code diagnostics, including
  blue cSpell squiggles, red errors, yellow warnings and inline diagnostic text.
- Before opening a source file for screenshots, spell-check its actual code,
  comments, docstrings and displayed filenames with the course dictionary.
  Correct genuine misspellings. Add legitimate scientific terms, names and
  identifiers to the repository’s `cspell.json`. Copy that current dictionary
  to the review workspace root before opening the source there.
- Use the class extensions and keep diagnostic decorations visible during
  preflight and capture. Check the Problems panel for the source and inspect
  every visible line at capture size. Resolve the cause of a diagnostic.
  Disabling cSpell, Pylance or diagnostic drawing, dismissing a warning, or
  covering an underline does not qualify a capture for publication.
- Inspect each saved crop and the rendered PowerPoint slide. If a mark is
  visible, correct its cause and recapture the affected image from VS Code.
  Apply the same check to an existing capture before reusing it.

### Teaching from a Jupyter notebook

- Lead students through the numbered executable cells in teaching order.
  Use **Open** for orientation, **View** for code inspection, **Edit** for a
  student change and **Run** for the result. Put the actual filename and
  two-digit cell label in the title. Use screenshots of code and actual
  notebook outputs. Generally leave Markdown cells out of the captures.
- Show the statement that produces each check, printed value, table or plot.
  On the same or immediately following slide, reveal the matching result at
  reading size. Split a long cell into excerpts at a meaningful operation.
  Keep a student exercise’s starting output distinct from its instructor solution.
- Use numbered red arrow groups from the SciComp101 **Session 00 - Template**
  and native highlight rectangles around the expressions students should read.
  Advance one independent teaching point per click. Follow an arrow with its
  rectangle automatically. Session 21 slides 14–16 and Session 25 slides 6–10
  illustrate the code-to-output progression.

## PowerPoint Top-Level Bullets and Titles

- Use **Calibri (Body), 24 pt** for top-level body bullets. Sub-bullets follow
  their own outline level in the course layout.
- For most top-level bullets, use PowerPoint's **Left** alignment, **0.25″**
  before text and a **0.25″ hanging indent**. Set paragraph spacing to **0 pt
  before** and **12 pt after**, with **Multiple** line spacing at **0.9**.
  Wrapped lines align with the first word of the bullet.
- For a supporting detail or follow-up question, use a native second-level
  round bullet in **Calibri (Body), 20 pt**. On Session 05 slides 58 and 59,
  both the bullet and its text sit **0.5″ farther right** than at the top
  level. Measured from the text area's left margin, the bullet is at **0.5″**
  and the text at **0.75″**, with a **0.25″ hanging indent**. Keep left
  alignment, **0 pt before**, **12 pt after** and **Multiple 0.9** line spacing.
- Use black text for ordinary titles, including function names. On a slide
  directing students to a specific script or notebook cell, color and bold the
  action verb: blue for **Open** or **View**, red for **Edit**, green for **Run**
  and purple for **Check**. Keep the filename and cell label black.
- Use Session 05 slide 52, “The perfect_numbers_fast() function”, as the
  reference for a black function title and 24 pt bullets with selective emphasis.

## PowerPoint Bullet Colors

Keep most bullet prose regular black. Emphasize the short word or phrase the
student should notice when the bullet appears. Use bold black for a key term
that needs weight alone. Use bold red (`#FF0000`), green (`#00B050`), blue
(`#0070C0`) and purple (`#7030A0`) for selected terms or contrasts. Black
italics or a single black underline can give a qualifier quieter emphasis.
Let related slides use a consistent comparison, such as green for energy
gain and red for loss. Read adjacent slides together to catch long stretches
of plain text or overuse of one color. Choose emphasis by meaning and keep
surrounding words plain rather than coloring every bullet or rotating colors
by paragraph number.

Use bold black, red, green, blue, and purple selectively for emphasis in bullet
text. When a bullet mentions a Python variable in prose, prefer **bold blue**
to echo its VS Code syntax highlighting. Revised Session 05 slide 24 shows
the distinction: the full call `np.random.randint(pos, 52)` is bold purple,
standalone `pos` is bold blue, the upper index `51` is bold red, and the
statisticians' names are bold black.

## PowerPoint Page Numbers and Punctuation

- Keep the entire slide/page number visible whenever possible. Reserve its
  footer area when placing screenshots, equations, captions, and callouts, and
  check for overlap at every affected build step. Do not cover or clip even part
  of the number to make new content fit
- Do not add a trailing period to a slide bullet or callout. A single-sentence
  bullet or callout has no terminal period. In a multi-sentence bullet or callout,
  use periods between sentences, but omit the final trailing period. This is a
  slide-prose convention; preserve punctuation in actual source-code captures
- In QIS101 prose, use exactly one space after a sentence-ending period when
  the next sentence continues in the same paragraph. Check across changes
  in text formatting as well as within a single text run.

## PowerPoint Code Callouts: Preserve Compound Objects

Treat each numbered arrow as one compound object. Use the matching callout in
`Session 00 - Template.pptx` as the reference for its construction and formatting.
This reference is not permission to normalize or reconstruct an existing object.
Never alter the internal geometry of a red arrow and its number as a side effect
of updating code, replacing screenshots, or aligning annotations.

- Move the entire arrow-and-number group as a unit. Do not independently move,
  resize, shorten, stretch, regroup, or rebuild its children unless the user
  explicitly requests a repair of the compound object itself.
- When a numbered red arrow approaches the right edge of a dark code
  screenshot, move the entire arrow-and-number group horizontally until the
  full circled number sits on one background with a visible gap to the edge.
  Choose left or right to keep the arrow pointing to its code without covering
  the expression. Check the drawn circle in the PowerPoint render. The arrow
  shaft may cross the black/white border; the circle must clear it.
- Preserve the template's arrow length, stroke, arrowhead, number font and size,
  internal spacing, text justification, margins, horizontal and vertical anchors,
  and relative positions. Do not apply generic alignment or sizing defaults.
- Position the arrowhead tip just to the right of the last visible character on
  the target code line, leaving a small, consistent horizontal gap. For a line
  with highlight rectangles, use the shared midpoint described below. For an
  unboxed line, align the tip with the visible character it points to. For a
  closing parenthesis, use the vertical center of the parenthesis's bulge.
- Use the rendered code to check this alignment. Move the whole group to correct
  its target; do not change its internal geometry to make it fit. Resolve or report
  collisions without silently distorting the callout.
- Use an unfilled rectangle to frame a code snippet or a value in a screenshot
  of program output. **Prefer 1 pt. Outlines up to and including 1.5 pt are
  acceptable.** In every QIS101 deck audit, report each such rectangle with
  an outline **greater than 1.5 pt**. Give the slide number, PowerPoint object
  name, highlighted code or output, and measured outline weight. Use white or yellow most
  often. Red, green or purple can identify a comparison or match a related
  callout. Leave visible space between the inside edge and every character,
  including ascenders, descenders and punctuation. Check the PowerPoint render
  at presentation size. On Session 05 slide 66, the two white boxes frame
  the green `lo` and `hi` without touching either word.
- To size a code highlight, inspect the **entire rendered source line**. Find
  the top of its highest character and the bottom of its lowest character,
  including parentheses, brackets and descenders outside the selected snippet.
  Center the rectangle between those two marks and leave clearance above and
  below the ink, allowing for the outline weight. Fit its width to the snippet.
  On Session 05 slide 51, the box around `np.arange` clears the bottom of the
  `g` and spans the full height of the adjacent opening parenthesis.
- For a docstring, include the triple quotation marks when measuring the
  line's height, even when the highlighted word is in the middle of the line.
  Leave clearance above the quotes and below the lowest descender anywhere
  on the line. Center every box on the midpoint of that full span, and align
  the shaft of any arrow pointing to those boxes with their shared midpoint.
  On Session 05 slide 67, the box around `index` spans from above the quotes
  to below the `g` in `among`.
- Give **every rectangle on that code line** the same height and vertical
  midpoint. If one needs more height, enlarge them all about that midpoint.
  Then align the red arrow's shaft and tip to the shared midpoint by moving the
  whole arrow-and-number group as needed. Verify the heights and centers
  numerically and check the rendered slide for clearance. Session 05 slide 39
  shows three boxes aligned with arrow 7.
- Preserve shape IDs, group membership, stacking order, animation targets, builds,
  and transitions. Preserve animation order, click steps, triggers, delays,
  durations, entrance/exit effects, motion paths, interactive sequences, and slide
  transition settings. Do not recreate or flatten animated objects, reset their
  timing, or change their targets while replacing screenshots. Preserve these
  properties for retained content. The narrow exception is removing effects that
  belong to an obsolete or redundant annotation under the rules below; unrelated
  animation or transition changes require an explicit user request.
- Group bounds and child coordinates must describe the same compound object, so
  selecting or aligning the group behaves correctly. If an inconsistency exists,
  report it; do not silently repair or normalize its geometry during another edit.
- Verify both the rendered appearance and the native group bounds and properties
  in PowerPoint. A correct-looking screenshot alone does not verify the compound
  object's geometry or editing behavior.

## Replacing Code Screenshots: Preserve Annotation Meaning and Builds

- Read and understand the actual source before choosing screenshot boundaries.
  Read the enclosing function or algorithm, not just isolated lines. Identify
  each stage's inputs, operation, result and relationship to the next stage.
- Review the preceding, current and following slides together. State what the
  current slide teaches and where the next teaching step begins. Choose the
  excerpt to serve that instructional flow before considering how many existing
  callouts it contains. Do not add code or comments merely to retain a callout.
- Replacing or overlaying a code screenshot with an updated actual VS Code capture
  is allowed. Align and scale the capture proportionally, and preserve the
  surrounding slide structure and its animation behavior. Prefer replacing the
  existing image content in place so its identity and animation targets survive.
  An overlay must not hide callouts, equations or other content, or show revised
  code at a different build step from the image it replaces.
- Give each independently taught numbered red arrow its own **On Click**
  entrance. Preserve a deliberate opening build, such as arrow 1 following
  the code image automatically on Session 05 slide 15.
- When a red arrow points to a red highlight rectangle, the usual sequence is
  **Wipe Right** on the arrow-and-number group, then **Wipe Right** on the
  rectangle. Place the rectangle immediately after the arrow in the Animation
  Pane and set it to **After Previous** with zero delay. Match the arrow's wipe
  duration unless the slide calls for different timing. On Session 05 slide 15,
  arrow 3 wipes for 0.50 s, then the box around `dtype=bool` wipes for 0.50 s.
- On a Run slide, use one click for each independent point in the output.
  When a highlight or bullet explains that point, set it to After Previous
  so students see it while the corresponding arrow is in view. Session 05
  slide 37 uses four clicks for four numbered arrows. Its bullets follow
  arrows 1, 3 and 4 automatically. Arrow 2 introduces the input on its own.

- Replay every numbered callout through the final arrow. Pause after each
  advance to verify that its associated highlight finishes automatically and
  the next independent arrow waits for the next click or Right Arrow press.
- Preserve the automatic first-image entrance. If an image in animation slot 0
  appears immediately when the slide opens and is deleted/replaced, give its
  replacement that same initial position, entrance effect, automatic trigger,
  delay, and duration. Do not turn it into an extra click, make it permanently
  visible without its entrance effect, or place it later in the sequence. Inspect
  the original trigger rather than assuming With Previous and After Previous
  are interchangeable, and verify entry from the preceding slide without clicking
- Before editing, inspect the original slide and its builds. Record what each
  numbered callout, arrow and highlight identifies: the specific condition,
  expression, statement, output or teaching point. Use an earlier deck when the
  current screenshot or annotation is already mismatched.
- After updating the screenshot, preserve each annotation's original meaning
  wherever that concept remains relevant to this slide's teaching purpose. Follow
  renamed variables, moved statements and equivalent conditions to their current
  locations. Do not align an annotation merely to the nearest line or attach it
  to unrelated code to retain a number or a build count.
- Move arrow-and-number groups only as intact units. Reposition or resize an
  existing highlight rectangle only as needed to enclose its intended revised
  expression, retaining its identity, style and animation target. Preserve all
  unrelated object geometry and formatting.
- Preservation is not a requirement to keep every object or the same build count.
  During an authorized deck revision, remove an annotation when reading the code
  and neighboring slides establishes that its teaching point is obsolete,
  redundant, or belongs on another slide. Explain the specific instructional
  reason in the change record. Such a removal is justified, not arbitrary.
- Remove the redundant screenshot content and its whole arrow-and-number group
  together. Remove only animation effects and build references targeting the
  removed objects; leave no dangling references or empty click steps. Preserve
  the relative order, triggers and timing of the retained teaching sequence, and
  preserve all unrelated transitions and geometry. Verify the intended resulting
  sequence rather than demanding an identical object or click count.
- Do not duplicate a section-heading comment across adjacent screenshots unless
  the repetition has a clear teaching purpose. For example, end the Chakravala
  selection excerpt at `best_m`, before `# Update (a, b, k) ...`. Keep that comment
  and its callout on the slide that teaches the update. Remove any redundant
  callout and effects from the selection slide instead of retaining the comment
  merely to give an old arrow a target. Identify these stages by their content;
  slide numbers change when slides are combined.
- If the instructional purpose remains ambiguous after reading the code and
  adjacent slides, report the uncertainty and ask a focused question. Do not
  invent a new meaning for a callout. Clear, justified removals within the
  authorized revision do not require a separate approval merely because they
  change the number of callouts or build steps.
- Preserve a recoverable pre-edit copy. Compare before and after renders and
  object/build properties, and replay affected builds in PowerPoint. Verify the
  saved revised PPTX in the session's intermediate folder. Report the exact slides changed and
  any unresolved source-to-screenshot or annotation mismatch. Document justified
  removals and the resulting build sequence separately from accidental damage.

## Review Code Slides as a Teaching Sequence

- Default to recommendations for clearly incorrect code or confirmed mismatches
  between the current source and slide screenshots. Do not treat a code/deck
  synchronization task as permission to add explanatory prose, rewrite the
  lesson, or make unsolicited pedagogical changes. Broader editorial or layout
  work requires the user's requested scope.
- Preserve deliberate questions, surprising examples, withheld answers, and the
  opportunity for students to guess, discuss, and discover an explanation.
  An unanswered prompt is not missing documentation. Do not add an answer,
  explanatory footer, hint, or advance reveal unless the user asks for it.
  For example, highlighting n = 61 in the bounded Pell-equation search invites
  investigation; do not append prose explaining its solution or why the search
  misses it. A necessary factual wording correction must preserve that inquiry.
- When students must type or complete code during class, use the complete code
  in that session's `Instructor` folder as the reference for the completed
  example and its output. Inspect both the student starter and instructor
  version before declaring a mismatch. Do not replace a teaching solution with
  an incomplete starter or fill in the student's starter as a side effect of
  synchronizing slides. Identify which version each slide is teaching.
- Audit adjacent code slides together against the enclosing function in the
  current workspace. Give each slide a distinct teaching purpose: prerequisites,
  initialization, selection, update, result, or another coherent stage. The next
  slide should advance that explanation, not restart the same statements under
  new callout numbers.
- Check both ends of every excerpt. A section-heading comment belongs with the
  statements it introduces. Avoid carrying it onto the preceding slide, and
  avoid repeating setup statements just to fill space or preserve old callouts.
  Retain repeated code only when its specific teaching purpose is clear.
- Consider combining adjacent slides when they explain one coherent operation
  and the combined code remains readable at the existing scale. For example,
  the Chakravala selection conditions and the code that chooses best_m form one
  step; updating (a, b, k) is the following step. Remove a redundant equation
  panel when it merely restates the highlighted conditions and obstructs that
  layout. Do not compress unrelated stages or shrink code merely to save a slide.
- For an authorized merge, reuse actual VS Code captures and move complete
  callout groups with their code. Renumber labels coherently without changing
  their font, margins, justification, internal geometry, or group dimensions.
  Preserve highlights and their meaning. Remap shape and timing IDs only where
  needed to prevent collisions, updating every reference consistently.
- Plan the merged build sequence explicitly. A callout that appeared
  automatically at the start of the second slide may need to become the next
  click in the combined slide. Preserve unrelated effect types and timing;
  remove effects for omitted content and avoid empty clicks. Replay every step
  through the transition to the following slide in PowerPoint.
- Verify all other slides by stable slide identity and package content, because
  deleting an absorbed slide shifts later slide numbers. Report the old-to-new
  numbering and distinguish automatic footer renumbering from content edits.
- In a read-only audit, recommend exact slide-specific edits before changing
  the deck. Separate confirmed source mismatches, layout/build problems,
  pedagogical recommendations, and capture-provenance uncertainty. A similar
  palette alone does not prove an image came from VS Code or used Dark Modern.

---

## Code Comments

Comments describe the code **as it stands now**, in the present tense. The reader
sees only the current version, so anything about the code's past is confusing noise.

- **Never refer to a prior version of the code**, an earlier approach, or how the
  code used to behave.
- **Never describe a past mistake or bug**, or frame the current code as a "fix,"
  "correction," or improvement over something that came before.
- Do not use words like *now*, *again*, *still*, *no longer*, *previously*, *used
  to*, or *the old way* to contrast with an earlier state.
- State what the code does and **why it is written this way**, on its own terms. If
  a design choice needs justifying, justify it by the requirement it meets, not by
  the alternative it replaced.

Example — instead of "The n4 test is the cure: the old (1,1)-only method missed a
third of cases, so we added it," write "Two tests detect a factor: the (1,1) test
and the n4 test. Both are needed because each alone leaves some semiprimes
unfactored."

### Comment Punctuation

- **Never end a comment with a period.** A single-line comment has no
  terminal period, and neither does the last sentence of a longer comment.
- In a comment of several sentences, put periods *between* the sentences,
  but leave the final sentence without one.
- Other closing punctuation that carries meaning, such as a question mark or
  a closing parenthesis, stays.

```python
# Pass 1: find how deep each fraction must go to fall below TARGET_ERROR

# Each line of a rich Box is a template for one horizontal rule of the
# table. Its four characters are the left edge, the fill repeated across
# each column, the crossing at each column divider, and the right edge.
# This box draws a heavy rule under the header and a thin rule between
# rows, with no outer border and no vertical lines
```

This is the same convention the slides follow for bullets and callouts. It
applies to `#` comments, not to docstrings or to strings the code prints.

---

## Git Commits: No AI Attribution

Every commit message is written as the repository owner would write it,
with no trace of the AI tool that helped produce the change. This applies to
every assistant, not just Claude Code.

- Never add a `Co-Authored-By:` trailer naming an AI assistant or carrying
  an AI vendor's address such as `noreply@anthropic.com`. GitHub counts each
  such trailer as a contribution and lists the AI's account under the
  repository's Contributors, permanently, unless history is rewritten.
- Never add a "Generated with ..." footer, a robot emoji tag, or a credit in
  the subject or body ("AI-assisted", "with Claude's help").
- A commit that is genuinely *about* AI tooling may name it plainly, for
  example `Add anthropic.claude-code to the extension install scripts`.
- The same rule applies to pull request titles and descriptions.

Tools that add attribution by default must have it turned off, not merely
overridden by instruction. For Claude Code, set in `~/.claude/settings.json`
(user level, so it covers every repository, including new ones):

```json
"attribution": { "commit": "", "pr": "" },
"includeCoAuthoredBy": false
```

`githooks/commit-msg` refuses any message that carries such attribution.
Copy it into the `githooks` folder of a new repository and register the
folder with `git config core.hooksPath githooks`.

---

## File Naming

- Use lowercase `snake_case` for all files.
- File names should be **descriptive and topic-based**.
- Use one student-facing code format per lab. When the lesson teaches numbered
  notebook cells, supply the notebook. Add a companion script only when it
  serves a distinct teaching purpose. An instructor solution belongs in the
  session’s `Instructor` folder.
- Choose the shortest plain name that clearly identifies the example. Use a
  recognizable topic such as `van_der_pol.ipynb`. Put the full method name
  in the lesson text. Avoid cryptic acronyms and redundant words such as
  `lab` when the topic and extension already identify the file.
- Before choosing a `.py` or `.ipynb` filename, check it in the actual
  QIS101 title placeholder at the standard 32 pt. The action, a space, the
  exact filename **including its extension**, and any notebook cell label
  must fit on one line. Check the matching `_instructor` name too. Use the
  rendered width as the test; shorten the name if the title wraps or shrinks.
- A code-slide title tells students what to do, which file to find in VS Code,
  and, for a notebook exercise, which executable cell to use. Format **Open**
  and **View** in bold blue (`#0070C0`), **Edit** in bold red (`#FF0000`),
  **Run** in bold green (`#00B050`) and **Check** in bold purple (`#7030A0`).
  Set the filename and extension in regular black. In a combined action such
  as **Edit** then **Run**, color each verb individually.
- For a specific notebook cell, follow the filename with a regular black
  space, en dash and space, then **Cell 01** in bold black. Match the
  two-digit number in the notebook's code-cell comment. Markdown cells and
  Jupyter execution counts do not determine that number. For consecutive
  cells use **Cells 07…08**, with both endpoints padded and a single
  ellipsis. For two nonconsecutive cells use **Cells 02 & 04** if those are
  the cells taught. Session 03 slides 50 and 54 show the single-cell and
  range formats. Keep the label in the title on the same line as the filename.

Examples:

- `basel_series.ipynb`
- `quantum_circuit_intro.ipynb`
- `qis101_utils.py`

---

## Jupyter Notebook Structure

### First Code Cell

The first code cell must begin with a short docstring containing the notebook filename:

```python
"""example_notebook.ipynb"""
```

If the notebook imports matplotlib anywhere, an inline backend must be
selected after the docstring and the cell-label comment, before any import:

```python
"""example_notebook.ipynb"""

# Cell 01 - Import packages

%matplotlib inline

import matplotlib.pyplot as plt
```

This is required, not optional, and it must be in the **first** code cell so
that it runs before any plot is made. Without it the kernel inherits the
venv's `qtagg` backend, `plt.show()` opens a window that blocks the kernel,
and the cell spins forever. A notebook that needs a live animation uses
`%matplotlib widget` instead. `nb_check.py` enforces this, and
`githooks/pre-commit` refuses a commit that violates it.

---

### Cell Labeling

Each code cell should be labeled with a structured comment:

```python
# Cell 01 - Import packages
# Cell 02 - Define helper functions
# Cell 03 - Run simulation
```

Guidelines:

- Use two-digit numbering (`01`, `02`, etc.)
- Keep descriptions short and meaningful

---

### Markdown Cell Structure

Every markdown cell after the first one in a notebook must begin with a
horizontal rule on its own line, followed by a `###` header:

```markdown
---
### Setup: simulation parameters

The simulation runs from ...
```

The rule draws a visible line between the cell and the output of the code cell
above it, which otherwise run together in the notebook view.

Header rules:

- Start at `###`. Never use `#` or `##`, which render so large that a short
  heading eats a disproportionate amount of vertical space.
- `###` is the only level used for section headers. Sub-points inside a section
  are made with bold lead-ins or lists, not `####`.
- The very first cell of the notebook is the only exception to the rule: it
  opens directly with its `###` title, since there is no output above it to
  separate.
- A markdown cell that follows another markdown cell still takes the rule. The
  separator doubles as a section break, so it stays even where there is no code
  output above it.

Do not open a markdown cell with a bolded run-in sentence such as
`**Simulation parameters.**`. Write a real `###` header instead.

---

### Every Code Cell Must Display Output

Never write a code cell that produces no visible output. A cell containing
only imports, constants, or function definitions gives the student no feedback
that they ran it. It is easy to skip a silent cell and then hit a `NameError`
in the next one.

When a cell exists mainly to define things, end it with a short check that
exercises what was just defined. Call the new functions on a simple case and
`print()` or `display()` the result next to the expected answer:

```python
# Quick check that circuit works as expected
out = circuit(t, t, t, t)
print(f"circuit(1, 1, 1, 1) = {out[1, 0]}  (expected 0)")
```

This doubles as a worked example and as proof the cell ran.

Stale saved output is the related hazard. A cell whose code was edited but
never rerun still shows its old result, which reads as if it passed. Rerun
the notebook after editing it.

---

### Markdown + Code Balance

- Use markdown cells to explain:
  - What the code does
  - Why the method is used
  - What the results mean
- Keep explanations **plain, direct, and instructional**
- Avoid overly formal or verbose writing

---

## Python Code Style

### Type Hints

- Use type hints for all reusable functions and classes
- Do not suppress type-checker diagnostics with `# pyright: ignore`, `# type: ignore`, or equivalent settings unless no viable type-correct solution exists. Investigate and verify proper typing alternatives first. If suppression is unavoidable, explain why and limit it to the specific diagnostic and line.
- Prefer modern Python 3.13 syntax:

```python
float | np.ndarray
list[str]
tuple[np.ndarray, ...]
```

---

### Docstrings

- Use **NumPy-style docstrings** for reusable functions in `.py` files

Example:

```python
def compute_energy(x: np.ndarray) -> float:
    """
    Compute the total energy of the system.

    Parameters
    ----------
    x : np.ndarray
        Input state vector.

    Returns
    -------
    float
        Computed energy value.
    """
```

- Short helper functions may use one-line docstrings:

```python
def square(x: float) -> float:
    """Return x squared."""
```

---

## File Input and Output

Every file a script reads or writes lives in the **same folder as the script
itself**. Data written by one lab is read back by its partner in that folder,
so a student can open any session folder and find the inputs and the outputs
together.

A bare filename does not do this. Python resolves a relative path against the
current working directory, which is wherever the terminal happened to be when
the script was launched. Run the same script from the repository root and the
output lands in the repository root, where its partner script will not find
it.

Anchor the path to the script instead:

```python
file_name = "samples.csv"
file_path = Path(__file__).parent / file_name
np.savetxt(file_path, samples, fmt="%3.6f", delimiter=",")
print(f"Saved file {file_path}")
```

Reading uses the same anchor, so the writer and the reader always agree:

```python
file_name = "samples.csv"
file_path = Path(__file__).parent / file_name
times, volts = np.genfromtxt(file_path, delimiter=",", unpack=True)
```

Two rules follow, and the second is the one that actually gets broken:

- Build `file_path` from `Path(__file__).parent`, never from the bare name.
- Pass `file_path` to **every** call that touches the file. Computing
  `file_path` and then handing `file_name` to `np.savetxt` looks correct at a
  glance and silently writes to the wrong folder.

Print the full `file_path` rather than the bare name when reporting a save.
A student who sees the whole path can tell at once where the file went.

`nb_check.py` enforces this, and `githooks/pre-commit` refuses a commit that
breaks it.

### Notebooks

A notebook has no `__file__`, so it cannot use that anchor, and writing
`Path(__file__)` in a cell raises `NameError`. Notebook file names resolve
against the kernel's working directory, which is the folder holding the
notebook. ``qis101.code-workspace`` pins this with

```json
"jupyter.notebookFileRoot": "${fileDirname}"
```

so a bare `"ray.csv"` in a notebook means the `ray.csv` sitting next to it.
That setting is the extension's own default; stating it in the workspace keeps
a machine-level override from breaking a lab.

Notebooks that write files should say so plainly. Set the destination once,
near the top, and name it in the output:

```python
# Notebooks have no __file__, so anchor output to the working directory
LAB_DIR = Path.cwd()
print(f"Files will be written to {LAB_DIR}")
```

---

## Environment Notes

These are properties of the development machine, not style rules.

### Force the inline matplotlib backend in notebooks

The venv's default backend is `qtagg`, which hangs a Jupyter kernel. Two
layers guard against this, and both should stay in place:

- Every notebook that imports matplotlib puts `%matplotlib inline` in its
  first code cell, right after the docstring and cell-label comment. This
  travels with the `.ipynb` file, so it works for students on any machine.
- `nb_check.py` enforces that rule, so a notebook cannot quietly ship
  without it. `githooks/pre-commit` runs the check against staged
  notebooks and refuses the commit if one is missing the magic. Register
  the hook directory once per clone:

  ```bash
  git config core.hooksPath githooks
  ```

  Run the same check over the whole repository at any time with
  `uv run --no-project python nb_check.py`.

A VS Code setting cannot serve as the backstop here. `jupyter.runStartupCommands`
is declared by the Jupyter extension with `"scope": "application"`, which means
VS Code reads it only from user settings and ignores it in a workspace or folder
file, where it renders grayed out.

A notebook that needs a live animation uses `%matplotlib widget`, never the Qt
backend. Standalone `.py` scripts are unaffected and keep their interactive Qt
window. See `.claude/skills/machine-environment-notes/SKILL.md` for why the Qt
backend blocks the kernel and how to diagnose a cell that never finishes.

### Notebooks that will not stop showing as modified

`.gitattributes` routes every `.ipynb` through the `nbclean` clean filter, which
drops `metadata.language_info.version` and the per-cell `metadata.execution`
timestamps on the way into the index. The working copy keeps those fields. That
is deliberate, and it is also why a notebook can get stuck showing as modified
when nothing about it changed.

The filter has no smudge half, so the file git checks out is *smaller* than the
file Jupyter writes back the first time the notebook is opened. Git records the
size it checked out, sees a different size on disk, and concludes the file
changed. It reports the notebook modified without ever running the filter to
compare the cleaned content. Once that happens the notebook stays modified
forever.

Nothing about the filter is broken, which is what makes this so slow to
diagnose. Every obvious check comes back innocent, because none of them go
through the path git is skipping:

- `git diff` prints nothing.
- `git hash-object <notebook>` equals the blob in the index and in `HEAD`.
- `git -c filter.nbclean.required=true status` raises no error, since a filter
  that is never invoked cannot fail.

Confirm it by comparing the size git cached against the size on disk:

```bash
git ls-files --debug -- "<notebook>"   # the "size:" line
stat -c %s "<notebook>"                # Linux
(Get-Item "<notebook>").Length         # Windows PowerShell
```

If the cached size is the smaller, cleaned size, this is it. Fix it with

```bash
git add --renormalize .
```

which runs the filter, records the right size, and stages nothing, because the
blob it produces is the one already committed. `git update-index
--really-refresh` does the same job.

It is a once-per-notebook event, not a recurring tax. In practice the only field
written back is `language_info.version`, whose length is fixed, so the notebook
grows by the same few bytes the first time a kernel attaches and then keeps that
exact size on every later open. After one `git add --renormalize .` the cached
size is the grown size and the notebook stays clean. Only a fresh clone,
checkout, or branch switch resets it, and so does moving to a new Python patch
release, since that changes the length of the version string.

Nothing writes the per-cell `metadata.execution` timestamps here. The VS Code
Jupyter extension does not record them, and no notebook in the repository
carries any. `nb_clean.py` still strips them, because JupyterLab and `nbconvert
--execute` do write them, and a notebook that arrives from either would
otherwise carry timing noise into the index.

`git add --renormalize .` is safe to run at any point and is the first thing to
try when a notebook you never edited appears in `git status`.

---

## Reference Material Loaded On Demand

Two longer references used to live in this file. They are now skills under
`.claude/skills/`, so Claude Code loads them only when the task calls for
them instead of on every session. Other tools should read the files directly.

- `.claude/skills/office-latex/SKILL.md` - Office-compatible LaTeX for the
  Microsoft 365 Equation Editor (PowerPoint and Word), including Dirac
  bra-ket notation.
- `.claude/skills/machine-environment-notes/SKILL.md` - diagnosing a notebook
  cell that hangs or never finishes, clearing orphaned kernel processes,
  reloading VS Code after a `uv sync`, and why quantum chemistry packages
  cannot be installed on this machine.

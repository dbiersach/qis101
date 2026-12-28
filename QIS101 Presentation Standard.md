# QIS101 presentation standard

This reference records Dave's preferred teaching and slide format from **Session 20 - Symplectic Methods.pptx**. When asked for a deck or addition "in QIS101 style," inspect the original deck and copy its real slide layouts and formatting. Use slide 20 for explanatory mathematics and slide 18 for a run/output figure. The original is the authority if a detail below is ambiguous.

## The observed format

| Element | Reference and rule |
| --- | --- |
| Canvas | Original PowerPoint 4:3 layout, 10 × 7.5 in. Keep its master, theme, margins, and slide numbers. |
| Explanatory title | Slide 20 title placeholder, 32 pt, centered in the same position. Preserve its theme font and direct formatting. |
| Explanatory body | Slide 20 body placeholder and paragraph objects: 24 pt text, inherited real PowerPoint bullet glyphs and hanging indentation, 12 pt paragraph spacing. Preserve natural multiline wrapping. Never type a `•` character into a text box. |
| Emphasis | Mark a short key phrase as slide 20 does with **Haruo Yoshida** in bold purple `#7030A0`. The [bullet color rules](AGENTS.md#powerpoint-bullet-colors) give the other approved colors and when to use them. Normal explanatory text is dark. |
| Mathematics | Display equations between the relevant explanatory bullets, centered within the body width. Use the source's native editable PowerPoint math format with Cambria Math at 24 pt. Use true typeset structures for stacked fractions, powers, and subscripts when the expression requires them. Inspect a rendered slide to confirm the viewer fallback matches. |
| Plot/output slide | Use slide 18's plot layout. Keep the title position, green `Run` emphasis, chart region, purple short labels beneath the chart, and bottom right page number. Edit **every** inherited label to describe the new output. |
| Page numbers | Preserve the slide-number placeholder and continue the sequence. |

For code-slide titles, follow the filename, color and notebook cell conventions in [the course naming rules](AGENTS.md#file-naming). Session 03 slides 50 and 54 show the one-cell and consecutive-cell formats.

## Teaching structure

Follow the [Topics and recap rules](AGENTS.md#session-topics-and-now-you-know-slides) for slide 2, each syllabus section break, and the learning outcomes immediately before the tasks.

Start from a concept students already learned; introduce the new physical equation; explain what every term does; show the derivation in small causal steps; then explain what a computed curve demonstrates and when an approximation is valid. A typical explanatory slide has three substantive sentence bullets and, where useful, one centered displayed equation. Slide 20 is the model for both content density and its explanatory progression. Avoid terse labels or summary bullets that leave the mechanism for the student to guess.

For a lab, refer to an actual `.ipynb` notebook's **executable code cells** and preceding Markdown cells. A `.py` script contains code sections, not Jupyter notebook cells. Cross-check cell numbers and plot descriptions against the notebook before referring to them on slides. Figures should come from the actual lab calculation and should have readable axis labels and a complete legend.

For notebook lessons, follow the [code and output capture rules](AGENTS.md#teaching-from-a-jupyter-notebook) and the [screenshot acceptance rule](AGENTS.md#screenshot-acceptance-rule-for-every-qis101-deck). Check cSpell with the course dictionary before opening the source for captures, and inspect the pixels for diagnostics before publication.

## Writing on slides

The [shared writing rules](AGENTS.md#writing-rules-for-all-prose) carry the full No AI slop rule set, including its word list. They apply to every title, bullet, caption, callout and speaker note. Apply them this way on a slide.

- **Titles.** Name the topic or the student's action. Avoid slogans, colon reveals such as "The secret: symmetry," and titles that praise the method.
- **Bullets.** Write a sentence that explains a cause, a step or a result. Name who or what acts. Use direct verbs and concrete numbers from the actual run.
- **Words.** Cut the listed words, filler openings and empty adverbs. Use one name for each quantity throughout the deck.
- **Contrasts and reveals.** Cut "It's not X. It's Y," "Here's the key idea" and "What most people miss." State the point. A build may still withhold an answer that students are asked to work out.
- **Questions.** Keep a question students can discuss or test. Cut a question the next bullet answers only for effect.
- **Importance.** Do not tell students that a result is remarkable, crucial or elegant. Show the curve, the error or the count.
- **Rhythm.** Vary the bullets. Do not write three fragments in a row or force ideas into groups of three.
- **Emphasis.** Color or bold a phrase because students must notice it. Do not decorate, and use no emoji.
- **Endings.** End on the last result or the next action. Cut closing maxims.
- **Punctuation.** End no bullet, caption or callout with a period. Use no long dash in slide prose. The spaced en dash in session titles and notebook cell labels stays, because it is part of the deck format.
- **Speaker notes.** Write what the instructor would say aloud to a student. Add an explanation instead of repeating the bullets.

Topics slides and the "Now You Know" recap are required parts of the lesson, so the rule against recap endings does not remove them. Each recap bullet names a concrete skill or result.

Apply these rules to new and revised slides. Do not rewrite the wording of an existing deck unless Dave asks. In a review, quote the slide text, name the pattern and suggest a short fix.

Before delivery, read each slide aloud and confirm that every bullet passes the [final checks](AGENTS.md#final-checks).

## Required visual check

Render both the original reference slide and each new slide at the same size. Compare title baseline, 24 pt body text, actual bullet indentation, paragraph spacing, equation centering/type, purple emphasis, chart placement, captions, and footer number. Fix mismatches before sharing. Check inherited text and chart labels, especially after copying a plot slide. Preserve the original slides intact when adding a section.

## Example application

Slides 63 to 85 of **Session 20 - Symplectic Methods.pptx** teach the Krylov–Bogoliubov van der Pol lab. They use the explanatory format of slide 20 and the plotting format of slide 18. Slides 71 to 85 use the six executable cells of `van_der_pol.ipynb`, with the starter exercise on slides 83 to 85. The companion derivation is in `van_der_pol.md`.

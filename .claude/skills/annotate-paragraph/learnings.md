# Annotate-paragraph learnings

What the annotate-paragraph skill has learned from the user. Read before every use; entries here override the defaults in `SKILL.md`. Keep entries short, general and dated. Merge or replace entries rather than adding contradicting ones.

## Citations

- (2026-11-21, moved from section-guide) Default to not rewriting the user's text: they rejected a corrected version of their Ch. 2 ¶1 draft even though they had asked for the fixes. When asked to add citations, return their text unchanged with the `[Full Title]` citations inserted and `[TODO]` where no vault source supports a claim, with a table of what each citation supports and any gap between their wording and the source.
- (2026-11-23, user decision) Insertions go into the `.docx` as tracked changes, not into the chat. Direct quotes get the page: `[Full Title, p. <n>]`.

## Terms

- (2026-11-23, user decision) New term pairs go into `text/glossary.md` automatically, without asking.

## Tooling

- (2026-12-14) Don't run the docx skill's `merge_runs.py` on the chapter: it merges `fldChar`/`instrText` runs of the caption fields (STYLEREF/SEQ), which drops the caption label («Πίνακας») from the rendered text. Edit the original XML directly: split the one run that holds the insertion point and copy its `rPr`.
- (2026-12-16) The docx skill's `validate.py` needs `lxml` and `defusedxml`, which neither the system Python nor `.venv` has: install them in a scratchpad venv, not the project's. When matching runs with a regex, keep the `rPr` part from crossing `</w:rPr>` (`(?:(?!</w:rPr>).)*`), or a match can span two runs and duplicate text; `validate.py --author Claude` catches it.
- (2026-12-28) A `~$credit-scoring-and-ml.docx` lock file dated 2026-11-23 sits in `text/chapters/` while the `.docx` has been saved since: it is stale. Before asking the user to close Word, check whether the file is really open (`lsof | grep` on the `.docx`, or `osascript -e 'tell application "Microsoft Word" to get name of documents'`); if not, go ahead and say so in the reply.
- (2026-12-28) The chapter can hold the user's own pending tracked changes in other paragraphs. For the Step 3 check, compare the original and the edited file both with `pandoc --track-changes=reject` (must be identical), and the accepted views paragraph by paragraph with the insertions stripped; comparing the original's accepted view with the edited file's rejected view gives false differences.
- (2026-12-28) When a script splits runs to place several insertions, recompute the run offsets after each split (or apply right to left and re-scan): two insertions in the same run with stale offsets corrupt the text. Strip insertions only from the annotated paragraph when checking the accepted view; stripping the whole chapter also removes the same citations from earlier paragraphs and reports false differences.
- (2026-12-28) If Word has the chapter open, prepare and validate the edited copy in the scratchpad anyway, then re-check just before writing: Word no longer holds the file (`lsof`, `osascript … get name of documents`) and the chapter is byte-identical to the copy you edited (`cmp`). Only then copy it over; otherwise ask the user to close Word.

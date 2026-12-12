# Post-cutoff held-out text set

This set holds text written after the OLMo 3 training-data cutoff (3 June 2025). Use it to measure per-token loss of OLMo 3 7B models. Built on 7 December 2026.

## Files

- `post_cutoff.jsonl`: the final set. Each line is `{"text", "source", "id", "date"}`. `source` is `wikipedia` or `arxiv`. `date` is the creation date (Wikipedia first revision) or the arXiv version-1 submission date, in UTC.
- `stats.json`: counts and token totals that `build.py finalize` wrote.
- `build.py`: the build script. Run it with `uv run build.py wikipedia`, `uv run build.py arxiv`, then `uv run build.py finalize`.
- `parts/`: the raw, resumable per-source files, with extra fields (`title`, `category`, `slot`, `n_tokens`).
- `wiki.log`, `arxiv.log`: build logs.

## Counts

Tokens are counted with the OLMo 3 tokenizer (`allenai/Olmo-3-1025-7B`, `tokenizer.json`), with no special tokens.

| Source | Documents | Tokens | First date | Last date |
|---|---|---|---|---|
| wikipedia | 490 | 675,357 | 2025-06-04 | 2026-11-22 |
| arxiv | 3,803 | 990,802 | 2025-06-05 | 2026-11-28 |
| **Total** | **4,293** | **1,666,159** | | |

Wikipedia is under its 1M-token target. The build stopped at 10:17 UTC because of a deadline. Wikimedia allows only 10 API requests per minute for a client whose User-Agent has no contact details, so Wikipedia was slow to collect (about 5,000 tokens per minute).

Documents per month (YYYY-MM):

- wikipedia: 25-06:46 25-07:22 25-08:24 25-09:40 25-10:18 25-11:24 25-12:41 26-01:36 26-02:16 26-03:9 26-04:43 26-05:31 26-06:12 26-07:26 26-08:2 26-09:33 26-10:23 26-11:44
- arxiv: about 175 to 230 per month, every month from 2025-06 to 2026-11.

## How it was built

**Wikipedia.** The script made 72 sample points: days 1, 8, 15 and 22 of each month from June 2025 to November 2026 (June 2025 starts on the 4th). It visited them in a fixed random order. At each point, it read the main-namespace page-creation log (`list=logevents&letype=create`) forward from that time. It skipped log entries whose edit summary mentions a redirect. Then it checked the pages with `prop=info|pageprops`. It kept a page only if all of these were true:

- the page still exists in the main namespace,
- it is not a redirect or a disambiguation page,
- its title does not start with "List of" or "Lists of",
- its current wikitext is 8,000 bytes or more.

For each kept page, one request got the current plain text (`prop=extracts&explaintext=1`) and the first revision (`prop=revisions&rvdir=newer&rvlimit=1`). The script required the first revision to have `parentid` 0 and a timestamp on or after 2025-06-04T00:00:00Z. It dropped articles with fewer than 300 words. Each sample point had a quota of about 14,000 tokens. The User-Agent was `base-reversion-research/0.1`.

**arXiv.** The script used 26 categories: cs.CL, cs.LG, cs.CV, cs.CR, cs.RO, cs.DS, math.AG, math.PR, math.CO, math.AP, math.NT, physics.optics, physics.soc-ph, cond-mat.mtrl-sci, hep-ph, astro-ph.GA, gr-qc, quant-ph, q-bio.NC, q-bio.PE, econ.GN, econ.EM, q-fin.ST, stat.ME, stat.ML and eess.SP. For each category and month, it picked a random 3-day window and asked the arXiv API for up to 10 papers with `submittedDate` in that window. It waited at least 3 seconds between requests. It kept a paper only if the `published` field (the version-1 date) is on or after 2025-06-04. It stopped at 1M tokens, after 421 of the 468 (category, month) slots. Text is `title + "\n\n" + abstract`. The script collapsed the line wraps and repeated spaces of the Atom feed into single spaces.

**Final step.** `finalize` removed duplicates by id and by a hash of the lower-cased text without punctuation (no duplicates were found). It dropped 137 documents under 100 tokens, all arXiv abstracts.

## Caveats

- New Wikipedia articles often describe older facts: a biography of a person who died in 2013, or a species described long ago. The text is new, but the facts may be in the training data. Other Wikipedia pages and sources can also contain similar sentences.
- The Wikipedia text is the current version (December 2026), not the first version. Bots, scripts and editing tools may have changed it. Some text may be machine-written or machine-translated.
- Wikipedia extracts keep the section headings as `== Heading ==` lines. Sections that hold only templates or references, such as `== References ==` and `== External links ==`, often appear as empty headings at the end.
- The Wikipedia sample favours long articles (8,000 bytes of wikitext or more) and leaves out pages that were drafted in Draft or user space and moved later, because those are not in the main-namespace creation log.
- Wikipedia coverage is uneven across months because the build stopped after 44 of 72 sample points. Some months have few articles (for example 2026-08 has 2).
- arXiv abstracts can repeat text from earlier papers or preprints by the same authors. Authors may have written part of the text before June 2025. LaTeX markup such as `$z > 1$` is kept.
- arXiv papers are listed in many categories. The `cat:` query includes cross-lists, so a category's share is not exact.

# LLM Evaluation for Economist Interviews

A seventeen-day Quarto book on evaluating large language models and LLM applications, for PhD economists moving into ML and AI evaluation work. It covers judges, benchmarks, model selection, the statistics of eval scores, RAG evaluation, safety, production monitoring and agents. Each day is written as lecture notes, with definitions, examples, remarks, "In an interview" lines, practice questions with collapsible model answers, and references. Every idea taken from a lecture has a timestamped link to it.

It is built on six Stanford lectures (CME295 Lectures 5–8, CS336 Lecture 12 and CS224N Lecture 11) and the 19-video CampusX "LLM Evaluation" playlist. See `index.qmd` for the full source list and the copyright stance.

## Layout

```
_quarto.yml        book configuration (chapters, theme, footer)
index.qmd          About this book: plan, sources, how to run drills, accuracy note, licences
day01.qmd ...      one chapter per day
day17.qmd
styles/eco.scss    theme layer (serif body, sans headings, dark-red accent)
code/              one standalone script per coding drill (Days 4, 6, 8, 10, 11 and 15; Days 6 and 10 have two)
requirements.txt   package versions the drills were verified with
LICENSE.md         CC BY-NC-SA 4.0 notice and third-party licences
```

The transcripts and working notes are kept outside this folder (`../transcripts/`, `../notes/`) on purpose. They are private working material and must not be published.

## Build locally

Quarto 1.4 or later is needed. RStudio ships one; on a Mac it is at
`/Applications/RStudio.app/Contents/Resources/app/quarto/bin/quarto`.

```bash
quarto render          # builds the site into _book/
quarto preview         # live preview in a browser
```

The code blocks in the chapters are displayed, not executed, so rendering needs no Python.

## Run the drills

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
for f in code/*.py; do echo "== $f"; .venv/bin/python "$f"; done
```

Each script prints the numbers shown in its chapter's output block.

## Publish on GitHub Pages

Not done yet. These steps are for when you decide to publish.

1. Create an empty public repository on GitHub (for example `llm-eval-book`).
2. Add `repo-url: https://github.com/<your-user>/<repo>` and `repo-actions: [source, issue]` under `book:` in `_quarto.yml` if you want source and issue links.
3. From this folder:

   ```bash
   printf '_book/\n.quarto/\n.venv/\n' > .gitignore
   git init
   git add .
   git commit -m "Initial version of the LLM evaluation book"
   git branch -M main
   git remote add origin https://github.com/<your-user>/<repo>.git
   git push -u origin main
   ```

4. Publish the rendered site to a `gh-pages` branch:

   ```bash
   quarto publish gh-pages
   ```

   Then, under the repository's Settings → Pages, set the source to the `gh-pages` branch. The site appears at `https://<your-user>.github.io/<repo>/`.

Before publishing, check that `git status` lists nothing from `../transcripts` or `../notes`. They sit outside this folder, so they won't be included unless copied in.

## Licence

© 2026 Hitanshu Pandit. CC BY-NC-SA 4.0; see `LICENSE.md`.

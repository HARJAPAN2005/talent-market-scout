# Scout · Talent market research

Scout turns a role and location into a client brief with traceable demand, compensation and skill findings. It searches the public Ashby boards of Ramp, Notion, Linear and Ashby. A language model chooses a title variant and extracts skills. Python computes the statistics from individual postings. Gemini supplies model inference.

**[Architecture note](docs/architecture.pdf)** · **[Clear request](samples/clear/brief.md)** · **[Clarified request](samples/clarified/brief.md)** · **[Walkthrough](https://harjapan2005.github.io/talent-market-scout/)**

![Scout hiring request interface](docs/scout.png)

## Run locally

Install Python 3.11+ and create a virtual environment. Activate it with `.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on macOS/Linux.

~~~shell
python -m venv .venv
python -m pip install -r requirements.txt
~~~

Copy `.env.example` to `.env` and set `GOOGLE_API_KEY` to a Gemini API key. The default model is Gemini 3.1 Flash-Lite. Provider usage may incur charges.

~~~shell
python -m scout.web
~~~

Open **http://127.0.0.1:5055**. Enter a role and location, answer clarifying questions, then download the brief. The CLI uses the same graph.

~~~shell
python -m scout "Software Engineer" "San Francisco" --out runs/clear
python -m scout "Engineer" "New York" --out runs/clarified
python -m pytest -q
~~~

For the second example, answer **Solutions Engineer**. Optional arguments include `--seniority Senior`, `--workplace Remote` and `--currency EUR`. For local inference, install Ollama, run `ollama pull qwen2.5:3b`, then set `LLM_PROVIDER=ollama` in `.env`. The submitted samples use Gemini.

## Execution

~~~mermaid
flowchart LR
    A[Intake] -->|clear| P[Plan]
    A -->|missing or ambiguous| Q[Interrupt]
    Q -->|resume on same thread| A
    P --> F[Call jobs tool]
    F -->|below target and attempts left| P
    F -->|enough or exhausted| B[Analyse batches]
    B --> R[Validate and render brief]
~~~

| State fields | Purpose |
|---|---|
| original, role, location, seniority, workplace, currency | Preserve the original request alongside clarified search constraints. |
| questions, history | Pending questions and an append-only transcript of answers, including vague ones. |
| as_of, target, days | Freeze the observation date, seek 12 postings, and widen the window from 90 to 180 to 365 days. |
| searches, rows, warnings | Record each plan and tool choice, accumulate unique posting URLs, and preserve provider failures or model fallbacks. |
| skills, brief | Map skills to source URLs and validate the final report with nested Pydantic models. |

The model gets one search tool and proposes a title variant per attempt. The tool always includes the requested role and keeps geography, work mode and seniority fixed. Board queries run concurrently. Timeouts and transient HTTP errors have bounded retries. Successful board snapshots are cached per UTC day within the process.

## Reading a brief

- **Demand** counts unique listed posting URLs with matching title, geography and date. A multi-location posting counts once. Recency uses the publisher's last publication date.
- **Pay** uses structured base salary disclosure or an explicit, labelled salary range in the description and the midpoint of each comparable posting's range. Hourly pay uses 2,080 hours/year, monthly pay uses 12 months/year. Aggregation uses linearly interpolated quartiles. The recommended band is the interquartile range of posting midpoints and requires at least three comparable observations. Description ranges need an identifiable currency and period to enter the distribution. Missing or reversed ranges and other currencies stay outside the distribution.
- **Skills** are extracted in groups of five. The model must return one indexed record per posting. Accepted model terms must occur in the source excerpt. A canonical vocabulary merges spelling variants and supplements coverage. Each skill counts once per posting. A malformed or incomplete response gets one retry, followed by vocabulary-only extraction with a warning. A failed model tool choice likewise retries once, then uses the requested title.
- **Confidence** describes within-panel support for each specific finding. Fewer than 10 supporting postings is Low, 10–29 is Medium and 30+ is High. These are editorial thresholds for exposure to small samples. Even a High rating describes only this panel.
- **Outlook** is a demand proxy. At least five recent postings and two represented employers yield Competitive. At least 30 recent postings and three employers yield Hard to fill. Lower observed pressure maps to Favourable. A zero-match run explicitly marks that category provisional.
- **Audit** any number in the JSON using its evidence IDs and per-posting records. The Markdown links to the same original URLs. Employers may subsequently edit or close them.

## Limitations

These four technology employers create sector, geography and company-size bias. A zero count can reflect poor panel coverage or unavailable boards. Posting volume cannot measure candidate supply or time-to-fill. Employer-wide salary summaries can combine geographic tiers. Seniority and location matching use explicit text; remote eligibility, cross-language titles and career ladders vary by employer. The intake recognises common vague labels and a short list of ambiguous states. Model extraction reads the first 3,000 characters per posting; vocabulary matching reads up to 12,000 and can include preferred skills or incidental mentions. Checkpoints and the UI session key live in memory and expire on restart. The local web UI is intended for one workstation.

Source: [Ashby Job Postings API](https://developers.ashbyhq.com/docs/public-job-posting-api).


Codex assisted with implementation, testing and walkthrough production. The screen recording uses synthesized narration.

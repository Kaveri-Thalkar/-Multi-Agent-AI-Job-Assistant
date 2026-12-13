# Multi-Agent AI Job Assistant

A local app that compares a resume with a job description, drafts a cover letter,
reviews it for unsupported claims and prepares interview questions.

## Agents
| Agent | Work |
|---|---|
| Resume | Extracts skills from the resume |
| JD | Extracts skills from the job description |
| Match | Computes score and skill gap (plain Python) |
| Writer | Drafts the cover letter |
| Reviewer | Checks claims, sends it back once if needed |
| Interview | Creates questions (runs parallel to Writer) |

```mermaid
graph LR
  Resume --> JD --> Match
  Match --> Writer --> Reviewer
  Reviewer -->|rejected| Writer
  Match --> Interview
```

## Run
1. Install Ollama, then `ollama pull llama3.2`
2. `pip install -r requirements.txt`
3. `streamlit run app.py`

## Limitations
- Skill matching is exact text, so "Postgres" and "PostgreSQL" do not match.
- Local models can make mistakes. Read the letter before sending it.

# deploy markus-web — free hosting on hugging face spaces

the app is a gradio chat ui over the same gemini mirror engine as `markus.py`.
hugging face spaces hosts gradio apps free, gives you a public url, and holds
the api key as a secret so visitors never see it.

## 0. get a gemini api key (2 minutes, free)

- go to https://aistudio.google.com/apikey
- sign in with the google account that has gemini pro
- "create api key" → copy it. this is the only secret the app needs.
- (the key stays on the server. visitors to the page cannot see it.)

## 1. create the space

- go to https://huggingface.co/new-space (sign in / create a free account)
- space name: `markus-mirror` (or whatever you like — the url becomes
  `https://huggingface.co/spaces/<you>/markus-mirror`)
- license: pick anything (mit is fine)
- select **gradio** as the sdk
- leave it public if you want your peer support guy to open the link with no
  login; pick private if you'd rather it need a hugging face account.
- create space.

## 2. upload these four files

upload into the space (web ui drag-and-drop, or `git clone` the space repo
and copy them in):

- `app.py` — the whole app
- `MARKUS_SYSTEM_SPEC.md` — the persona (v3.1, bundled here)
- `requirements.txt` — pins gradio 6.32.0
- `README.md` — the space config (sdk, app file, title)

the space rebuilds automatically on every upload. first build takes a few
minutes.

## 3. add the api key as a secret

- in the space: settings → variables and secrets → new secret
- name: `GEMINI_API_KEY`, value: the key from step 0
- save, then restart the space (settings → restart, or it picks the secret
  up on the next rebuild). without the key the chat answers "mirror offline".

## 4. share the link

- the space url is the link. send it to your peer support guy — no laptop,
  no cli, no install. he opens it in a browser and talks to markus.
- the calibration probes tab is the best demo: one tap per probe, read the
  answer like oz would — *that's me*, *close but off*, or *caricature*?

## run it locally instead (optional)

```bash
cd markus-web
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
GEMINI_API_KEY=<key> .venv/bin/python app.py
```

then open http://127.0.0.1:7860. same app, same key, no hosting.

## notes

- free spaces sleep after inactivity and take ~30–60s to wake on first visit.
  that's the only cost of free. (a paid cpu upgrade removes it; not needed
  for showing one person.)
- why hugging face and not vercel (now.sh): vercel wants a js frontend +
  serverless backend, which would mean rewriting the mirror. this codebase is
  already python and the mirror engine is stdlib-only, so gradio is the
  shortest path from the cli you have to a url you can share. if you later
  want a custom domain or a hand-built frontend, the mirror engine
  (`query_mirror` in app.py) ports as-is — it's one function and a spec file.
- the app never stores conversations. history lives in the visitor's browser
  session and is gone on refresh.

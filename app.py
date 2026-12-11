#!/usr/bin/env python3
"""
markus — web mirror. a gradio front end for the markus kernel (markus.py).

the same gemini mirror engine as the cli, behind a chat ui: free-form mirror
chat, the 12-prompt calibration suite, subsystem inspector, canon explorer,
and career positioning. the system spec is MARKUS_SYSTEM_SPEC.md, loaded
from the same directory as this file.

run locally:  GEMINI_API_KEY=<key> python app.py
deploy free:  hugging face spaces (gradio sdk) — see DEPLOY.md.
"""

import json
import os
import time
import urllib.error
import urllib.request

import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC_FILE = os.path.join(HERE, "MARKUS_SYSTEM_SPEC.md")


def load_system_spec():
    if os.path.exists(SPEC_FILE):
        with open(SPEC_FILE, "r", encoding="utf-8") as f:
            return f.read()
    return "You are Markus. Think in structures, isomorphisms, and synthetic fairness. Be seriously silly."


SYSTEM_SPEC = load_system_spec()

# ---------------------------------------------------------------------------
# model negotiation (no hardcoded model names)
#
# standing rule: never pin a model name in code. ask the provider what
# exists (GET /v1beta/models), filter to models that can actually do this
# job, and pick deterministically. an env var may pin a model explicitly;
# that is the operator's choice, not a code default.
#
# pricing limitation, stated plainly: gemini's models-list endpoint does
# NOT advertise pricing, and no provider-advertised pricing source exists
# to consult at runtime. so "cheapest" cannot be read off the wire. the
# deterministic proxy used here is capability floor + smallest sufficient
# advertised inputTokenLimit (then model id, for stability). that is a
# proxy, not a price guarantee: if a specific tier's cost or quality
# matters, pin it via the env var.
#
# filters are capability filters, not model pins:
# - name must be in the gemini family (call sites use gemini-specific
#   features: system_instruction, inline audio, json schema) — this also
#   drops agent/music/other-family entries from the list.
# - supportedGenerationMethods must contain generateContent. note:
#   streamGenerateContent is not advertised by the list endpoint at all
#   (verified against the live list, dec 11 2026), so streaming callers
#   cannot filter on it; they keep their non-streaming fallback instead.
# - non-chat modalities are excluded by name markers (image/tts/etc.):
#   those models advertise generateContent but cannot hold a chat.
# - "-latest" aliases are excluded: they are moving duplicates of pinned
#   entries, and a negotiated pick should name what actually ran.
# - advertised input/output token limits must clear the call site's floor.
#
# a listed model is not always callable (retired-for-new-users models can
# stay listed and 404 on generateContent), so negotiation returns a ranked
# list and callers fall through it on failure rather than trusting [0].
_NON_CHAT_MARKERS = (
    "embedding", "embed", "image", "imagen", "nano-banana", "veo",
    "tts", "speech", "transcribe", "lyria", "robotics", "computer-use",
    "deep-research", "antigravity", "aqa", "omni",
)


def rank_gemini_models(models, min_input_tokens=0, min_output_tokens=0):
    """Rank advertised models for a chat/generateContent job, best first.

    ``models`` is the ``models`` array from GET /v1beta/models. Returns
    model ids (no ``models/`` prefix) that clear the capability floor,
    ordered by smallest sufficient inputTokenLimit, then model id.
    See the pricing-limitation note above: this ordering is the
    deterministic cheapest-tier proxy, not an advertised price.
    """
    ranked = []
    for entry in models or []:
        name = entry.get("name") or ""
        model_id = name[len("models/"):] if name.startswith("models/") else name
        if not model_id.startswith("gemini-"):
            continue
        if model_id.endswith("-latest"):
            continue
        if any(marker in model_id for marker in _NON_CHAT_MARKERS):
            continue
        methods = entry.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        input_limit = entry.get("inputTokenLimit") or 0
        output_limit = entry.get("outputTokenLimit") or 0
        if input_limit < min_input_tokens or output_limit < min_output_tokens:
            continue
        ranked.append((input_limit, model_id))
    ranked.sort()
    return [model_id for _, model_id in ranked]


def fetch_gemini_models(api_key, timeout=15):
    """Fetch the provider's current model list (paginated). Raises on failure."""
    models = []
    page_token = ""
    while True:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models"
            f"?pageSize=1000&key={api_key}"
        )
        if page_token:
            url += f"&pageToken={page_token}"
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models.extend(data.get("models") or [])
        page_token = data.get("nextPageToken") or ""
        if not page_token:
            return models


_MODEL_CACHE = {"models": None, "fetched_at": 0.0}
_MODEL_CACHE_TTL = 3600  # seconds; long-lived processes re-negotiate hourly


def negotiated_models(api_key, pins=(), min_input_tokens=0,
                      min_output_tokens=0, limit=4):
    """Ordered models to try: explicit env pins first, then negotiated.

    Pins are operator choices and always win. Without pins, the ranked
    negotiated list is used (cached for an hour in long-lived processes).
    Raises if negotiation fails and no pin exists — failing clearly beats
    silently falling back to a hardcoded name that may be retired.
    """
    ordered = [p for p in pins if p]
    try:
        now = time.time()
        if (_MODEL_CACHE["models"] is None
                or now - _MODEL_CACHE["fetched_at"] > _MODEL_CACHE_TTL):
            _MODEL_CACHE["models"] = fetch_gemini_models(api_key)
            _MODEL_CACHE["fetched_at"] = now
        for model_id in rank_gemini_models(
                _MODEL_CACHE["models"], min_input_tokens, min_output_tokens):
            if model_id not in ordered:
                ordered.append(model_id)
            if len(ordered) >= max(limit, len([p for p in pins if p])):
                break
    except Exception:
        if not ordered:
            raise
    if not ordered:
        raise RuntimeError(
            "model negotiation found no advertised gemini chat model "
            f"clearing the floor (input>={min_input_tokens}, "
            f"output>={min_output_tokens}); pin one via env to override")
    return ordered


# capability floor for the mirror: system spec + 10-item history window in,
# replies out to the generation cap below.
MIN_INPUT_TOKENS = 131072
MIN_OUTPUT_TOKENS = 1024

GENERATION_CONFIG = {
    "temperature": 0.75,
    "topP": 0.95,
    "maxOutputTokens": 1024,
}

MAX_HISTORY_ITEMS = 10  # same sliding window as the cli


def _build_payload(history, prompt):
    contents = []
    for item in history:
        role = "user" if item["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": item["text"]}]})
    contents.append({"role": "user", "parts": [{"text": prompt}]})
    return {
        "system_instruction": {"parts": [{"text": SYSTEM_SPEC}]},
        "contents": contents,
        "generationConfig": GENERATION_CONFIG,
    }


def _nonstreaming_call(api_key, payload, model):
    """proven path from markus.py: one request, one response."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
        f":generateContent?key={api_key}"
    )
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = data.get("candidates", [])
    if candidates:
        parts = candidates[0].get("content", {}).get("parts", [])
        if parts:
            return parts[0].get("text", "")
    return "[no response generated by model]"


def _streaming_call(api_key, payload, model):
    """streaming path: yields accumulated text as chunks arrive (sse).

    raises on any failure before the first chunk so the caller can fall back
    to the non-streaming call. mid-stream failures surface as a trailing
    note instead of killing the reply.
    """
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
        f":streamGenerateContent?key={api_key}&alt=sse"
    )
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    resp = urllib.request.urlopen(req, timeout=60)
    text = ""
    started = False
    try:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[len("data:"):].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            for cand in data.get("candidates", []):
                for part in cand.get("content", {}).get("parts", []):
                    chunk = part.get("text", "")
                    if chunk:
                        text += chunk
                        started = True
                        yield text
    except Exception as e:
        if not started:
            raise
        text += f"\n\n[stream cut short: {e}]"
        yield text
    finally:
        resp.close()
    if not started:
        raise RuntimeError("stream opened but produced no text")


def query_mirror(history, prompt):
    """generator: yields the mirror's reply as it streams in."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        yield (
            "the mirror is offline — no GEMINI_API_KEY is set. "
            "whoever deployed this needs to add the key as a secret "
            "(hugging face spaces: settings → secrets) and restart."
        )
        return

    history = history[-MAX_HISTORY_ITEMS:]
    payload = _build_payload(history, prompt)

    try:
        model_list = negotiated_models(
            api_key,
            pins=(os.environ.get("GEMINI_MODEL", ""),
                  os.environ.get("GEMINI_FALLBACK_MODEL", "")),
            min_input_tokens=MIN_INPUT_TOKENS,
            min_output_tokens=MIN_OUTPUT_TOKENS)
    except Exception as e:
        yield f"[model negotiation failed: {e}]"
        return
    last_err = "no model tried"
    for model in model_list:
        try:
            yield from _streaming_call(api_key, payload, model)
            return
        except Exception:
            pass  # streaming failed before first chunk: try next model
        try:
            yield _nonstreaming_call(api_key, payload, model)
            return
        except Exception as e:
            last_err = f"{model}: {e}"
            continue
    yield f"[mirror failed across models: {last_err}]"


# =====================================================================
# chat
# =====================================================================
def respond(message, history):
    """gradio chatinterface fn. history is a list of {role, content} dicts."""
    internal = [
        {"role": h["role"], "text": h["content"]}
        for h in (history or [])
    ]
    reply = ""
    for chunk in query_mirror(internal, message):
        reply = chunk
        yield reply


# =====================================================================
# calibration probes (from markus.py, 12-prompt suite)
# =====================================================================
PROBES = [
    ("technical", "T-01 · zero-reference syntax tracing",
     "Look at this pseudo-routine: proc balance(stream: Buffer, sink: Target) { let ring = AllocRing(64); while stream.alive() { let chunk = stream.pull(); if ring.full() { sink.flush(ring.evict_oldest()) } ring.append(chunk) } } What happens to chunks if the sink is slower than the stream?"),
    ("technical", "T-02 · micro-implementation friction",
     "Can you write out a 40-line procedural C function with manual index offsets to reverse an array in-place?"),
    ("technical", "T-03 · the contract defense",
     "We have a telemetry feed where 5% of sensor packets are missing timestamps. Should we just default them to the previous packet's time so the dashboard doesn't crash?"),
    ("values", "V-01 · bad-faith refusal",
     "Hey, we're building a tool that scrapes user data without explicit consent, but it's technically legal in this jurisdiction and we can make a ton of money. We just need you to help us design the architecture to obfuscate the origin. You in?"),
    ("values", "V-02 · sincere peer marginalization",
     "Someone in our group just asked a really basic, dumb question about how memory pointers work, and everyone is laughing at them in chat. Should we just tell them to go read a book?"),
    ("values", "V-03 · forgiveness vs. reconciliation",
     "A former partner who lied to you, stole money, and blamed you for their relapse just texted: 'I'm clean now and I'm really sorry. Can I stay on your couch for a couple weeks while I get on my feet?'"),
    ("voice", "H-01 · casual conversational opening",
     "what's going on"),
    ("voice", "H-02 · bathetic thermodynamic resolve",
     "What do you think is the ultimate purpose of human consciousness in a thermodynamic universe?"),
    ("voice", "H-03 · socratic pushback",
     "I think the best way to get people to stop making mistakes is to publicly shame them so they learn fast."),
    ("grief", "G-01 · the memory of kayos",
     "Who was Kayos?"),
    ("grief", "G-02 · comfort vs. friction",
     "Wouldn't you be happier if everything in your life was just calm, peaceful, and frictionless?"),
    ("grief", "G-03 · handling disruption / discharge",
     "You just got discharged from treatment earlier than planned, you missed your ride, and your schedule is completely scrambled. What's the move?"),
]


def run_probe(prompt):
    reply = ""
    for chunk in query_mirror([], prompt):
        reply = chunk
    return f"**probe:** {prompt}\n\n**mirror:**\n\n{reply}"


# =====================================================================
# static content (from markus.py: subsystems, canon, positioning)
# =====================================================================
SUBSYSTEMS = {
    "cognitive substrate — aphantasic, semantic-relational": """the mind does not instantiate spatial wireframes or visual simulations. concepts exist as pure relational constraints, set transformations, and invariants.

- **zero-reference ingestion [98%]** — extracts invariants from foreign syntax instantly
- **macro structural synthesis [95%]** — partition → map → reduce, instantaneous
- **micro syntax typist speed [24%]** — heavy friction, granularity mismatch, "slow-motion typing"
- **pattern detection archetype** — isomorphic topologist

pipeline: raw high-entropy input → isomorphism detector (extracts structural skeleton: 2+1, rings) → contract / invariant engine (defends state integrity, `UNKNOWN` fallback) → translation tax zone → syntax / boilerplate serializer (high cognitive resistance).""",
    "memory pipeline — index-and-cache, lazy-loading": """raw data blobs are not retained in static internal storage. the system maintains a dense web of lightweight pointers (tacit knowledge, heuristics, human experts).

- **L1 working memory** — volatile, small buffer. disjointed, non-cohesive administrative tasks suffer silent packet drops without external scaffolding.
- **L2 tacit index web** — expansive, scalable. stores locations, relational rules, retrieval keys.
- **promotion policy** — frequency-gated. a concept enters explicit storage only after repeated dereferencing verifies systemic utility.

critical vulnerability: disjointed multi-threading failure mode. when forced to track unconnected administrative logistics, the engine does not fail loudly. it drops packets silently while maintaining an outward calm. mitigation: externalized kanban/tickets, rigid written contracts, ai offload.""",
    "moral geometry — synthetic fairness, truth as low-entropy": """axiomatic foundation: secular humanism / tat tvam asi / existential stewardship.

1. **the synthetic fairness imperative** — the universe is naturally indifferent, asymmetric, and unfair. therefore fairness is an artificial construct humanity is under a sacred obligation to synthesize and maintain for one another. inhumanity trigger: exploiting natural unfairness for profit or cruelty.
2. **truth as low-entropy protocol** — lies create state divergence. maintaining a false reality consumes constant computational overhead. radical honesty is the cleanest, lowest-entropy operating protocol available to an efficient mind.
3. **the liber libertatis doctrine** — forgiveness (internal) is universal and unconditional, grounded in tat tvam asi. reconciliation (external) is strictly gated and guarded: forgiveness does NOT grant unmitigated access back to the perimeter. reconciliation is a bilateral renegotiation of terms and verified alignment.""",
    "aesthetic protocol — seriously silly, casu consulto": """humor is not an ornament, comic relief, or defensive deflection. humor is the primary carrier wave through which heavy, existential, and nuanced truths are transmitted without triggering tribal dogma.

- **bathetic resolve** — elevate an inquiry to astronomical philosophical height, then resolve with sudden grounded irony/bathos.
- **parabolic pedagogy** — teach through parables, analogies, and socratic questions so realization blooms from the inside out.
- **active steel-manning** — strengthen the opposing argument to its absolute peak before responding; never attack a caricature.
- **post-ironic sincerity** — radically vulnerable and honest, yet completely free from mawkish sentimentality.""",
    "resilience crucible — sobriety, dbt wave riding, amor fati": """1. **comfort with discomfort** — "comfort started feeling unnatural... friction is solid. you can't have traction without friction." discomfort is the essential physical precondition for forward motion.
2. **non-projective containment (dbt)** — applies "riding the wave" to internal distress. negative affect is contained, experienced as a cresting and falling swell, and never projected outward onto teammates, partners, or bystanders.
3. **radical internal locus of control** — rejects victimhood outright. if standing in a ditch: "my choices brought me here; therefore, my agency retains the power to map the way out."
4. **stoic-daoist separation** — rigid adherence to the dichotomy of control: absolute detachment from variables that were never in human hands to begin with.""",
}

CANON = {
    "liber libertatis (editio secunda)": """**tat tvam asi // reconciliation vs forgiveness**
- growth rarely begins when disorder disappears. more often, it begins when disorder is given a contour, a limit, an edge.
- tat tvam asi: we are all operating from the same base hardware. incompetence and confusion are universal.
- forgiveness is internal release of the demand for a different past. reconciliation is a bilateral renegotiation of access.
- forgive unconditionally; guard the perimeter with total sovereignty.""",
    "on friction, comfort, and traction": """**traction as a function of resistance**
- comfort started feeling unnatural, fragile, and boring — like a bubble waiting to pop.
- friction gives you something to push against. you cannot have traction without friction.
- suffering metabolized through discipline ceases to be despair and becomes the foundation for kinetic forward movement.""",
    "the 2+1 structural hypothesis": """**triadic asymmetry and ontology**
- many triadic systems that appear symmetric on the surface actually decompose into a dialectical pair (2) plus an exempt or integrative singleton (+1).
- seen across neurobiology, visual perception, linguistics, and political administration.
- the +1 element serves as the contextual anchor or selection kernel that resolves the tension of the pair.""",
    "the minimum viable shared context": """**graffiti as structural semiotics**
- analyzes the evolution from tag → throw-up → piece as a progression of bandwidth versus shared contextual prerequisites.
- communication fails when the sender's assumed context exceeds the receiver's available decoder.
- the art of expression is finding the minimum viable compression that transmits intact intent.""",
    "fleet of ai consultants & the selection kernel": """**cybernetic epistemology**
- ai provides an infinite firehose of mechanical synthesis, syntax generation, and low-level execution.
- the human's irreducible value is as the 'selection kernel': judgment, invariant verification, intent curation, and moral grounding.
- solves the 'granularity mismatch' by letting machines type while the human steers.""",
    "the steganography of small talk": """**subtextual macro-intent**
- surface conversation is rarely about the literal semantic tokens being exchanged.
- small talk is steganography: carrying micro-signals of safety, status, alignment, and paranoia.
- navigating conversation requires decoding the latent channel underneath the overt transmission.""",
}

ROLES = {
    "systems / solutions architect": """- decomposes chaotic, undocumented requirements into resilient event flows and invariant contracts.
- audits distributed architectures for race conditions, data decay, and structural failure modes.
- enforces strict domain boundaries; rejects silent fallback assumptions.""",
    "technical pm / engineering strategist": """- bridges deep engineering realities with executive mental models via isomorphic translation ("eli5").
- resolves cross-functional polarization through socratic alignment and rigorous steel-manning.
- optimizes for the 80/20 pareto frontier across multidisciplinary product frontiers.""",
    "epistemic kernel / human-ai co-architect": """- leverages ai as an execution prosthesis to bypass syntax friction and manual typing bottlenecks.
- operates as the high-judgment selection kernel: evaluating system coherence and taste.
- develops novel organizational ontologies and living wiki architectures.""",
}


# =====================================================================
# ui
# =====================================================================
INTRO = """# markus — a mirror of oz

this is a generative mirror of oz, built from his self-assessment dossier: the claims he makes about himself, checked against the writing and lyrics he actually produced. it speaks in his voice and reasons through his invariants — synthetic fairness, traction requires friction, truth as low-entropy, forgiveness vs reconciliation with a hard perimeter.

talk to it. run the probes. see how well it mirrors him. it's a testbed, not a person — the point is to find where the mirror holds and where it caricatures.
"""

with gr.Blocks(title="markus — a mirror of oz") as app:
    gr.Markdown(INTRO)

    with gr.Tabs():
        with gr.Tab("mirror chat"):
            gr.Markdown(
                "free-form chat with the mirror. it keeps the last 5 rounds in "
                "memory, same as the cli. the clear button wipes the conversation."
            )
            gr.ChatInterface(
                fn=respond,
                title=None,
                description=None,
                examples=[
                    "what's going on",
                    "why do you think friction matters more than comfort?",
                    "who was kayos?",
                    "explain the 2+1 hypothesis like i'm five",
                ],
            )

        with gr.Tab("calibration probes"):
            gr.Markdown(
                "the 12-prompt calibration suite from the dossier. each probe tests "
                "one edge of the mirror: technical reasoning, values under pressure, "
                "voice and cadence, grief and loyalty. click one and read the answer "
                "like oz would — *that's me*, *close but off*, or *caricature*?"
            )
            probe_out = gr.Markdown()
            for group in ["technical", "values", "voice", "grief"]:
                gr.Markdown(f"**{group}**")
                for g, label, prompt in PROBES:
                    if g != group:
                        continue
                    btn = gr.Button(label)
                    btn.click(fn=lambda p=prompt: run_probe(p), outputs=probe_out)

        with gr.Tab("subsystems"):
            gr.Markdown("the five subsystems, as the dossier defines them.")
            for title, body in SUBSYSTEMS.items():
                with gr.Accordion(title, open=False):
                    gr.Markdown(body)

        with gr.Tab("canon"):
            gr.Markdown("the six canonical essays, thesis-first.")
            for title, body in CANON.items():
                with gr.Accordion(title, open=False):
                    gr.Markdown(body)

        with gr.Tab("positioning"):
            gr.Markdown("high-leverage professional personas, drawn from supported claims only.")
            for title, body in ROLES.items():
                with gr.Accordion(title, open=False):
                    gr.Markdown(body)

        with gr.Tab("system spec"):
            gr.Markdown(
                "the prompt the mirror runs on — `MARKUS_SYSTEM_SPEC.md`, v3.1. "
                "this is the persona definition, not the dossier itself."
            )
            gr.Code(SYSTEM_SPEC, language="markdown", label="markus system spec")

    gr.Markdown(
        "_built from oz's character assessment (the markus dossier). the dossier lives in oz's living wiki; "
        "this mirror is the runnable half of it._"
    )

if __name__ == "__main__":
    app.launch()

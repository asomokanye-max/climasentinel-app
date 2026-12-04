// CLIMA-Sentinel Osun - AI bulletin writer (Cloudflare Pages Function)
// Route: POST /api/bulletin
// Needs one secret set in Cloudflare Pages > Settings > Variables and Secrets:
//   ANTHROPIC_API_KEY  - your Anthropic API key
// Only signed-in users (Supabase login, dqsentinel-pilot project) can use it.
// The AI only rewrites the numbers it is given; it never makes the forecast.

const SUPABASE_URL = "https://xzwjhbepttecghwvoogz.supabase.co";
const SUPABASE_KEY = "sb_publishable_eVkgrZ3ZM5XqWx-uLfR0rg_fluTH8Gi"; // public key

// Tried in order; if one is refused, the next is used.
const MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-haiku-4-5"];

const SYSTEM = `You write short early-warning bulletins for public health officers in Osun State, Nigeria
(State Epidemiologist, LGA Disease Surveillance and Notification Officers, HMIS/M&E officers).

STRICT RULES
1. Use ONLY the facts in the JSON you are given. Never invent numbers, places, dates, causes or events.
2. Copy every number exactly as given. Do not round differently, recalculate or estimate.
3. Always state the data trust level for each LGA you mention. If trust is "Low", say clearly that the
   facility reports must be verified before acting.
4. Say plainly that this is a forecast, not confirmed cases.
5. Suggested actions must be routine, standard public health actions that fit the alert level
   (e.g. check stocks of RDTs/ACTs or ORS/zinc, community sensitisation, active case search, verify reports).
   Do not give clinical treatment doses.
6. If "practice_data" is true, the first line must be: "PRACTICE DATA - NOT REAL OSUN FIGURES".
7. Plain language. No markdown tables. No hashtags. No emojis.
8. Follow the requested format and language exactly.`;

const FORMATS = {
  whatsapp: "WhatsApp message: a bold-free title line, then 4-8 short lines, under 900 characters.",
  sms: "SMS: one message under 320 characters. Mention only the most important LGAs.",
  memo: "Formal memo: To / From (CLIMA-Sentinel Osun) / Date / Subject lines, then 2-4 short paragraphs, then a numbered list of actions."
};
const LANGS = {
  english: "Write in clear Nigerian English.",
  yoruba: "Write in standard Yoruba. Keep disease names, LGA names and numbers as given. Add one final line in English: 'Yoruba draft - please have a fluent speaker check before sending.'"
};

const json = (obj, status = 200) => new Response(JSON.stringify(obj), {
  status, headers: { "content-type": "application/json" }
});

export async function onRequestPost({ request, env }) {
  if (!env.ANTHROPIC_API_KEY) return json({ error: "AI is not set up yet (missing ANTHROPIC_API_KEY)." }, 500);
  let body;
  try { body = await request.json(); } catch { return json({ error: "Bad request." }, 400); }

  // check the user's Supabase sign-in
  const auth = request.headers.get("authorization") || "";
  if (!auth.startsWith("Bearer ")) return json({ error: "Please sign in." }, 401);
  const u = await fetch(SUPABASE_URL + "/auth/v1/user", {
    headers: { "apikey": SUPABASE_KEY, "authorization": auth }
  });
  if (!u.ok) return json({ error: "Your sign-in has expired. Please sign in again." }, 401);

  const format = FORMATS[body.format] ? body.format : "whatsapp";
  const lang = LANGS[body.language] ? body.language : "english";
  const facts = body.facts;
  if (!facts || typeof facts !== "object") return json({ error: "No forecast facts sent." }, 400);
  const factsText = JSON.stringify(facts);
  if (factsText.length > 12000) return json({ error: "Too much data in one request." }, 413);

  const prompt = `Write a bulletin from these forecast facts.

FORMAT: ${FORMATS[format]}
LANGUAGE: ${LANGS[lang]}
AUDIENCE: ${body.audience === "state" ? "State Epidemiologist and State M&E team" : "LGA DSNO and facility focal persons"}

FACTS (JSON):
${factsText}`;

  let lastErr = "";
  for (const model of MODELS) {
    const r = await fetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      headers: {
        "x-api-key": env.ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json"
      },
      body: JSON.stringify({
        model,
        max_tokens: 2000,
        system: SYSTEM,
        messages: [{ role: "user", content: prompt }]
      })
    });
    if (r.ok) {
      const data = await r.json();
      const text = (data.content || []).filter(c => c.type === "text").map(c => c.text).join("\n").trim();
      if (text) return json({ text, model });
      // reply came back without any text: note why, then try the next model
      lastErr = `${model}: empty reply (stop_reason=${data.stop_reason}, blocks=${(data.content || []).map(c => c.type).join("+") || "none"})`;
      continue;
    }
    const t = await r.text();
    lastErr = `${model}: ${r.status} ${t.slice(0, 300)}`;
    // only try the next model if this one was refused (bad request / not found)
    if (r.status !== 400 && r.status !== 404) break;
  }
  return json({ error: "AI service error.", detail: lastErr }, 502);
}

export async function onRequest() {
  return json({ error: "Use POST." }, 405);
}
